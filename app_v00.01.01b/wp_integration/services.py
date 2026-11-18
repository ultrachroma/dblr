"""Construct production services and connect completed frames to the cache registry."""
from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path

from app.contracts import conventions
from app.contracts.appfiles import CacheEntry
from app.contracts.errors import FrameCorruptError, FrameFolderError
from app.contracts.frames import FrameStatus
from app.contracts.services import AppServices
from app.contracts.datatypes import FrameArrays
from app.wp_appfiles.store import AppFilesImpl, utc_now_iso
from app.wp_core.gain import CoreGainLibrary
from app.wp_deps.manager import create_manager
from app.wp_export.export import ExporterImpl, RawInspectorImpl
from app.wp_frames.store import FileFrameStore
from app.wp_history.history import PatchStore
from app.wp_mask.engine import NumpyMaskEngine
from app.wp_core.bokeh import bokeh_weight
from app.wp_region.renderer import Renderer, resolve_keep
from app.wp_worker.worker import Worker


class IntegratedFrameStore:
    """Route corrupt saved masks through recovery and register committed model outputs."""

    def __init__(self, store, appfiles):
        self._store = store
        self._appfiles = appfiles
        self._raw_by_dir = {}

    def __getattr__(self, name):
        return getattr(self._store, name)

    def begin_processing(self, raw_path):
        frame_dir = self._store.begin_processing(raw_path)
        self._raw_by_dir[os.path.normcase(os.path.abspath(frame_dir))] = os.path.abspath(raw_path)
        return frame_dir

    def probe(self, raw_path):
        probe = self._store.probe(raw_path)
        if probe.status not in (FrameStatus.COMPLETE, FrameStatus.CACHE_CLEARED):
            return probe
        try:
            self._store.load_mask(probe.frame_dir)
        except FrameCorruptError as exc:
            if exc.kind != "corrupt_mask":
                raise
            probe.status = FrameStatus.CORRUPT_MASK
            probe.details.append(str(exc))
        return probe

    def commit_processing(self, frame_dir):
        probe = self._store.commit_processing(frame_dir)
        key = os.path.normcase(os.path.abspath(frame_dir))
        raw_path = self._raw_by_dir.pop(key, probe.raw_path if hasattr(probe, "raw_path") else None)
        if raw_path:
            self._appfiles.upsert(CacheEntry(
                raw_path=raw_path,
                frame_dir=os.path.abspath(frame_dir),
                processed_utc=utc_now_iso(),
                model_output_bytes=self._store.model_output_bytes(frame_dir),
            ))
        return probe

    def clear_model_outputs(self, frame_dir):
        def sync_registry():
            # Registry bytes always mirror what is actually on disk, including after a partial clear.
            key = os.path.normcase(os.path.abspath(frame_dir))
            for entry in self._appfiles.entries():
                if os.path.normcase(os.path.abspath(entry.frame_dir)) == key:
                    self._appfiles.upsert(replace(entry, model_output_bytes=self._store.model_output_bytes(frame_dir)))
                    break

        try:
            freed = self._store.clear_model_outputs(frame_dir)
        except FrameFolderError:
            sync_registry()
            raise
        sync_registry()
        return freed


class IntegratedGainLibrary:
    """Expose the full-frame convenience call used by the UI over the frozen core API."""

    def __init__(self, gain):
        self._gain = gain

    def __getattr__(self, name):
        return getattr(self._gain, name)

    def gain_map(self, view_src, view_out=None, keep=None, mask=None, params=None, bokeh_protect=0.0):
        if isinstance(view_src, FrameArrays):
            frame, mask, params = view_src, view_out, keep
            view_out = self._gain.blend(frame.mlwnet, frame.misc, mask)
            # W30: the same helper as the preview renderer; bokeh_protect 0 passes frame.keep through untouched (old path).
            frame_keep = resolve_keep(frame.keep, frame.bokeh, mask, bokeh_protect)
            return self._gain.gain_map(frame.view, view_out, frame_keep, mask, params)
        return self._gain.gain_map(view_src, view_out, keep, mask, params)


_BOKEH_LOCKS: dict[str, threading.Lock] = {}
_BOKEH_LOCKS_GUARD = threading.Lock()


def ensure_frame_bokeh(frames, frame, frame_dir):
    """Return frame.bokeh, creating it first when the frame has none (older frames; W30 wiring, W29 writes it at prep).

    Blocking (about 2 s per 24 MP on CPU): callers run it off the UI thread and WAIT; nobody renders with 0 instead. One
    computation per frame folder at a time (second caller waits and then finds the saved map). Saving the sidecar is
    best-effort: if it fails the computed map is still used and the failure is logged."""
    if frame.bokeh is not None:
        return frame.bokeh
    key = os.path.normcase(os.path.abspath(frame_dir)) if frame_dir else str(id(frame))
    with _BOKEH_LOCKS_GUARD:
        lock = _BOKEH_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if frame.bokeh is not None:
            return frame.bokeh
        loaded = None
        if frame_dir and hasattr(frames, "load_bokeh"):
            try:
                loaded = frames.load_bokeh(frame_dir)
            except Exception:  # corrupt sidecar: recompute
                loaded = None
        if loaded is None:
            loaded = bokeh_weight(frame.view)
            if frame_dir and hasattr(frames, "save_bokeh"):
                try:
                    frames.save_bokeh(frame_dir, loaded)
                except Exception as exc:
                    logging.getLogger("deblur").warning("bokeh map not saved: %r", exc)
        frame.bokeh = loaded
        return loaded


def runtime_config(repo_root: str | None = None):
    """Use this environment's interpreter and the configured main checkout for weights and helpers."""
    from app.contracts.worker import RuntimeConfig

    root = repo_root or os.environ.get(conventions.REPO_ROOT_ENV, conventions.REPO_ROOT_DEFAULT)
    return RuntimeConfig(
        python_models=sys.executable,
        python_decode=sys.executable,
        repo_root=str(Path(root).resolve()),
    )


def build_services(repo_root: str | None = None, app_dir: str | None = None) -> AppServices:
    root = repo_root or os.environ.get(conventions.REPO_ROOT_ENV, conventions.REPO_ROOT_DEFAULT)
    appfiles = AppFilesImpl(app_dir=app_dir)
    appfiles.configure_logging()
    gain = IntegratedGainLibrary(CoreGainLibrary())
    inspector = RawInspectorImpl()
    return AppServices(
        gain=gain,
        region=Renderer(gain),
        mask=NumpyMaskEngine(),
        history=PatchStore(),
        frames=IntegratedFrameStore(FileFrameStore(), appfiles),
        appfiles=appfiles,
        worker=Worker(runtime_config(root)),
        deps=create_manager(repo_root=root),
        raw=inspector,
        exporter=ExporterImpl(inspector=inspector),
    )
