"""Real transports for DependencyManager (WP-08). Network is used only when the app or a manual/realdata test calls them.

Kinds: gdrive_file (gdown), gdrive_folder_zip (gdown folder, then the archive file), github_release (HTTPS URL),
hf_file (huggingface_hub), git (clone at a pinned commit). Each writes its result to dest_path (git: a directory).
Integrity checks are NOT done here; DependencyManagerImpl verifies size and SHA-256 after fetch.
"""
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from typing import Any, Dict, Optional

from app.contracts.datatypes import CancelToken, Progress, ProgressCallback
from app.contracts.errors import DownloadError, OperationCancelled


def _check_cancel(cancel: Optional[CancelToken]) -> None:
    if cancel is not None and cancel.is_cancelled():
        raise OperationCancelled("cancelled")


def _rm(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path, ignore_errors=True)
    elif os.path.lexists(path):
        os.remove(path)


def _run_cancellable(fn, cancel: Optional[CancelToken]):
    """Run fn(event) in a thread. When the CancelToken is set, set the threading.Event fn was given and wait."""
    ev = threading.Event()
    result: Dict[str, Any] = {}

    def target():
        try:
            result["value"] = fn(ev)
        except BaseException as e:  # re-raised in the caller thread
            result["error"] = e

    th = threading.Thread(target=target, daemon=True)
    th.start()
    while th.is_alive():
        th.join(0.25)
        if cancel is not None and cancel.is_cancelled():
            ev.set()
            th.join()
            raise OperationCancelled("download cancelled")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _run_git(args, cancel: Optional[CancelToken]) -> str:
    proc = subprocess.Popen(["git", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    while True:
        try:
            out, err = proc.communicate(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            if cancel is not None and cancel.is_cancelled():
                proc.kill()
                proc.communicate()
                raise OperationCancelled("git cancelled")
    if proc.returncode != 0:
        raise DownloadError(f"git {args[0] if args[0] != '-C' else args[2]} failed: "
                            f"{err.decode(errors='replace').strip()[-300:]}")
    return out.decode(errors="replace")


def _gdrive_file(source: Dict[str, Any], dest: str, progress: Optional[ProgressCallback], cancel) -> None:
    import gdown
    t0 = time.monotonic()

    def gdown_progress(done: int, total: Optional[int]) -> None:
        if progress is not None:
            frac = (done / total) if total else None
            progress(Progress(stage="download", fraction=frac, elapsed_s=time.monotonic() - t0))

    def call(ev):
        return gdown.download(id=source["id"], output=dest, quiet=True, cancel=ev,
                              progress=gdown_progress if progress is not None else None)

    result = _run_cancellable(call, cancel)
    if result is None or not os.path.isfile(dest):
        raise DownloadError(f"gdrive file {source['id']}: gdown returned no file")


def _gdrive_folder(source: Dict[str, Any], dest: str, progress, cancel) -> None:
    # gdown.download_folder has no cancel hook; cancel is checked before and after the folder download only.
    import gdown
    name = source["archive_name"]
    tmpdir = dest + ".folder"
    _rm(tmpdir)
    os.makedirs(tmpdir)
    try:
        _check_cancel(cancel)
        gdown.download_folder(url=source["folder_url"], output=tmpdir, quiet=True)
        _check_cancel(cancel)
        hits = [os.path.join(root, name) for root, _, files in os.walk(tmpdir) if name in files]
        if len(hits) != 1:
            raise DownloadError(f"archive {name!r} found {len(hits)} times in folder download")
        shutil.move(hits[0], dest)
    finally:
        _rm(tmpdir)


def _http(url: str, dest: str, progress: Optional[ProgressCallback], cancel) -> None:
    t0 = time.monotonic()
    with urllib.request.urlopen(url, timeout=60) as resp, open(dest, "wb") as f:
        total = resp.headers.get("Content-Length")
        total = int(total) if total and total.isdigit() else None
        done = 0
        while True:
            _check_cancel(cancel)
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if progress is not None:
                progress(Progress(stage="download", fraction=(done / total) if total else None,
                                  elapsed_s=time.monotonic() - t0))


def _hf(source: Dict[str, Any], dest: str, progress, cancel) -> None:
    # Only the main file is fetched. source["extra"] (config/preprocessor files) is NOT fetched and NOT verified.
    from huggingface_hub import hf_hub_download
    tmpdir = dest + ".hf"
    _rm(tmpdir)
    os.makedirs(tmpdir)
    try:
        _check_cancel(cancel)
        path = hf_hub_download(repo_id=source["repo"], filename=source["path"], local_dir=tmpdir)
        shutil.move(path, dest)
    finally:
        _rm(tmpdir)


def _git(source: Dict[str, Any], dest: str, cancel) -> None:
    _run_git(["clone", "--quiet", source["url"], dest], cancel)
    _check_cancel(cancel)
    _run_git(["-C", dest, "-c", "advice.detachedHead=false", "checkout", "--quiet", source["commit"]], cancel)
    head = _run_git(["-C", dest, "rev-parse", "HEAD"], cancel).strip()
    if head != source["commit"]:
        raise DownloadError(f"git HEAD {head} != pinned commit {source['commit']}")


class RealFetcher:
    """Network transport. Implements the Fetcher protocol (app/contracts/deps.py)."""

    def fetch(self, source: Dict[str, Any], dest_path: str, progress: Optional[ProgressCallback],
              cancel: Optional[CancelToken]) -> None:
        kind = source.get("kind")
        if kind == "gdrive_file":
            _gdrive_file(source, dest_path, progress, cancel)
        elif kind == "gdrive_folder_zip":
            _gdrive_folder(source, dest_path, progress, cancel)
        elif kind == "github_release":
            _http(source["url"], dest_path, progress, cancel)
        elif kind == "hf_file":
            _hf(source, dest_path, progress, cancel)
        elif kind == "git":
            _git(source, dest_path, cancel)
        else:
            raise DownloadError(f"no fetch route for source kind {kind!r}")
