"""WP-08 DependencyManager: startup check (size only), full SHA-256 check, verified redownload, warning badge.

Contract: app/contracts/deps.py. Items come only from app/contracts/dependencies.json (or an injected list in tests).
Paths are relative to the repo root (DEBLUR_REPO_ROOT, default = main checkout).
"""
import json
import os
import shutil
import stat
import time
from typing import Dict, Iterable, List, Optional, Tuple

from app.contracts import conventions
from app.contracts.datatypes import CancelToken, Progress, ProgressCallback
from app.contracts.deps import BadgeState, DepState, DepStatus, DependencyItem, Feature
from app.contracts.errors import ContractViolation, DownloadError, HashMismatchError, OperationCancelled

from .fetchers import RealFetcher

HASH_CHUNK = 8 << 20
ARCHIVE_KIND = "gdrive_folder_zip"
GIT_KIND = "git"
NONE_KIND = "none"
OK_STATES = (DepState.OK, DepState.VERIFIED)
REDOWNLOAD_STATES = (DepState.MISSING, DepState.SIZE_MISMATCH, DepState.HASH_MISMATCH)
DEFAULT_MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "contracts", "dependencies.json")


def _check_cancel(cancel: Optional[CancelToken]) -> None:
    if cancel is not None and cancel.is_cancelled():
        raise OperationCancelled("cancelled")


def load_manifest(manifest_path: str = DEFAULT_MANIFEST) -> Tuple[List[DependencyItem], Dict[str, str]]:
    """Parse dependencies.json. Returns (items, notes); notes maps key -> 'status' or 'note' text shown in messages."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("schema") != "deblur.dependencies" or data.get("schema_version") != 1:
        raise ContractViolation(f"unsupported dependency manifest: {manifest_path}")
    items: List[DependencyItem] = []
    notes: Dict[str, str] = {}
    for raw in data["items"]:
        items.append(DependencyItem(
            key=raw["key"], label=raw["label"], rel_path=raw["rel_path"], bytes=raw["bytes"], sha256=raw["sha256"],
            features=frozenset(Feature(f) for f in raw["features"]), source=dict(raw["source"])))
        note = " ".join(p for p in (raw.get("status"), raw.get("note")) if p)
        if note:
            notes[raw["key"]] = note
    return items, notes


def _sha256_file(path: str, cancel: Optional[CancelToken]) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            _check_cancel(cancel)
            chunk = f.read(HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _remove_path(path: str) -> None:
    def _onerror(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, onerror=_onerror)
    elif os.path.lexists(path):
        os.remove(path)


def _extract_member(item: DependencyItem, archive: str, dest: str, cancel: Optional[CancelToken]) -> None:
    import zipfile
    member = item.source["member"]
    try:
        zf = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as e:
        raise DownloadError(f"{item.key}: archive is not a zip file") from e
    with zf:
        names = zf.namelist()
        matches = [n for n in names if n == member] or [n for n in names if n.split("/")[-1] == member.split("/")[-1]]
        if len(matches) != 1:
            raise DownloadError(f"{item.key}: member {member!r} found {len(matches)} times in archive")
        with zf.open(matches[0]) as src, open(dest, "wb") as out:
            while True:
                _check_cancel(cancel)
                chunk = src.read(HASH_CHUNK)
                if not chunk:
                    break
                out.write(chunk)


def _emit(progress: Optional[ProgressCallback], t0: float, stage: str, fraction: Optional[float], msg: str = "") -> None:
    if progress is not None:
        progress(Progress(stage=stage, fraction=fraction, elapsed_s=time.monotonic() - t0, message=msg))


class DependencyManagerImpl:
    """Implements the DependencyManager protocol. fetcher defaults to RealFetcher (network); tests inject a fake."""

    def __init__(self, repo_root: Optional[str] = None, items: Optional[Iterable[DependencyItem]] = None,
                 fetcher=None, manifest_path: Optional[str] = None):
        root = repo_root or os.environ.get(conventions.REPO_ROOT_ENV) or conventions.REPO_ROOT_DEFAULT
        self._root = os.path.abspath(root)
        if items is None:
            loaded, self._notes = load_manifest(manifest_path or DEFAULT_MANIFEST)
            self._items = loaded
        else:
            self._items = list(items)
            self._notes = {}
        self._by_key: Dict[str, DependencyItem] = {}
        for it in self._items:
            if it.key in self._by_key:
                raise ContractViolation(f"duplicate dependency key {it.key!r}")
            self._by_key[it.key] = it
        self._fetcher = fetcher if fetcher is not None else RealFetcher()

    # --- protocol -----------------------------------------------------------------------------
    def items(self) -> List[DependencyItem]:
        return list(self._items)

    def abs_path(self, item: DependencyItem) -> str:
        return os.path.join(self._root, *item.rel_path.split("/"))

    def check(self, full_hash: bool = False) -> List[DepStatus]:
        return [self._classify(it, full_hash, None) for it in self._items]

    def badge(self, statuses: List[DepStatus]) -> BadgeState:
        problems = [s for s in statuses if s.state not in OK_STATES]
        disabled = set()
        for s in problems:
            disabled |= set(s.item.features)
        download = sum((s.item.bytes or 0) for s in problems
                       if s.state in REDOWNLOAD_STATES and self._downloadable(s.item))
        return BadgeState(visible=bool(problems), problems=problems,
                          disabled_features=frozenset(disabled), download_bytes=download)

    def redownload(self, keys: List[str], progress: Optional[ProgressCallback] = None,
                   cancel: Optional[CancelToken] = None) -> List[DepStatus]:
        t0 = time.monotonic()
        out: List[DepStatus] = []
        for key in keys:
            item = self._by_key.get(key)
            if item is None:
                raise ContractViolation(f"unknown dependency key {key!r}")
            _check_cancel(cancel)
            if not self._downloadable(item):
                out.append(DepStatus(item, DepState.NOT_DOWNLOADABLE, None, self._msg(item, "no recorded source")))
                continue
            out.append(self._redownload_one(item, progress, cancel, t0))
        return out

    # --- internals ----------------------------------------------------------------------------
    def _msg(self, item: DependencyItem, text: str) -> str:
        note = self._notes.get(item.key)
        return f"{text} [{note}]" if note else text

    @staticmethod
    def _downloadable(item: DependencyItem) -> bool:
        return item.source.get("kind") not in (None, NONE_KIND)

    def _classify(self, item: DependencyItem, full_hash: bool, cancel: Optional[CancelToken]) -> DepStatus:
        path = self.abs_path(item)

        def absent(text: str) -> DepStatus:
            st = DepState.MISSING if self._downloadable(item) else DepState.NOT_DOWNLOADABLE
            return DepStatus(item, st, None, self._msg(item, text))

        if item.bytes is None:                       # repos at a commit, python env: existence only
            if os.path.exists(path):
                return DepStatus(item, DepState.OK, None, self._msg(item, "present (existence only)"))
            return absent("missing")
        if not os.path.isfile(path):
            return absent("missing")
        actual = os.path.getsize(path)
        if actual != item.bytes:
            return DepStatus(item, DepState.SIZE_MISMATCH, actual,
                             self._msg(item, f"size {actual} != {item.bytes}"))
        if full_hash and item.sha256 is not None:
            if _sha256_file(path, cancel) != item.sha256:
                return DepStatus(item, DepState.HASH_MISMATCH, actual, self._msg(item, "sha256 mismatch"))
            return DepStatus(item, DepState.VERIFIED, actual, self._msg(item, "size and sha256 match"))
        return DepStatus(item, DepState.OK, actual, self._msg(item, "size matches (hash not checked)"))

    def _verify(self, item: DependencyItem, path: str, cancel: Optional[CancelToken],
                exp_bytes: Optional[int], exp_sha: Optional[str], what: str) -> None:
        size = os.path.getsize(path)
        if exp_bytes is not None and size != exp_bytes:
            raise HashMismatchError(f"{item.key}: {what} size {size} != {exp_bytes}; download rejected",
                                    item.key, exp_sha or "", "", exp_bytes, size)
        if exp_sha is not None:
            digest = _sha256_file(path, cancel)
            if digest != exp_sha:
                raise HashMismatchError(f"{item.key}: {what} sha256 mismatch; download rejected",
                                        item.key, exp_sha, digest, exp_bytes or 0, size)

    def _redownload_one(self, item: DependencyItem, progress, cancel, t0: float) -> DepStatus:
        target = self.abs_path(item)
        if item.source["kind"] == GIT_KIND:
            return self._redownload_git(item, target, progress, cancel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        temp = target + ".download"
        member_tmp = target + ".member.download"
        _remove_path(temp)
        _remove_path(member_tmp)
        try:
            self._fetcher.fetch(item.source, temp, progress, cancel)
            _check_cancel(cancel)
            src = temp
            if item.source["kind"] == ARCHIVE_KIND:
                _emit(progress, t0, "verify", None, "archive")
                self._verify(item, temp, cancel, item.source.get("archive_bytes"),
                             item.source.get("archive_sha256"), "archive")
                _extract_member(item, temp, member_tmp, cancel)
                src = member_tmp
            _emit(progress, t0, "verify", None, "member" if src != temp else "file")
            self._verify(item, src, cancel, item.bytes, item.sha256, "file")
            os.replace(src, target)
        finally:
            _remove_path(temp)
            _remove_path(member_tmp)
        if os.path.isfile(target):
            size = os.path.getsize(target)
        else:
            size = None
        state = DepState.VERIFIED if item.sha256 is not None else DepState.OK
        return DepStatus(item, state, size, self._msg(item, "fetched and verified"))

    def _redownload_git(self, item: DependencyItem, target: str, progress, cancel) -> DepStatus:
        if os.path.exists(target):
            return DepStatus(item, DepState.OK, None, self._msg(item, "present; not re-cloned (move it aside to re-clone)"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        temp = target + ".download"
        _remove_path(temp)
        try:
            self._fetcher.fetch(item.source, temp, progress, cancel)
            _check_cancel(cancel)
            os.replace(temp, target)
        finally:
            _remove_path(temp)
        return DepStatus(item, DepState.OK, None, self._msg(item, f"cloned at commit {item.source.get('commit', '?')}"))


def create_manager(repo_root: Optional[str] = None, fetcher=None) -> DependencyManagerImpl:
    """Convenience constructor used by integration (WP-11): real manifest, real fetcher unless one is injected."""
    return DependencyManagerImpl(repo_root=repo_root, fetcher=fetcher)
