"""WP-08 dependency check and redownload contract (spec 10).

Data: app/contracts/dependencies.json (schemas/dependencies.schema.json). Sources come ONLY from that file,
which is transcribed from docs/MODELS_AND_WEIGHTS.md. Paths are relative to RuntimeConfig.repo_root.
Startup check: existence + byte size only. Full SHA-256 only after a redownload or on explicit request.
Missing items never block the app; they disable features (Feature) and drive the warning badge.
Downloads go to a temp file in the target folder (<name>.download), are size+SHA-256 verified, then os.replace()d.
On mismatch the temp file is deleted and errors.HashMismatchError is raised. Never overwrite a good file with an unverified one.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Protocol, runtime_checkable

from .datatypes import CancelToken, ProgressCallback


class Feature(str, Enum):
    PROCESS = "process"          # MLWNet + MISC weights and repos: "Process new frame"
    FACE_MASK = "face_mask"      # auto face mask; if missing, processing runs with an all-black default
    PYTHON_ENV = "python_env"    # not downloadable; clear error + instructions


class DepState(str, Enum):
    OK = "ok"                    # exists, size matches (hash not checked)
    VERIFIED = "verified"        # exists, size and SHA-256 match
    MISSING = "missing"
    SIZE_MISMATCH = "size_mismatch"
    HASH_MISMATCH = "hash_mismatch"
    NOT_DOWNLOADABLE = "not_downloadable"   # missing and no recorded source (e.g. python env)


@dataclass(frozen=True)
class DependencyItem:
    """One row of dependencies.json. source: {'kind': 'gdrive_file'|'gdrive_folder_zip'|'github_release'|'git'|'url'|'none',
    ...kind-specific keys...}. sha256 may be None for items checked by existence only (repos at a commit, python env)."""
    key: str
    label: str
    rel_path: str
    bytes: Optional[int]
    sha256: Optional[str]
    features: FrozenSet[Feature]
    source: Dict[str, Any]


@dataclass(frozen=True)
class DepStatus:
    item: DependencyItem
    state: DepState
    actual_bytes: Optional[int]
    message: str = ""


@dataclass(frozen=True)
class BadgeState:
    """Persistent warning badge (spec 10). visible = any item not OK/VERIFIED. download_bytes: total of downloadable missing items."""
    visible: bool
    problems: List[DepStatus]
    disabled_features: FrozenSet[Feature]
    download_bytes: int


@runtime_checkable
class Fetcher(Protocol):
    """Transport used by DependencyManager; injected so tests never touch the network."""

    def fetch(self, source: Dict[str, Any], dest_path: str, progress: Optional[ProgressCallback],
              cancel: Optional[CancelToken]) -> None:
        """Download `source` to dest_path (a temp path). Raises errors.DownloadError / OperationCancelled."""
        ...


@runtime_checkable
class DependencyManager(Protocol):

    def items(self) -> List[DependencyItem]: ...

    def check(self, full_hash: bool = False) -> List[DepStatus]:
        """Startup check (size only) or full SHA-256 when full_hash=True. Startup check must take < 1 s."""
        ...

    def badge(self, statuses: List[DepStatus]) -> BadgeState: ...

    def redownload(self, keys: List[str], progress: Optional[ProgressCallback] = None,
                   cancel: Optional[CancelToken] = None) -> List[DepStatus]:
        """Fetch, verify size + SHA-256, move into place. Archive sources (zip) are verified as archives
        (recorded zip hash) and the member is extracted and verified too. Returns final statuses (VERIFIED or error state)."""
        ...
