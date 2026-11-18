"""WP-04 undo/redo patch store contract (spec 7).

Rules: one undo step = one stroke (one MaskPatch). push() after undo discards all redo steps.
Undo + redo share ONE cap, conventions.HISTORY_CAP_BYTES (1 GiB), counted as sum of MaskPatch.nbytes.
When over the cap, OLDEST undo steps are dropped first, then the redo steps farthest from the present.
A single patch larger than the cap is kept as the only step. History is cleared when a frame closes.
No step counter is exposed to the UI (spec 2.5); counts exist for tests only.
"""
from typing import Optional, Protocol, runtime_checkable

from .mask import MaskPatch


@runtime_checkable
class PatchHistory(Protocol):

    def __init__(self, cap_bytes: int = ...) -> None:
        """cap_bytes defaults to conventions.HISTORY_CAP_BYTES; tests may pass a small cap."""
        ...

    def push(self, patch: MaskPatch) -> None:
        """Record a new stroke; clears redo; enforces the cap."""
        ...

    def undo(self) -> Optional[MaskPatch]:
        """Pop the newest undo step onto the redo stack and return it (caller applies patch.before). None if empty."""
        ...

    def redo(self) -> Optional[MaskPatch]:
        """Pop the newest redo step onto the undo stack and return it (caller applies patch.after). None if empty."""
        ...

    def can_undo(self) -> bool: ...

    def can_redo(self) -> bool: ...

    def clear(self) -> None:
        """Drop everything (frame closed)."""
        ...

    @property
    def total_bytes(self) -> int:
        """Bytes held by undo + redo patches; <= cap unless a single oversize patch is the only step."""
        ...

    @property
    def counts(self) -> tuple:
        """(undo_steps, redo_steps). Tests only; never shown to USER."""
        ...
