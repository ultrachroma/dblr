"""WP-04 implementation of app.contracts.history.PatchHistory.

undo: list, last element = newest step. redo: list, last element = next step to redo (nearest the present).
Patches are stored by reference (never copied). Bytes are counted as MaskPatch.nbytes.
"""
from typing import List, Optional

from app.contracts import conventions
from app.contracts.mask import MaskPatch


class PatchStore:
    """Undo/redo patch store with one shared byte cap over undo + redo."""

    def __init__(self, cap_bytes: int = conventions.HISTORY_CAP_BYTES) -> None:
        self._cap = int(cap_bytes)
        self._undo: List[MaskPatch] = []
        self._redo: List[MaskPatch] = []
        self._total = 0

    @property
    def cap_bytes(self) -> int:
        return self._cap

    @property
    def total_bytes(self) -> int:
        return self._total

    @property
    def counts(self) -> tuple:
        return (len(self._undo), len(self._redo))

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def push(self, patch: MaskPatch) -> None:
        # Pushing after undo discards all redo steps.
        for p in self._redo:
            self._total -= p.nbytes
        self._redo.clear()
        self._undo.append(patch)
        self._total += patch.nbytes
        self._enforce_cap()

    def undo(self) -> Optional[MaskPatch]:
        if not self._undo:
            return None
        patch = self._undo.pop()
        self._redo.append(patch)
        return patch

    def redo(self) -> Optional[MaskPatch]:
        if not self._redo:
            return None
        patch = self._redo.pop()
        self._undo.append(patch)
        return patch

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._total = 0

    def _enforce_cap(self) -> None:
        # Drop oldest undo first, then the redo step farthest from the present (index 0).
        # Never drop the last remaining step: a single oversize patch is kept alone.
        while self._total > self._cap and (len(self._undo) + len(self._redo)) > 1:
            if self._undo:
                victim = self._undo.pop(0)
            else:
                victim = self._redo.pop(0)
            self._total -= victim.nbytes


PatchHistory = PatchStore
