"""WP-04 acceptance tests for PatchHistory. Synthetic patches only (no RAW, no GPU, no real fixtures)."""
import random

import numpy as np
import pytest

from app.contracts import conventions
from app.contracts.mask import MaskPatch
from app.contracts.params import Rect
from app.wp_history.history import PatchHistory


def make_patch(nbytes_target: int, tag: int = 0) -> MaskPatch:
    """Synthetic patch whose before+after bytes equal nbytes_target (rounded to float32 pairs)."""
    n = max(1, nbytes_target // 8)  # two float32 arrays of n elements -> 8*n bytes
    before = np.full((1, n), float(tag), dtype=np.float32)
    after = np.full((1, n), float(tag) + 0.5, dtype=np.float32)
    rect = Rect(0, 0, n, 1)
    return MaskPatch(rect=rect, before=before, after=after, nbytes=before.nbytes + after.nbytes)


def test_acceptance_1_sequence_push_undo_redo():
    h = PatchHistory(cap_bytes=10**9)
    a, b, c, d = (make_patch(1024, t) for t in range(4))
    h.push(a)
    h.push(b)
    h.push(c)
    assert h.undo() is c
    assert h.undo() is b
    assert h.redo() is b
    h.push(d)
    assert not h.can_redo()
    assert h.redo() is None
    assert h.undo() is d


def test_acceptance_2_random_ops_respect_cap():
    cap = 10 * 2**20
    h = PatchHistory(cap_bytes=cap)
    rng = random.Random(1234)
    for _ in range(10_000):
        op = rng.random()
        if op < 0.5:
            size = rng.randint(1024, 4 * 2**20)
            h.push(make_patch(size, rng.randint(0, 9)))
        elif op < 0.75:
            h.undo()
        else:
            h.redo()
        undo_n, redo_n = h.counts
        if undo_n + redo_n == 1:
            # exactly one step: allowed to exceed cap only if that step is oversize
            continue
        assert h.total_bytes <= cap


def test_acceptance_2_single_oversize_step_allowed_alone():
    # Only the explicit "exactly one step larger than cap" exception may exceed the cap.
    cap = 10 * 2**20
    h = PatchHistory(cap_bytes=cap)
    rng = random.Random(99)
    for _ in range(10_000):
        if rng.random() < 0.6:
            h.push(make_patch(rng.randint(1024, 4 * 2**20)))
        elif rng.random() < 0.5:
            h.undo()
        else:
            h.redo()
        if h.total_bytes > cap:
            assert sum(h.counts) == 1


def test_acceptance_3_oldest_undo_dropped_first():
    p1, p2, p3 = make_patch(4096, 1), make_patch(4096, 2), make_patch(4096, 3)
    h = PatchHistory(cap_bytes=p1.nbytes + p2.nbytes)  # room for exactly two
    h.push(p1)
    h.push(p2)
    h.push(p3)  # total would be 3 * size; p1 (oldest undo) must go
    assert h.counts == (2, 0)
    assert h.undo() is p3
    assert h.undo() is p2
    assert h.undo() is None


def test_redo_steps_evicted_farthest_first_when_undo_empty():
    size = 4096
    h = PatchHistory(cap_bytes=size * 2)
    p1, p2 = make_patch(size, 1), make_patch(size, 2)
    h.push(p1)
    h.push(p2)
    assert h.undo() is p2
    assert h.undo() is p1
    # undo empty, redo = [p1 (farthest), p2 (nearest)], total = 2 * size, at cap.
    # Pushing clears redo first, so redo eviction is only reachable via an oversize push path:
    big = make_patch(size * 3, 3)
    h.push(big)  # clears redo; big alone exceeds cap -> only step kept
    assert h.counts == (1, 0)
    assert h.undo() is big
    assert h.redo() is big


def test_acceptance_4_oversize_patch_is_only_step_and_undo_redo_work():
    cap = 64 * 1024
    small = make_patch(4096, 1)
    big = make_patch(cap * 4, 2)
    h = PatchHistory(cap_bytes=cap)
    h.push(small)
    h.push(big)
    assert h.counts == (1, 0)  # small dropped, oversize kept alone
    assert h.total_bytes == big.nbytes > cap
    assert h.undo() is big
    assert h.counts == (0, 1)
    assert h.redo() is big
    assert h.counts == (1, 0)


def test_acceptance_5_returned_patches_are_same_objects_and_bit_exact():
    h = PatchHistory(cap_bytes=10**9)
    p = make_patch(8192, 7)
    before_copy = p.before.copy()
    after_copy = p.after.copy()
    h.push(p)
    assert h.undo() is p
    assert h.redo() is p
    assert np.array_equal(p.before, before_copy)
    assert np.array_equal(p.after, after_copy)
    assert p.before.tobytes() == before_copy.tobytes()
    assert p.after.tobytes() == after_copy.tobytes()


def test_acceptance_6_default_cap_is_1_gib_and_counts_exposed_for_tests_only():
    assert conventions.HISTORY_CAP_BYTES == 2**30
    h = PatchHistory()
    assert h.cap_bytes == 2**30
    assert h.counts == (0, 0)


def test_total_bytes_tracks_undo_and_redo():
    h = PatchHistory(cap_bytes=10**9)
    a, b = make_patch(1024, 1), make_patch(2048, 2)
    h.push(a)
    h.push(b)
    assert h.total_bytes == a.nbytes + b.nbytes
    h.undo()
    assert h.total_bytes == a.nbytes + b.nbytes  # undo moves bytes, does not free them
    h.clear()
    assert h.total_bytes == 0
    assert h.counts == (0, 0)
    assert not h.can_undo() and not h.can_redo()


@pytest.mark.parametrize("n", [1, 2, 3])
def test_push_clears_redo(n):
    h = PatchHistory(cap_bytes=10**9)
    patches = [make_patch(1024, i) for i in range(n)]
    for p in patches:
        h.push(p)
    for _ in range(n):
        h.undo()
    h.push(make_patch(1024, 99))
    assert h.counts == (1, 0)
