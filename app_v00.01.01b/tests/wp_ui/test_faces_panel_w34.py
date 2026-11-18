"""V0101B-W34 faces controller tests (Qt-free core). Fake mask, history, face store; no models, no GPU."""
import numpy as np

from app.contracts.mask import MaskPatch
from app.contracts.params import Rect
from app.wp_core import faces as FC
from app.wp_ui import faces_panel as FP
from app.contracts.datatypes import FaceInfo


class FakeMask:
    def __init__(self, arr):
        self._m = np.asarray(arr, np.float32).copy()

    @property
    def mask(self):
        v = self._m.view()
        v.flags.writeable = False
        return v

    def apply_patch(self, patch, direction):
        data = patch.before if direction == "undo" else patch.after
        r = patch.rect
        self._m[r.y:r.y + r.h, r.x:r.x + r.w] = data
        return r


class FakeHistory:
    def __init__(self):
        self.undo_list, self.redo_list = [], []

    def push(self, p):
        self.undo_list.append(p)
        self.redo_list.clear()

    def undo(self):
        if not self.undo_list:
            return None
        p = self.undo_list.pop()
        self.redo_list.append(p)
        return p

    def redo(self):
        if not self.redo_list:
            return None
        p = self.redo_list.pop()
        self.undo_list.append(p)
        return p


class FakeStore:
    def __init__(self):
        self.infos = []
        self.crops = {}
        self.saves = 0

    def load_faces(self, frame_dir):
        return list(self.infos)

    def save_faces(self, frame_dir, infos):
        self.infos = list(infos)
        self.saves += 1

    def load_face_crop(self, frame_dir, index):
        c = self.crops.get(index)
        return None if c is None else np.asarray(c, np.float16)


def _undo(s, ctl):
    """Same order as MainWindow.undo: history pops, engine applies the before pixels, face hook runs."""
    p = s.history.undo()
    s.mask.apply_patch(p, "undo")
    return ctl.on_history(p, "undo")


def _redo(s, ctl):
    p = s.history.redo()
    s.mask.apply_patch(p, "redo")
    return ctl.on_history(p, "redo")


def _info(index, window, enabled=True, parsed=True, box=None):
    x0, y0, x1, y1 = window
    return FaceInfo(index=index, box=box or (x0 + 2, y0 + 2, x1 - 2, y1 - 2), score=0.9, rel_size=1.0,
                    enabled=enabled, source="auto", window=window, parsed=parsed)


def _setup(shape=(40, 40), base=0.2):
    s = type("S", (), {})()
    s.mask = FakeMask(np.full(shape, base, np.float32))
    s.history = FakeHistory()
    store = FakeStore()
    calls = {"rewrite": [], "persist": 0}
    ctl = FP.FacesController(s, store, "frame", lambda infos: calls["rewrite"].append(list(infos)),
                             lambda: calls.__setitem__("persist", calls["persist"] + 1))
    return s, store, ctl, calls


def test_readout_text():
    s, store, ctl, _ = _setup()
    assert ctl.readout() == "Faces found: 0"
    store.infos = [_info(0, (0, 0, 10, 10)), _info(1, (20, 20, 30, 30), enabled=False)]
    assert ctl.readout() == "Faces found: 2 (1 masked)"


def test_toggle_off_then_undo_restores_mask_and_flag():
    s, store, ctl, calls = _setup()
    store.infos = [_info(0, (5, 5, 25, 25))]
    store.crops[0] = np.full((20, 20), 1.0, np.float16)
    s.mask._m[:] = 0.5
    before = s.mask._m.copy()
    assert ctl.toggle(0, False) is True
    assert not store.infos[0].enabled
    assert np.allclose(s.mask._m[5:25, 5:25], 0.0, atol=1e-6)  # face fully removed (mask 0.5 - 1.0 * 0.5 ... clipped)
    assert _undo(s, ctl) is True
    assert np.array_equal(s.mask._m, before)
    assert store.infos[0].enabled is True
    assert calls["rewrite"], "auto mask rewritten"


def test_toggle_on_is_max():
    s, store, ctl, _ = _setup()
    store.infos = [_info(0, (5, 5, 15, 15), enabled=False)]
    store.crops[0] = np.full((10, 10), 0.7, np.float16)
    s.mask._m[:] = 0.2
    ctl.toggle(0, True)
    assert np.allclose(s.mask._m[5:15, 5:15], 0.7, atol=1e-3)
    assert np.allclose(s.mask._m[0:5, :], 0.2)


def test_toggle_off_keeps_enabled_neighbour():
    s, store, ctl, _ = _setup()
    store.infos = [_info(0, (5, 5, 15, 15)), _info(1, (10, 10, 20, 20))]
    store.crops[0] = np.full((10, 10), 1.0, np.float16)
    store.crops[1] = np.full((10, 10), 0.5, np.float16)
    s.mask._m[:] = 1.0
    ctl.toggle(0, False)
    # overlap (10..14, 10..14): neighbour 0.5 stays; the face's own contribution is removed there
    overlap = s.mask._m[10:15, 10:15]
    assert np.allclose(overlap, 1.0 - 1.0 * (1.0 - 0.5), atol=1e-3)
    # outside the neighbour: face removed entirely
    assert np.allclose(s.mask._m[5:9, 5:9], 0.0, atol=1e-3)


def test_add_click_applies_max_and_is_undoable():
    s, store, ctl, _ = _setup()
    store.infos = [_info(0, (0, 0, 5, 5))]
    s.mask._m[:] = 0.1
    store.infos.append(_info(1, (20, 20, 30, 30)))
    store.crops[1] = np.full((10, 10), 0.9, np.float16)
    assert ctl.adopt_added(1) is True
    assert np.allclose(s.mask._m[20:30, 20:30], 0.9, atol=1e-3)
    assert _undo(s, ctl) is True
    assert np.allclose(s.mask._m[20:30, 20:30], 0.1, atol=1e-3)
    assert [f.index for f in store.infos if f.enabled] == [0]


def test_detect_keep_leaves_existing_pixels_and_adds_new_face():
    s, store, ctl, _ = _setup()
    old = [_info(0, (0, 0, 8, 8))]
    store.infos = list(old)
    s.mask._m[:] = 0.3
    s.mask._m[30:35, 30:35] = 0.6  # existing brush edit away from the new face
    store.infos.append(_info(1, (20, 20, 30, 30)))
    store.crops[1] = np.full((10, 10), 0.8, np.float16)
    ctl.adopt_detect(old, replace_mask=False, shape=(40, 40))
    assert np.allclose(s.mask._m[30:35, 30:35], 0.6)
    assert np.allclose(s.mask._m[20:30, 20:30], 0.8, atol=1e-3)
    assert np.allclose(s.mask._m[0:5, 0:5], 0.3)
    assert _undo(s, ctl) is True
    assert [f.index for f in store.infos] == [0]


def test_detect_replace_one_undo_restores_old_mask():
    s, store, ctl, _ = _setup()
    store.infos = [_info(0, (0, 0, 8, 8))]
    s.mask._m[:] = 0.25
    old_mask = s.mask._m.copy()
    new_union = np.zeros((40, 40), np.float32)
    new_union[10:20, 10:20] = 1.0
    store.infos = [_info(0, (10, 10, 20, 20))]
    ctl.adopt_detect([_info(0, (0, 0, 8, 8))], replace_mask=True, shape=(40, 40), new_union=new_union)
    assert np.array_equal(s.mask._m, new_union)
    _undo(s, ctl)
    assert np.array_equal(s.mask._m, old_mask)


def test_unparsed_face_toggles_flag_only():
    s, store, ctl, _ = _setup()
    store.infos = [_info(0, (0, 0, 10, 10), parsed=False)]
    before = s.mask._m.copy()
    assert ctl.toggle(0, False) is True
    assert not store.infos[0].enabled
    assert np.array_equal(s.mask._m, before)
    assert len(s.history.undo_list) == 1  # flag change is one undo step, with no pixel change
    assert s.history.undo_list[0].nbytes == 0


def test_non_face_patch_is_ignored_by_on_history():
    s, store, ctl, _ = _setup()
    p = MaskPatch(rect=Rect(0, 0, 1, 1), before=np.zeros((1, 1), np.float32),
                  after=np.ones((1, 1), np.float32), nbytes=8)
    assert ctl.on_history(p, "undo") is False


def test_patch_for_region_none_when_unchanged():
    m = np.full((4, 4), 0.5, np.float32)
    assert FP.patch_for_region(m, Rect(0, 0, 4, 4), m.copy()) is None


def test_toggle_same_state_is_noop():
    s, store, ctl, _ = _setup()
    store.infos = [_info(0, (0, 0, 10, 10))]
    store.crops[0] = np.ones((10, 10), np.float16)
    assert ctl.toggle(0, True) is False
    assert s.history.undo_list == []
