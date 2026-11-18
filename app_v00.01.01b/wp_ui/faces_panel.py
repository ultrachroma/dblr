"""V0101B-W34 faces controller (S4/S5): toggle, add-face and detect as undoable mask patches.

Qt-free core. Mask writes go through services.mask.apply_patch (existing engine API) and services.history.push,
so undo/redo use the existing patch store. Face list changes are recorded as full before/after snapshots of
faces.json next to the patch; on_history() flips them back on undo/redo. Detect 'Replace' records a mask-only
step (its old face crops are gone; see report).
"""
from dataclasses import replace

import numpy as np

from app.contracts.mask import MaskPatch
from app.contracts.params import Rect
from app.contracts.params import FaceDetectParams
from app.wp_core import faces as FC


def patch_for_region(mask, rect: Rect, after):
    """MaskPatch that turns the current mask region into `after` (rect-shaped). None if nothing changes.
    The patch is narrowed to the changed bounding box so the history cap counts only real change."""
    if after.shape != (rect.h, rect.w):
        raise ValueError("after must match rect shape")
    before = np.array(mask[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w], np.float32)
    after = np.asarray(after, np.float32)
    diff = before != after
    if not diff.any():
        return None
    rows = np.flatnonzero(diff.any(axis=1))
    cols = np.flatnonzero(diff.any(axis=0))
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    b = np.ascontiguousarray(before[r0:r1, c0:c1])
    a = np.ascontiguousarray(after[r0:r1, c0:c1])
    sub = Rect(rect.x + c0, rect.y + r0, c1 - c0, r1 - r0)
    return MaskPatch(rect=sub, before=b, after=a, nbytes=b.nbytes + a.nbytes)


def _empty_patch():
    """Zero-size patch: a history step that changes no pixels (used for face flag-only steps)."""
    return MaskPatch(rect=Rect(0, 0, 0, 0), before=np.zeros((0, 0), np.float32), after=np.zeros((0, 0), np.float32), nbytes=0)


def _window_rect(window):
    x0, y0, x1, y1 = (int(v) for v in window)
    return Rect(x0, y0, x1 - x0, y1 - y0)


class FacesController:
    def __init__(self, services, store, frame_dir, rewrite_auto_mask, persist_mask):
        """services: needs .mask (apply_patch, mask) and .history (push, undo, redo).
        store: faces API (load_faces, save_faces, load_face_crop). rewrite_auto_mask(infos): writes auto_mask.npy.
        persist_mask(): saves the current mask (the window passes frames.save_mask)."""
        self.s = services
        self.store = store
        self.frame_dir = str(frame_dir)
        self._rewrite = rewrite_auto_mask
        self._persist = persist_mask
        self._records = []  # (patch, old_infos or None, new_infos or None)

    # ----- reads
    def faces(self):
        return sorted(list(self.store.load_faces(self.frame_dir) or []), key=lambda f: f.index)

    def readout(self):
        infos = self.faces()
        if not infos:
            return "Faces found: 0"
        return f"Faces found: {len(infos)} ({sum(1 for f in infos if f.enabled)} masked)"

    # ----- internals
    def _crop(self, index):
        return self.store.load_face_crop(self.frame_dir, index)

    def _others_max(self, infos, index, window, shape):
        x0, y0, x1, y1 = (int(v) for v in window)
        out = np.zeros(shape, np.float32)
        for o in infos:
            if o.index == index or not o.enabled or not o.parsed:
                continue
            c = self._crop(o.index)
            if c is None:
                continue
            ox0, oy0, ox1, oy1 = (int(v) for v in o.window)
            ix0, iy0, ix1, iy1 = max(x0, ox0), max(y0, oy0), min(x1, ox1), min(y1, oy1)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sub = np.asarray(c, np.float32)[iy0 - oy0:iy1 - oy0, ix0 - ox0:ix1 - ox0]
            region = out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
            np.maximum(region, sub, out=region)
        return out

    def _commit(self, patch, old_infos, new_infos):
        """Apply patch through the engine, push to history, save faces + auto mask, persist. Returns True if applied.
        A face flag change with no pixel change still becomes one undo step (zero-size patch), so Undo flips it back."""
        if patch is None and old_infos is not None and new_infos is not None and old_infos != new_infos:
            patch = _empty_patch()
        if patch is None and new_infos is None:
            return False
        if patch is None:
            self._rewrite(new_infos); self.store.save_faces(self.frame_dir, new_infos); return True
        if patch is not None:
            self.s.mask.apply_patch(patch, "redo")
            self.s.history.push(patch)
            self._records.append((patch, old_infos, new_infos))
            self._persist()
        if new_infos is not None:
            self._rewrite(new_infos)  # W45: mask first, so a failed mask write leaves faces.json unchanged
            self.store.save_faces(self.frame_dir, new_infos)
        return True

    # ----- actions
    def toggle(self, index, on):
        """Checkbox: on = max(mask, face); off = mask - face * (1 - other enabled faces). One undoable step."""
        infos = self.faces()
        face = next(f for f in infos if f.index == index)
        if face.enabled == bool(on):
            return False
        new = [replace(f, enabled=bool(on)) if f.index == index else f for f in infos]
        if not face.parsed or self._crop(index) is None:
            return self._commit(None, infos, new)  # no mask pixels to change: flag only (still one undo step)
        x0, y0, x1, y1 = (int(v) for v in face.window)
        cur = self.s.mask.mask
        others = self._others_max(infos, index, face.window, (y1 - y0, x1 - x0))
        after = FC.toggle_patch_values(cur[y0:y1, x0:x1], self._crop(index), bool(on), others)
        patch = patch_for_region(cur, _window_rect(face.window), after)
        return self._commit(patch, infos, new)

    def adopt_added(self, index):
        """After the worker's add_face job: the new face is already in faces.json; apply its patch (max) as one undoable step."""
        infos = self.faces()
        face = next(f for f in infos if f.index == index)
        old = [f for f in infos if f.index != index]
        if not face.parsed or self._crop(index) is None:
            self._rewrite(infos)
            return False
        cur = self.s.mask.mask
        rect = _window_rect(face.window)
        region = np.asarray(cur[rect.y:rect.y + rect.h, rect.x:rect.x + rect.w], np.float32)
        after = np.maximum(region, np.asarray(self._crop(index), np.float32))
        patch = patch_for_region(cur, rect, after)
        return self._commit(patch, old, infos)

    def adopt_detect(self, old_infos, replace_mask, shape, new_union=None):
        """After the worker's detect job. Keep (replace_mask False): mask = max(current, union of NEW enabled faces),
        existing mask untouched elsewhere. Replace: mask = new_union (whole-frame, one undo restores the old mask).
        old_infos: faces.json before the job; the new list is read back from the store."""
        new_infos = self.faces()
        cur = self.s.mask.mask
        if replace_mask:
            if new_union is None:
                raise ValueError("replace needs the new union mask")
            patch = patch_for_region(cur, Rect(0, 0, shape[1], shape[0]), new_union)
            # mask-only step: the old crops were removed by the job, so faces.json is not restored on undo
            return self._commit(patch, None, new_infos)
        old_idx = {f.index for f in old_infos}
        added = [f for f in new_infos if f.index not in old_idx and f.enabled and f.parsed]
        if not added:
            return self._commit(None, old_infos, new_infos)
        items = [(_window_tuple(f.window), self._crop(f.index)) for f in added]
        union = FC.union_max(shape, [(w, c) for w, c in items if c is not None])
        after = np.maximum(np.asarray(cur, np.float32), union)
        patch = patch_for_region(cur, Rect(0, 0, shape[1], shape[0]), after)
        return self._commit(patch, old_infos, new_infos)

    # ----- undo / redo hook
    def on_history(self, patch, direction):
        """Call after services.history.undo()/redo() returned `patch` (direction 'undo' or 'redo').
        Returns True if the patch was a face step (faces.json and auto_mask updated)."""
        for p, old, new in self._records:
            if p is patch:
                infos = old if direction == "undo" else new
                if infos is not None:
                    self.store.save_faces(self.frame_dir, infos)
                    self._rewrite(infos)
                return True
        return False


def _window_tuple(window):
    return tuple(int(v) for v in window)


# ----------------------------------------------------------------- Qt panel (W34, S4/S5)
from PySide6.QtCore import Qt, Signal  # noqa: E402
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget  # noqa: E402

from app.wp_ui import messages as _M  # noqa: E402
from app.wp_ui.controls import DoubleClickReset, install_click_jump  # noqa: E402
from app.wp_ui.tooltips import FACE_TIPS  # noqa: E402

FACE_DEFAULTS = FaceDetectParams()  # min_score 0.30, min_rel_size 0.10, max_faces 8 (S4/S5)


class FacesPanel(QWidget):
    """Mask section block: readout, one checkbox per face, Add face / Detect faces / Reset face detection, 3 sliders.
    Sliders do not run anything; they are the settings of the next Detect faces (signal settings_changed)."""
    toggled = Signal(int, bool)     # (face index, on)
    add_requested = Signal()
    detect_requested = Signal()
    reset_requested = Signal()
    settings_changed = Signal(object)  # FaceDetectParams

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(4)
        self.readout = QLabel(); self.readout.setProperty("role", "muted"); self.readout.setToolTip(FACE_TIPS["readout"])
        lay.addWidget(self.readout)
        self._rows_box = QWidget(); self._rows_lay = QVBoxLayout(self._rows_box); self._rows_lay.setContentsMargins(0, 0, 0, 0)
        self._rows_lay.setSpacing(2)
        lay.addWidget(self._rows_box)
        self.rows = {}
        bar = QHBoxLayout(); bar.setContentsMargins(0, 0, 0, 0); bar.setSpacing(6)
        self.add_btn = QPushButton("Add face"); self.add_btn.setToolTip(FACE_TIPS["add"])
        self.detect_btn = QPushButton("Detect faces"); self.detect_btn.setToolTip(FACE_TIPS["detect"])
        self.reset_btn = QPushButton("Reset face detection"); self.reset_btn.setToolTip(FACE_TIPS["reset"])
        for b in (self.add_btn, self.detect_btn, self.reset_btn):
            bar.addWidget(b)
        lay.addLayout(bar)
        self.score = self._slider("Min score", 10, 90, round(FACE_DEFAULTS.min_score * 100), FACE_TIPS["min_score"],
                                  lambda v: f"{v / 100:.2f}", lay)
        self.size = self._slider("Min face size", 0, 50, round(FACE_DEFAULTS.min_rel_size * 100), FACE_TIPS["min_size"],
                                 lambda v: f"{v} %", lay)
        self.maxf = self._slider("Max faces", 1, 8, FACE_DEFAULTS.max_faces, FACE_TIPS["max_faces"],
                                 lambda v: f"{v}", lay)
        self._busy = False; self._detect_ok = True
        self.add_btn.clicked.connect(self.add_requested)
        self.detect_btn.clicked.connect(self.detect_requested)
        self.reset_btn.clicked.connect(self._reset_clicked)
        for s in (self.score, self.size, self.maxf):
            s.valueChanged.connect(self._settings_moved)
        self.setToolTip("")

    def _slider(self, label, lo, hi, value, tip, fmt, parent_lay):
        row = QWidget(); l = QHBoxLayout(row); l.setContentsMargins(0, 0, 0, 0); l.setSpacing(8)
        name = QLabel(label); name.setProperty("role", "muted"); name.setFixedWidth(100)
        s = QSlider(Qt.Orientation.Horizontal); s.setRange(lo, hi); s.setValue(value); s.setToolTip(tip)
        val = QLabel(fmt(value)); val.setProperty("role", "value"); val.setFixedWidth(44)
        val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        s.valueChanged.connect(lambda v, lab=val, f=fmt: lab.setText(f(v)))
        install_click_jump(s); DoubleClickReset(s, s, value); DoubleClickReset(name, s, value)
        l.addWidget(name); l.addWidget(s, 1); l.addWidget(val)
        parent_lay.addWidget(row)
        s.default_value = value
        return s

    # ----- settings
    def settings(self):
        return FaceDetectParams(min_score=self.score.value() / 100.0, min_rel_size=self.size.value() / 100.0,
                                max_faces=int(self.maxf.value()))

    def set_settings(self, p):
        for s, v in ((self.score, round(p.min_score * 100)), (self.size, round(p.min_rel_size * 100)),
                     (self.maxf, int(p.max_faces))):
            s.blockSignals(True); s.setValue(int(v)); s.blockSignals(False)

    def _settings_moved(self, _v):
        self.settings_changed.emit(self.settings())

    def _reset_clicked(self):
        self.set_settings(FACE_DEFAULTS)
        self.settings_changed.emit(self.settings())
        self.reset_requested.emit()

    # ----- rows and status
    def set_readout(self, text):
        self.readout.setText(text)

    def set_faces(self, infos):
        for cb in list(self.rows.values()):
            self._rows_lay.removeWidget(cb); cb.deleteLater()
        self.rows = {}
        for f in sorted(infos, key=lambda x: x.index):
            text = f"Face {f.index + 1}   score {f.score:.2f}" + ("" if f.parsed else "   (no skin found)")
            cb = QCheckBox(text)
            small = f.rel_size < FACE_DEFAULTS.min_rel_size
            cb.setToolTip(FACE_TIPS["row_small" if small else "row"].format(n=f.index + 1, score=f.score))
            cb.setChecked(bool(f.enabled))
            cb.toggled.connect(lambda on, i=f.index: self.toggled.emit(i, bool(on)))
            self._rows_lay.addWidget(cb); self.rows[f.index] = cb

    def set_busy(self, busy):
        self._busy = bool(busy)
        for b in (self.add_btn, self.reset_btn):
            b.setEnabled(not busy)
        self.detect_btn.setEnabled(not busy and self._detect_ok)
        for cb in self.rows.values():
            cb.setEnabled(not busy)

    def set_detect_available(self, ok):
        self._detect_ok = bool(ok)
        self.detect_btn.setEnabled(not self._busy and self._detect_ok)
        self.detect_btn.setToolTip(FACE_TIPS["detect"] if ok else FACE_TIPS["detect_disabled"])
