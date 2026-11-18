"""V0101B-W34 Qt tests: Faces panel widget, canvas face boxes and add-face click mode. Offscreen, no models."""
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from app.contracts.datatypes import FaceInfo
from app.contracts.params import FaceDetectParams
from app.wp_ui import canvas as C
from app.wp_ui.faces_panel import FACE_DEFAULTS, FacesPanel


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _info(index, enabled=True, rel=1.0, parsed=True, score=0.9):
    return FaceInfo(index=index, box=(10.0, 10.0, 30.0, 30.0), score=score, rel_size=rel, enabled=enabled,
                    source="auto", window=(0, 0, 40, 40), parsed=parsed)


def _mouse(kind, x, y):
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), Qt.MouseButton.LeftButton,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)


def test_defaults_match_spec(qapp):
    assert FACE_DEFAULTS == FaceDetectParams(min_score=0.30, min_rel_size=0.10, max_faces=8)
    p = FacesPanel()
    assert p.score.value() == 30 and p.size.value() == 10 and p.maxf.value() == 8
    assert p.settings() == FACE_DEFAULTS


def test_rows_show_faces_and_toggle_emits(qapp):
    p = FacesPanel()
    seen = []
    p.toggled.connect(lambda i, on: seen.append((i, on)))
    p.set_faces([_info(0), _info(1, enabled=False, rel=0.05, parsed=False)])
    p.set_readout("Faces found: 2 (1 masked)")
    assert p.readout.text() == "Faces found: 2 (1 masked)"
    assert sorted(p.rows) == [0, 1]
    assert p.rows[0].isChecked() and not p.rows[1].isChecked()
    p.rows[1].setChecked(True)
    assert seen == [(1, True)]
    assert "no skin found" in p.rows[1].text()


def test_add_and_detect_emit_requests(qapp):
    p = FacesPanel()
    hits = []
    p.add_requested.connect(lambda: hits.append("add"))
    p.detect_requested.connect(lambda: hits.append("detect"))
    p.add_btn.click()
    p.detect_btn.click()
    assert hits == ["add", "detect"]


def test_detect_disabled_without_cache(qapp):
    p = FacesPanel()
    p.set_detect_available(False)
    assert not p.detect_btn.isEnabled()
    p.set_detect_available(True)
    assert p.detect_btn.isEnabled()


def test_busy_disables_buttons_and_rows(qapp):
    p = FacesPanel()
    p.set_faces([_info(0)])
    p.set_busy(True)
    assert not p.add_btn.isEnabled() and not p.detect_btn.isEnabled() and not p.rows[0].isEnabled()
    p.set_busy(False)
    assert p.add_btn.isEnabled() and p.rows[0].isEnabled()


def test_reset_button_restores_sliders_and_emits(qapp):
    p = FacesPanel()
    got = []
    p.settings_changed.connect(got.append)
    resets = []
    p.reset_requested.connect(lambda: resets.append(1))
    p.score.setValue(80)
    p.size.setValue(40)
    p.maxf.setValue(2)
    got.clear()
    p.reset_btn.click()
    assert p.settings() == FACE_DEFAULTS
    assert got and got[-1] == FACE_DEFAULTS
    assert resets == [1]


def test_double_click_resets_one_slider(qapp):
    p = FacesPanel()
    p.score.setValue(75)
    QApplication.sendEvent(p.score, _mouse(QEvent.Type.MouseButtonDblClick, 2, 2))
    assert p.score.value() == 30


def test_set_settings_is_silent(qapp):
    p = FacesPanel()
    got = []
    p.settings_changed.connect(got.append)
    p.set_settings(FaceDetectParams(min_score=0.5, min_rel_size=0.2, max_faces=3))
    assert got == []
    assert p.settings() == FaceDetectParams(min_score=0.5, min_rel_size=0.2, max_faces=3)


def _canvas(zoom_pct=None, origin=(0, 0), center=(100.0, 50.0)):
    c = C.ImageCanvas()
    c.resize(400, 300)
    c.set_images(np.zeros((100, 200, 3), np.float32), origin=origin)
    c.set_center(center)
    if zoom_pct is not None:
        c.set_scale_percent(zoom_pct)
    return c


@pytest.mark.parametrize("zoom_pct", [None, 250])
def test_image_to_view_inverts_image_point(qapp, zoom_pct):
    c = _canvas(zoom_pct, origin=(0, 0))
    for x, y in [(10.0, 20.0), (150.0, 80.0), (100.0, 50.0)]:
        vx, vy = c.image_to_view(x, y)
        ix, iy = c._image_point(QPointF(vx, vy))
        assert ix == pytest.approx(x, abs=1e-6) and iy == pytest.approx(y, abs=1e-6)


def test_face_box_maps_at_two_zooms(qapp):
    box = (20.0, 30.0, 60.0, 90.0)
    for zoom in (None, 300):
        c = _canvas(zoom)
        r = C.face_view_rect(c, box)
        assert r is not None
        w_expected = (box[2] - box[0]) * (c.scale_percent() / 100.0)
        assert r.width() == pytest.approx(w_expected, rel=1e-6)


def test_add_mode_click_reports_image_point(qapp):
    c = _canvas(None, origin=(0, 0), center=(100.0, 50.0))
    got = []
    c.face_clicked.connect(lambda x, y: got.append((x, y)))
    c.set_add_mode(True)
    vx, vy = c.image_to_view(42.0, 17.0)
    c.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, vx, vy))
    assert len(got) == 1
    assert got[0][0] == pytest.approx(42.0, abs=1e-6) and got[0][1] == pytest.approx(17.0, abs=1e-6)
    c.set_add_mode(False)
    c.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, vx, vy))
    assert len(got) == 1  # add mode off: a press is not a face click


def test_canvas_paints_face_boxes(qapp):
    c = _canvas(None)
    c.set_face_boxes([((10, 10, 40, 40), True), ((50, 50, 60, 60), False)])
    assert c.grab().width() == 400
    assert c.face_boxes[0][4] is True and c.face_boxes[1][4] is False
