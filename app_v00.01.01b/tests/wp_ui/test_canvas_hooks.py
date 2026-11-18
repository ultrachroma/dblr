"""V0101B-W03 acceptance: widget split keeps imports; ImageCanvas empty_text and set_badge hooks."""
import pytest
from PySide6.QtWidgets import QApplication

from app.wp_ui.canvas import ImageCanvas
from app.wp_ui.navigator import NavigatorWidget
from app.wp_ui.widgets import Pane, ResetOnDoubleClick, Section, _footer, _plain
from app.wp_ui import window as window_module


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def test_window_module_reexports_moved_names():
    assert window_module.ImageCanvas is ImageCanvas
    assert window_module.NavigatorWidget is NavigatorWidget
    assert window_module.Section is Section
    assert window_module.Pane is Pane
    assert window_module.ResetOnDoubleClick is ResetOnDoubleClick
    assert window_module._footer is _footer
    assert window_module._plain is _plain


def test_empty_text_change_repaints(qapp):
    c = ImageCanvas()
    c.resize(320, 200)
    before = c.grab().toImage()
    c.empty_text = 'A different placeholder text'
    after = c.grab().toImage()
    assert before != after


def test_set_badge_add_and_remove(qapp):
    c = ImageCanvas()
    c.resize(320, 200)
    base = c.grab().toImage()
    c.set_badge('k', 'ABC')
    assert c.badges == {'k': 'ABC'}
    with_badge = c.grab().toImage()
    assert with_badge != base
    c.set_badge('k', None)
    assert c.badges == {}
    assert c.grab().toImage() == base


def test_set_badge_remove_unknown_key_is_noop(qapp):
    c = ImageCanvas()
    c.set_badge('missing', None)
    assert c.badges == {}
