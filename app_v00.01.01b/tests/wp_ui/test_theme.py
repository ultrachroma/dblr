"""DESIGN-11 theme invariants: strictly neutral chrome tokens, readable contrast."""
from __future__ import annotations

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication

from app.wp_ui.theme import TOKENS, apply_theme, contrast, qss

SEMANTIC = {'warn', 'danger'}


def test_chrome_tokens_are_strictly_neutral():
    for key, value in TOKENS.items():
        if key in SEMANTIC: continue
        r, g, b = value[1:3], value[3:5], value[5:7]
        assert r == g == b, f'{key} {value} has a tint'


def test_body_text_contrast_at_least_4_5():
    for fg, bg in [('text', 'panel'), ('text_secondary', 'panel'), ('text', 'control'), ('text', 'frame'), ('text_secondary', 'frame'), ('text_secondary', 'panel_header'), ('on_accent', 'accent'), ('warn', 'panel')]:
        assert contrast(TOKENS[fg], TOKENS[bg]) >= 4.5, (fg, bg)


def test_qss_uses_only_token_colours_and_apply_is_idempotent():
    import re
    allowed = {v.lower() for v in TOKENS.values()}
    used = {m.lower() for m in re.findall(r'#[0-9a-fA-F]{6}', qss('x'))}
    assert used <= allowed, used - allowed
    app = QApplication.instance() or QApplication([])
    apply_theme(app); apply_theme(app)
    base=app.style(); base=base.baseStyle() if hasattr(base,'baseStyle') else base
    assert base.objectName().lower() == 'fusion' or app.styleSheet()


def test_tick_glyph_lives_outside_shared_temp_root():
    import tempfile
    from app.wp_ui.theme import _tick_path
    app = QApplication.instance() or QApplication([])
    path = os.path.normcase(os.path.abspath(_tick_path().replace('/', os.sep)))
    shared = os.path.normcase(os.path.abspath(tempfile.gettempdir()))
    assert not path.startswith(shared + os.sep), path
    assert os.path.isfile(path)
    # regenerated, never trusted: overwriting with junk is replaced on next call
    with open(path, 'wb') as fh: fh.write(b'junk')
    _tick_path()
    with open(path, 'rb') as fh: assert fh.read(8) == b'\x89PNG\r\n\x1a\n'


def test_qss_tick_url_is_quoted():
    from app.wp_ui.theme import qss
    sheet = qss('C:/Users/Some User/AppData/Roaming/deblur/ui/tick.png')
    assert 'image: url("C:/Users/Some User/AppData/Roaming/deblur/ui/tick.png");' in sheet
    escaped = qss('C:/a"b/tick.png')
    assert 'url("C:/a\\"b/tick.png")' in escaped


def test_section_header_contrast_at_least_4_5_all_states():
    pairs = [('section_open_text', 'section_open'), ('section_open_text', 'section_open_hover'),
             ('section_closed_text', 'section_closed'), ('section_closed_text', 'section_closed_hover')]
    for fg, bg in pairs:
        assert contrast(TOKENS[fg], TOKENS[bg]) >= 4.5, (fg, bg)


def test_section_header_open_darker_than_closed_and_no_pure_white():
    assert contrast(TOKENS['section_open'], TOKENS['section_closed']) > 4.5
    assert _lum(TOKENS['section_open']) < _lum(TOKENS['section_closed'])
    for value in TOKENS.values():
        assert value.lower() != '#ffffff'


def _lum(hex_colour):
    from app.wp_ui.theme import _luminance
    return _luminance(hex_colour)


def test_section_header_has_no_arrow_and_accessible_state_flips():
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel
    from app.wp_ui.widgets import Section
    QApplication.instance() or QApplication([])
    s = Section('Amount', QLabel('x'), expanded=True)
    assert s.head.arrowType() == Qt.ArrowType.NoArrow
    assert s.head.accessibleName() == 'Amount, expanded'
    assert s.head.property('open') == 'true'
    s.head.setChecked(False)
    assert s.head.arrowType() == Qt.ArrowType.NoArrow
    assert s.head.accessibleName() == 'Amount, collapsed'
    assert s.head.property('open') == 'false'
    assert s.body.isHidden()
