"""V0101B-W14 acceptance: state-aware pane placeholder text and opening/ETA message (notes 1, 26)."""
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.frames import FrameStatus
from app.contracts.worker import Stage, WorkerEvent
from app.tests.wp_ui.fakes import FakeArrays, services
from app.wp_ui import messages as M
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def window(app, **kwargs):
    w = MainWindow(services(**kwargs)); w.resize(1100, 760); w.show(); app.processEvents(); return w


def ev(stage, fraction, elapsed):
    return WorkerEvent('progress', stage, fraction, elapsed, stage.value, {})


def secs(text):
    """Seconds shown in 'about mm:ss left' or 'about N min left'."""
    tail = text.split('about ')[1]
    if ' min ' in tail: return int(tail.split(' ')[0]) * 60
    return int(tail[:2]) * 60 + int(tail[3:5])


def test_message_helpers():
    assert M.NO_FRAME_TEXT == 'Open a RAW frame'
    assert M.opening_text('a.rw2') == 'Opening a.rw2 - estimating...'
    assert M.opening_text('a.rw2', 75.9) == 'Opening a.rw2 - about 01:20 left'
    assert M.opening_text('a.rw2', 0.2) == 'Opening a.rw2 - about 00:10 left'      # never 00:00
    assert M.opening_text('a.rw2', 100) == 'Opening a.rw2 - about 2 min left'      # above 90 s: minutes
    assert M.opening_text('a.rw2', 91) == 'Opening a.rw2 - about 2 min left'
    assert M.opening_text('a.rw2', 90) == 'Opening a.rw2 - about 01:30 left'
    assert M.cache_cleared_text('a.rw2') == 'Cache cleared for a.rw2. Process the frame to generate previews.'


def test_nothing_open_both_panes_show_open_text(app):
    w = window(app)
    try:
        assert w.inset_view.empty_text == M.NO_FRAME_TEXT
        assert w.full_view.empty_text == M.NO_FRAME_TEXT
    finally: w.close()


def run_job(w, raw, gen, durations, step=2.0):
    """Feed realistic worker events (per-stage fractions, 'Starting'/'Finished' at 0/1) through worker_event.
    Returns [(t, stage_index, displayed_text, true_remaining)]."""
    w.raw_path = raw; w._job_generation = gen; w._set_busy(True, ('job', gen)); w._refresh_pane_text()
    stages = [Stage.DECODE, Stage.MLWNET, Stage.MISC, Stage.FACE_MASK]
    total = sum(durations); rows = []; start = 0.0
    for i, (stage, dur) in enumerate(zip(stages, durations)):
        points = [start] + [start + n * step for n in range(1, int(dur // step) + 1) if start + n * step < start + dur] + [start + dur]
        for t in points:
            if i == len(stages) - 1 and t == start + dur: break      # the done event is not a progress event
            f = 1.0 if t == points[-1] else min(0.999, (t - start) / dur)
            w.worker_event((gen, raw, 'fd', ev(stage, f, t)))
            rows.append((t, i, w.inset_view.empty_text, total - t))
            assert w.full_view.empty_text == w.inset_view.empty_text
        start += dur
    return rows


def check_job(rows, tolerance):
    assert rows[0][2].endswith('estimating...')
    assert all('00:00' not in r[2] and 'about 0 min' not in r[2] for r in rows)
    after = [r for r in rows if r[1] >= 1 and 'about' in r[2]]
    assert after
    for t, i, text, true in after:
        shown = secs(text)
        assert true * (1 - tolerance) - 10 <= shown <= true * (1 + tolerance) + 10, (t, text, true)
    assert len({r[2] for r in rows}) > 5            # the number moves; it is not frozen
    return after


def test_eta_no_number_from_decode_alone_even_when_decode_is_slow(app):
    """V0101B-W14-V round 3: a slow DECODE (e.g. RAW on a NAS) must not produce a whole-job number (was ~14x too high)."""
    w = window(app)
    try:
        w.raw_path = 'new.rw2'; w._job_generation = 7; w._set_busy(True, ('job', 7)); w._refresh_pane_text()
        for f, t in ((0.0, 0.5), (0.25, 5), (0.5, 12), (0.9, 18), (1.0, 20)):
            w.worker_event((7, 'new.rw2', 'fd', ev(Stage.DECODE, f, t)))
            assert w.inset_view.empty_text == 'Opening new.rw2 - estimating...', (f, t)
        w.worker_event((7, 'new.rw2', 'fd', ev(Stage.MLWNET, 0.05, 21)))
        assert w.inset_view.empty_text == 'Opening new.rw2 - estimating...'
        w.worker_event((7, 'new.rw2', 'fd', ev(Stage.MLWNET, 0.2, 25)))       # first model stage past 10%: stage rate
        assert 'about' in w.inset_view.empty_text
        assert secs(w.inset_view.empty_text) <= 3 * (25.7 + 22.9 * 0.8 + 7.5) * (25 - 20) / (22.9 * 0.2) + 10
    finally: w.close()


def test_eta_realistic_job_measured_ratios_within_50_percent(app):
    """Stage durations in the measured ratio 1.4:22.9:25.7:7.5 (VH-INT-A), scaled to a 196 s job."""
    w = window(app)
    try:
        scale = 196 / 57.5
        rows = run_job(w, 'm.rw2', 4, [1.4 * scale, 22.9 * scale, 25.7 * scale, 7.5 * scale])
        check_job(rows, 0.5)
    finally: w.close()


def test_eta_validator_sequence_not_frozen_and_never_zero(app):
    """Validator sequence (V0101B-W14-V round 2): decode 6, mlwnet 120, misc 60, face 10 s. The old min-latch
    showed 00:18 for ~3 min. Its mlwnet:misc ratio (2:1) differs from the measured 22.9:25.7, so the weights
    over-estimate while misc runs; the bound here is 3x (not 50%) and the estimate must fall to 00:10 at the end."""
    w = window(app)
    try:
        rows = run_job(w, 'v.rw2', 5, [6, 120, 60, 10])
        after = check_job(rows, 2.0)
        assert secs(rows[-1][2]) <= 20 and rows[-1][3] <= 12
    finally: w.close()


def test_eta_can_rise_and_updates_at_most_once_per_second(app):
    w = window(app)
    try:
        w.raw_path = 'r.rw2'; w._job_generation = 6; w._set_busy(True, ('job', 6)); w._refresh_pane_text()
        w.worker_event((6, 'r.rw2', 'fd', ev(Stage.DECODE, 1.0, 2)))
        w.worker_event((6, 'r.rw2', 'fd', ev(Stage.MLWNET, 0.2, 6)))         # first number (model stage past 10%)
        first = w.inset_view.empty_text; assert 'about' in first
        w.worker_event((6, 'r.rw2', 'fd', ev(Stage.MLWNET, 0.5, 6.4)))       # within 1 s: display unchanged
        assert w.inset_view.empty_text == first
        w.worker_event((6, 'r.rw2', 'fd', ev(Stage.MLWNET, 0.5, 120)))       # much slower than first guess: rises
        assert secs(w.inset_view.empty_text) > secs(first)
    finally: w.close()


def test_cache_cleared_text_after_clear_cache(app, monkeypatch):
    w = window(app); w.raw_path = 'frame.rw2'; w.set_frame(FakeArrays(), 'frame.rw2', 'frame_data')
    w.services.frames.frame_dirs['frame.rw2'] = 'frame_data'; w.services.frames.status = FrameStatus.COMPLETE
    def clear(frame_dir):
        w.services.frames.cleared_dirs.append(frame_dir); w.services.frames.status = FrameStatus.CACHE_CLEARED; return 123
    monkeypatch.setattr(w.services.frames, 'clear_model_outputs', clear)
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.StandardButton.Yes)
    try:
        w.clear_cache()
        expected = M.cache_cleared_text('frame.rw2')
        assert w.inset_view.empty_text == expected
        assert w.full_view.empty_text == expected
        assert w.process_button.isEnabled()
    finally: w.close()
