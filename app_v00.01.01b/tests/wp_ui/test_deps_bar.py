"""V0101B-W12 dependencies chip, banner and check-for-updates (notes 22, 7). Offscreen, fake services only, no network."""
from __future__ import annotations

import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.contracts.deps import BadgeState, DepState, DepStatus, DependencyItem, Feature
from app.contracts.services import AppServices
from app.tests.wp_ui.fakes import FakeAppFiles, FakeDeps, FakeExporter, FakeFrames, FakeGain, FakeHistory, FakeMask, FakeRaw, FakeRegion, FakeWorker
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def _item(key, nbytes=10):
    return DependencyItem(key, key.upper(), 'x', nbytes, None, frozenset({Feature.PROCESS}), {'kind': 'gdrive_file'})


class TwoMissingDeps(FakeDeps):
    def __init__(self):
        super().__init__()
        self.full_hash_calls = []
    def check(self, full_hash=False):
        self.full_hash_calls.append(full_hash)
        return []
    def badge(self, statuses):
        problems = [DepStatus(_item('mlwnet'), DepState.MISSING, None, 'missing'), DepStatus(_item('misc'), DepState.SIZE_MISMATCH, 5, 'size')]
        return BadgeState(True, problems, frozenset({Feature.PROCESS}), 20)


def _services(deps):
    return AppServices(FakeGain(), FakeRegion(), FakeMask(), FakeHistory(), FakeFrames(), FakeAppFiles(), FakeWorker(None), deps, FakeRaw(), FakeExporter())


def _window(app, deps):
    w = MainWindow(_services(deps)); w.resize(1100, 760); w.show(); app.processEvents(); return w


def test_all_present_shows_quiet_ok_no_banner_no_redownload_text(app):
    w = _window(app, FakeDeps())
    try:
        assert w.warning_badge.text() == 'Dependencies OK' and not w.warning_badge.isHidden()
        assert w.warning_badge.property('badge') is False
        assert w.deps_banner.isHidden()
        assert not any('redownload' in t.lower() for t in w.all_widget_texts())
        assert w.check_updates_button.text() == 'Check for updates'
    finally:
        w.close()


def test_two_missing_shows_chip_count_banner_and_items(app):
    w = _window(app, TwoMissingDeps())
    try:
        assert w.warning_badge.text() == 'Dependencies missing (2)' and not w.warning_badge.isHidden()
        assert w.warning_badge.property('badge') is True
        assert not w.deps_banner.isHidden()
        assert w.dependency_list.count() == 2
        assert w.process_button.toolTip() != ''
        assert w.process_button.isEnabled() is True  # fallback 'Redownload dependencies' button stays enabled
    finally:
        w.close()


def test_chip_click_toggles_details_list(app):
    w = _window(app, TwoMissingDeps())
    try:
        assert w.dependency_list.isHidden()
        w.warning_badge.click(); app.processEvents()
        assert not w.dependency_list.isHidden()
    finally:
        w.close()


def test_download_all_needs_confirmation_and_retry_label(app, monkeypatch):
    deps = TwoMissingDeps()
    w = _window(app, deps)
    answers = []
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: (answers.append(a[2]) or QMessageBox.StandardButton.No))
    try:
        w.deps_banner.download_all.click(); app.processEvents()
        assert len(answers) == 1 and 'MLWNET' in answers[0]
        assert deps.redownload_calls == []  # declined: nothing downloaded
        assert w.deps_banner.download_all.text() == 'Download all'
        monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: QMessageBox.StandardButton.Yes)
        w.deps_banner.download_all.click(); app.processEvents()
        assert deps.redownload_calls == [['mlwnet', 'misc']]
        assert w.deps_banner.download_all.text() == 'Retry'
    finally:
        w.close()


def test_check_for_updates_verifies_hash_and_never_downloads(app, monkeypatch):
    deps = TwoMissingDeps()
    w = _window(app, deps)
    monkeypatch.setattr(QMessageBox, 'question', lambda *a, **k: (_ for _ in ()).throw(AssertionError('no dialog expected')))
    try:
        w.check_updates_button.click()
        for _ in range(200):
            app.processEvents()
            if deps.full_hash_calls: break
        assert True in deps.full_hash_calls  # the click requested a full SHA-256 check
        assert deps.redownload_calls == []
    finally:
        w.close()


def test_left_column_has_no_dependencies_section(app):
    w = _window(app, FakeDeps())
    try:
        assert not hasattr(w, 'dependencies_section')
        assert 'DEPENDENCIES' not in [t.upper() for t in w.all_widget_texts()]
        assert w.frame_section is not None
    finally:
        w.close()
