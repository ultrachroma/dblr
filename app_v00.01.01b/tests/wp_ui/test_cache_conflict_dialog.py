"""V0101B-W20 acceptance: note-36 cache-conflict dialog. Offered actions: "Open that folder" and "Cancel" only,
because the store refuses to clear a folder it does not own. Real store guard is tested too (nothing deleted)."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

import app.wp_ui.window as window_module
from app.contracts.errors import FrameFolderError
from app.contracts.frames import FrameProbe, FrameStatus
from app.tests.wp_ui.fakes import FakeFrames, services
from app.wp_ui.window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


class ForeignFrames(FakeFrames):
    def __init__(self):
        super().__init__()
        self.cleared = []

    def probe(self, raw_path):
        return FrameProbe(FrameStatus.UNWRITABLE, raw_path, r'C:\cache\x_deblur',
                          details=['Frame folder belongs to other.RW2'])

    def clear_model_outputs(self, frame_dir):
        self.cleared.append(frame_dir)
        return 0


def foreign_window(app):
    w = MainWindow(services())
    w.resize(1100, 760)
    w.show()
    w.services.frames = ForeignFrames()
    app.processEvents()
    return w


def test_dialog_offers_open_and_cancel_only(app, monkeypatch):
    seen = {}

    def fake_exec(self):
        seen['text'] = self.text()
        seen['buttons'] = [b.text() for b in self.buttons()]
        return 0

    monkeypatch.setattr(QMessageBox, 'exec', fake_exec)
    assert window_module.ask_cache_conflict(None, 'T') == 'cancel'
    assert 'Open that folder' in seen['buttons'] and 'Cancel' in seen['buttons']
    assert not any('Clear' in b for b in seen['buttons'])


def test_note36_text_names_other_file_and_folder(app):
    text = window_module.user_message(FrameFolderError('Frame folder belongs to other.RW2', r'C:\cache\x_deblur'))
    assert text.startswith('A different file with the same name (other.RW2, in cache)')  # folder shown as basename (_plain policy)


def test_cancel_leaves_no_frame_open_and_cache_untouched(app, monkeypatch):
    w = foreign_window(app)
    monkeypatch.setattr(window_module, 'ask_cache_conflict', lambda parent, text: 'cancel')
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: ('x.rw2', ''))
    try:
        w.open_raw()
        assert w.raw_path is None
        assert w.services.worker.handle is None and not w._busy
        assert w.services.frames.cleared == []
    finally:
        w.close()


def test_open_that_folder_opens_cache_parent_and_leaves_no_frame(app, monkeypatch):
    w = foreign_window(app)
    opened = []
    monkeypatch.setattr(window_module, 'ask_cache_conflict', lambda parent, text: 'open')
    monkeypatch.setattr(os, 'startfile', lambda p: opened.append(p))
    monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a, **k: ('x.rw2', ''))
    try:
        w.open_raw()
        assert opened == [str(Path(r'C:\cache\x_deblur').parent)]
        assert w.raw_path is None
    finally:
        w.close()


def test_store_refuses_clearing_foreign_folder_and_deletes_nothing(tmp_path, monkeypatch):
    """Real FileFrameStore: a folder owned by x.RW2 is not cleared when x.NEF is the RAW in use."""
    from app.contracts import conventions
    from app.wp_frames.store import FileFrameStore

    root = tmp_path / 'frames'
    raw_dir = tmp_path / 'raw'
    root.mkdir()
    raw_dir.mkdir()
    rw2 = raw_dir / 'x.RW2'
    nef = raw_dir / 'x.NEF'
    rw2.write_bytes(b'r')
    nef.write_bytes(b'n')
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(root))
    frame_dir = root / ('x' + conventions.FRAME_DIR_SUFFIX)
    frame_dir.mkdir()
    (frame_dir / 'frame_manifest.json').write_text('{"raw_path": "%s"}' % str(rw2).replace('\\', '\\\\'), encoding='utf-8')
    protected = {'view.npy': b'v', 'mlwnet.npy': b'm', 'misc.npy': b'x', 'keep.npy': b'k',
                 'mask.npy': b'mask', 'settings.json': b'{}', 'scene.dng': b'dng'}
    for name, data in protected.items():
        (frame_dir / name).write_bytes(data)
    store = FileFrameStore()
    probe = store.probe(str(nef))
    assert probe.status == FrameStatus.UNWRITABLE
    with pytest.raises(FrameFolderError):
        store.clear_model_outputs(str(frame_dir))
    assert {p.name: p.read_bytes() for p in frame_dir.iterdir() if p.is_file() and p.name != 'frame_manifest.json'} == protected
