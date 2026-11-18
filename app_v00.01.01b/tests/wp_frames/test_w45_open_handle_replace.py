"""V0101B-W45: the viewer holds auto_mask.npy open through a memory map; a face job or a mask
rewrite then replaces that file. On Windows os.replace onto a mapped file fails (WinError 5),
which the UI showed as "Access to auto_mask.npy.part was denied" (W41 D2)."""
from pathlib import Path

import numpy as np

from app.contracts.frames import FrameStatus

from app.fixtures import synthetic as S
from app.wp_frames.store import FileFrameStore
from app.wp_worker import facejobs


def test_viewer_frame_does_not_map_auto_mask_so_face_writes_succeed(tmp_path, monkeypatch):
    from tests.wp_frames.test_store import _full_run
    from app.contracts import conventions
    # Frame root set through monkeypatch so it is restored on exit (a leaked DEBLUR_FRAME_ROOT from another
    # test in the same xdist worker made frame_dir_for point elsewhere: W48 fix for W45 full-suite failure).
    monkeypatch.setenv(conventions.FRAME_ROOT_ENV, str(tmp_path))
    store = FileFrameStore()
    fa = S.frame_arrays(h=60, w=40)
    raw = tmp_path / "_W45.RW2"
    raw.write_bytes(b"x" * 64)
    folder, result = _full_run(store, tmp_path, str(raw), fa)
    assert result.status == FrameStatus.COMPLETE
    folder = Path(folder)
    frame = store.load_arrays(str(folder))           # what the viewer keeps alive
    assert frame.auto_mask is not None
    new = np.full((60, 40), 0.25, np.float32)
    facejobs.save_auto_mask(str(folder), new)            # os.replace onto the file the viewer has open (Windows: WinError 5)
    assert not list(folder.glob("*.part"))
    assert not isinstance(frame.auto_mask, np.memmap)   # W45 fix: no open mapping on auto_mask.npy
    assert np.array_equal(np.load(folder / "auto_mask.npy"), new)


def test_mapped_replace_pattern_still_detected_by_store_writer(tmp_path):
    """Writer contract: a successful atomic write leaves no .part and the new content (no mapped reader)."""
    p = tmp_path / "auto_mask.npy"
    np.save(p, np.zeros((8, 8), np.float32))
    facejobs.save_auto_mask(str(tmp_path), np.ones((8, 8), np.float32))
    assert not (tmp_path / "auto_mask.npy.part").exists()
    assert float(np.load(p).mean()) == 1.0
