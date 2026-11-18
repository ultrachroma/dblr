"""V0101B-W29: faces + bokeh at prep, re-detect and add-face jobs. CPU only, fake detector/parser, no models, no GPU."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from app.contracts.errors import WorkerError
from app.contracts.params import FaceDetectParams
from app.contracts.worker import RuntimeConfig, Stage
from app.tests.wp_core.test_faces import BINARY, WEIGHT, make_detector, parser, v1_recipe
from app.wp_core.bokeh import bokeh_weight
from app.wp_frames.store import FileFrameStore
from app.wp_worker import child as child_mod
from app.wp_worker import facejobs as FJ
from app.wp_worker.worker import Worker


def models(boxes):
    return FJ.Models(make_detector(boxes), parser, BINARY, WEIGHT)


def quiet(*args, **kwargs):
    return None


def make_frame(tmp_path, shape=(1200, 3000), blobs=(), with_misc=True):
    """Frame folder with view.npy, misc.npy (white blobs on black, float16 RGB) and decode_info.json (shape)."""
    d = tmp_path / "frame_deblur"; d.mkdir()
    img = np.zeros(shape + (3,), np.float16)
    for x0, y0, x1, y1 in blobs:
        img[y0:y1, x0:x1] = 1.0
    np.save(d / "view.npy", img)
    if with_misc:
        np.save(d / "misc.npy", img)
    (d / "decode_info.json").write_text(json.dumps({"shape": list(shape)}), encoding="utf-8")
    return d, (np.asarray(img, np.float32) * 255 + .5).astype(np.uint8)[..., ::-1].copy()   # RGB -> BGR like the child


TWO = [(300, 300, 520, 560), (2300, 400, 2520, 660)]
TWO_BOXES = [((280, 280, 540, 580), 0.9), ((2280, 380, 2540, 680), 0.8)]


def listing(d):
    return sorted(str(p.relative_to(d)) for p in Path(d).rglob("*"))


def test_prep_one_face_mask_equals_v1_recipe_and_writes_sidecars(tmp_path):
    d, bgr = make_frame(tmp_path, blobs=[(500, 300, 700, 560)])
    det = make_detector([((480, 280, 720, 580), 0.85)])
    ref, win = v1_recipe(bgr, det)
    r = FJ.prep_faces(bgr, FJ.Models(det, parser, BINARY, WEIGHT), d)
    assert r["status"] == "ok" and r["faces"][0]["window"] == win
    assert np.array_equal(r["mask"], ref) and r["mask"].dtype == np.float32
    faces = FileFrameStore().load_faces(str(d))
    assert [(f.index, f.enabled, f.source, f.parsed, list(f.window)) for f in faces] == [(0, True, "auto", True, win)]
    crop = FileFrameStore().load_face_crop(str(d), 0)
    assert crop.dtype == np.float16 and crop.shape == (win[3] - win[1], win[2] - win[0])
    assert not list(d.rglob("*.part"))


def test_prep_two_faces_union_no_face_and_models_missing(tmp_path):
    d, bgr = make_frame(tmp_path, blobs=TWO)
    r = FJ.prep_faces(bgr, models(TWO_BOXES), d)
    expected = np.zeros(bgr.shape[:2], np.float32)
    for f, c in zip(r["faces"], r["crops"]):
        x0, y0, x1, y1 = f["window"]; expected[y0:y1, x0:x1] = np.maximum(expected[y0:y1, x0:x1], c)
    assert np.array_equal(r["mask"], expected) and len(FileFrameStore().load_faces(str(d))) == 2
    d2 = tmp_path / "nf"; d2.mkdir()
    r = FJ.prep_faces(bgr, FJ.Models(lambda i, s: [], parser, BINARY, WEIGHT), d2)
    assert r["status"] == "no_face" and not r["mask"].any() and FileFrameStore().load_faces(str(d2)) == []
    d3 = tmp_path / "mm"; d3.mkdir()

    def boom(win):
        raise RuntimeError("no weights")
    r = FJ.prep_faces(bgr, FJ.Models(make_detector(TWO_BOXES), boom, BINARY, WEIGHT), d3)
    assert r["status"] == "models_missing" and not r["mask"].any() and "no weights" in r["error"] and listing(d3) == []


def test_prep_bokeh_writes_float16_map_equal_to_core(tmp_path):
    d, _ = make_frame(tmp_path, blobs=TWO)
    view = np.load(d / "view.npy")
    assert FJ.prep_bokeh(d, view) is True
    b = FileFrameStore().load_bokeh(str(d))
    assert b.dtype == np.float16 and b.shape == view.shape[:2] and np.array_equal(np.asarray(b), bokeh_weight(view))
    assert not list(d.rglob("*.part"))


def test_ensure_bokeh_creates_once_then_noop(tmp_path):
    d, _ = make_frame(tmp_path, blobs=TWO)
    assert not (d / "bokeh.npy").exists()
    assert Worker.ensure_bokeh(d) is True and (d / "bokeh.npy").is_file()
    stamp = (d / "bokeh.npy").stat().st_mtime_ns
    assert Worker.ensure_bokeh(d) is False and (d / "bokeh.npy").stat().st_mtime_ns == stamp


def test_faces_job_replace_rewrites_faces_and_auto_mask(tmp_path):
    d, bgr = make_frame(tmp_path, blobs=TWO)
    events = []
    out = FJ.run_faces_job(d, FaceDetectParams(), True, models(TWO_BOXES), lambda *a, **k: events.append(a))
    assert out == {"faces": 2, "face_mask_status": "ok"}
    faces = FileFrameStore().load_faces(str(d))
    assert [f.enabled for f in faces] == [True, True]
    mask = np.load(d / "auto_mask.npy")
    assert mask.dtype == np.float32 and mask[420, 400] > 0.9 and mask[520, 2400] > 0.9
    assert events[0][1:3] == ("face_mask", 0.0) and events[-1][2] == 1.0 and not list(d.rglob("*.part"))
    FJ.run_faces_job(d, FaceDetectParams(max_faces=1), True, models(TWO_BOXES), quiet)   # Replace: stale face and crop go
    assert [f.index for f in FileFrameStore().load_faces(str(d))] == [0]
    assert not (d / "faces" / "face_1.npy").exists() and np.load(d / "auto_mask.npy")[520, 2400] == 0


def test_faces_job_keep_adds_only_new_faces_and_keeps_existing(tmp_path):
    d, _ = make_frame(tmp_path, blobs=TWO)
    FJ.run_faces_job(d, FaceDetectParams(), True, models(TWO_BOXES[:1]), quiet)
    before = FileFrameStore().load_faces(str(d))
    crop0 = np.load(d / "faces" / "face_0.npy").copy()
    out = FJ.run_faces_job(d, FaceDetectParams(), False, models(TWO_BOXES), quiet)
    after = FileFrameStore().load_faces(str(d))
    assert out["faces"] == 2 and after[0] == before[0] and after[1].index == 1 and after[1].enabled
    assert np.array_equal(np.load(d / "faces" / "face_0.npy"), crop0)
    assert np.load(d / "auto_mask.npy")[520, 2400] > 0.9


def test_faces_job_without_misc_is_cache_missing_and_changes_nothing(tmp_path, capsys):
    d, _ = make_frame(tmp_path, blobs=TWO, with_misc=False)
    before = listing(d)
    with pytest.raises(FJ.CacheMissing):
        FJ.run_faces_job(d, FaceDetectParams(), True, models(TWO_BOXES))
    assert listing(d) == before
    with pytest.raises(SystemExit) as exc:      # the child entry point: exit 3 and an error event 'cache_missing'
        child_mod.main(["--job", "faces", "--frame-dir", str(d), "--repo-root", str(tmp_path)])
    assert exc.value.code == 3 and listing(d) == before
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1][len(child_mod.PROTO_PREFIX):])
    assert line["kind"] == "error" and line["payload"]["error"] == "cache_missing"


def test_worker_methods_refuse_without_misc_before_spawning(tmp_path, monkeypatch):
    d, _ = make_frame(tmp_path, blobs=TWO, with_misc=False)

    def forbidden(*a, **k):
        raise AssertionError("must not spawn")
    monkeypatch.setattr("app.wp_worker.worker.subprocess.Popen", forbidden)
    w = Worker(RuntimeConfig(sys.executable, sys.executable, str(tmp_path)))
    for call in (lambda: w.detect_faces(str(d), FaceDetectParams(), True, quiet), lambda: w.add_face(str(d), 10, 10, quiet)):
        with pytest.raises(WorkerError) as exc:
            call()
        assert "cache_missing" in str(exc.value) and exc.value.stage == "face_mask"
    assert listing(d) == ["decode_info.json", "view.npy"]


def test_add_face_appends_crop_and_face_and_updates_auto_mask(tmp_path):
    d, _ = make_frame(tmp_path, blobs=TWO + [(1300, 300, 1700, 800)])
    FJ.run_faces_job(d, FaceDetectParams(), True, models(TWO_BOXES), quiet)
    out = FJ.run_add_face_job(d, 1500, 550, models([]))
    assert out["faces"] == 3 and out["added_index"] == 2 and out["parsed"] is True
    faces = FileFrameStore().load_faces(str(d))
    assert faces[2].source == "click" and faces[2].enabled and (d / "faces" / "face_2.npy").is_file()
    assert np.load(d / "auto_mask.npy")[550, 1500] > 0.9
    out = FJ.run_add_face_job(d, 2900, 1150, models([]))      # click on empty background: listed, off, no crop
    last = FileFrameStore().load_faces(str(d))[-1]
    assert out["parsed"] is False and not last.parsed and not last.enabled and not (d / "faces" / f"face_{last.index}.npy").exists()


def test_detect_and_add_launch_child_with_job_arguments(tmp_path):
    d, _ = make_frame(tmp_path, blobs=TWO)
    child = tmp_path / "argv_child.py"
    child.write_text("import json,sys\nopen(sys.argv[sys.argv.index('--frame-dir')+1]+'/argv.json','w').write(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    w = Worker(RuntimeConfig(sys.executable, sys.executable, str(tmp_path)), child_path=child)
    job = w.detect_faces(str(d), FaceDetectParams(0.4, 0.2, 5), False, quiet)
    assert job.wait(120) == 0  # W48: child start can exceed 10 s under machine load
    argv = json.loads((d / "argv.json").read_text())
    assert argv[:2] == ["--job", "faces"] and argv[argv.index("--replace") + 1] == "False"
    assert [argv[argv.index(k) + 1] for k in ("--face-min-score", "--face-min-rel", "--face-max")] == ["0.4", "0.2", "5"]
    job = w.add_face(str(d), 12.5, 7, quiet)
    assert job.wait(120) == 0 and not job.running
    argv = json.loads((d / "argv.json").read_text())
    assert argv[:2] == ["--job", "add_face"] and argv[argv.index("--x") + 1] == "12.5"


def test_cancel_mid_job_leaves_no_part_files(tmp_path):
    d, _ = make_frame(tmp_path, blobs=TWO)
    (d / "faces").mkdir()
    child = tmp_path / "slow_child.py"
    child.write_text(
        "import sys,time,pathlib\nd=pathlib.Path(sys.argv[sys.argv.index('--frame-dir')+1])\n"
        "(d/'auto_mask.npy.part').write_bytes(b'x');(d/'faces'/'face_0.npy.part').write_bytes(b'x')\n"
        "print('@@DEBLUR1 {\"v\":1,\"kind\":\"progress\",\"stage\":\"face_mask\",\"fraction\":0.1,\"elapsed_s\":0,\"message\":\"\",\"payload\":{}}',flush=True)\n"
        "time.sleep(60)\n", encoding="utf-8")
    events = []
    w = Worker(RuntimeConfig(sys.executable, sys.executable, str(tmp_path)), child_path=child)
    job = w.detect_faces(str(d), FaceDetectParams(), True, events.append)
    deadline = time.monotonic() + 10
    while not any(e.kind == "progress" for e in events) and time.monotonic() < deadline:
        time.sleep(.05)
    job.cancel(); job.wait(120)  # W48: bounded by child tree kill, not a fixed 5 s budget under load
    deadline = time.monotonic() + 30
    while job.running and time.monotonic() < deadline:
        time.sleep(.05)
    assert not job.running and not list(d.rglob("*.part")) and any(e.kind == "cancelled" for e in events)
    assert job.stage == Stage.FACE_MASK


def _junction(link: Path, target: Path) -> bool:
    import os, subprocess
    try:
        if os.name == "nt":
            return subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True).returncode == 0
        os.symlink(target, link, target_is_directory=True)
        return True
    except OSError:
        return False


def test_faces_dir_link_is_never_followed_by_write_faces_or_part_cleanup(tmp_path):
    """V0101B-W29-V: a faces/ junction/symlink must not let the job delete or touch files outside the frame folder."""
    frame, outside = tmp_path / "frame", tmp_path / "outside"
    frame.mkdir(); outside.mkdir()
    (outside / "face_5.npy").write_bytes(b"victim"); (outside / "x.part").write_bytes(b"victim2")
    if not _junction(frame / "faces", outside):
        pytest.skip("cannot create a link here")
    try:
        FJ.write_faces(frame, [], {})
    except Exception:
        pass  # the store may refuse to write through the link; either way nothing outside may change
    assert (outside / "face_5.npy").read_bytes() == b"victim"
    from app.wp_worker.worker import _Job
    job = _Job.__new__(_Job); job.frame_dir = frame
    job._cleanup_parts()
    assert (outside / "x.part").read_bytes() == b"victim2"
