"""V0101B-W45: the face-job child must report its real failure reason, and 'done' only after every write."""
import json
from argparse import Namespace

import numpy as np
import pytest

from app.contracts.params import FaceDetectParams
from app.wp_worker import child as child_mod
from app.wp_worker import facejobs as FJ
from tests.wp_worker.test_faces_worker import TWO, TWO_BOXES, make_frame, models


def _args(d, job="faces"):
    return Namespace(job=job, frame_dir=str(d), repo_root=".", face_min_score=0.5, face_min_rel=0.0,
                     face_max=8, replace="True", x=0.0, y=0.0)


def _events(capsys):
    lines = [json.loads(l[len(child_mod.PROTO_PREFIX):]) for l in capsys.readouterr().out.splitlines() if l.startswith(child_mod.PROTO_PREFIX)]
    return lines


def test_face_child_success_emits_done_last(tmp_path, monkeypatch, capsys):
    d, _ = make_frame(tmp_path, blobs=TWO)
    monkeypatch.setattr(child_mod, "_load_face_models", lambda root, gpu: models(TWO_BOXES))
    child_mod._run_face_job(_args(d), 0.0)
    ev = _events(capsys)
    assert ev[-1]["kind"] == "done" and ev[-1]["payload"]["faces"] == 2
    assert (d / "auto_mask.npy").is_file() and not list(d.rglob("*.part"))


def test_face_child_failure_reports_reason_not_silent_exit(tmp_path, monkeypatch, capsys):
    d, _ = make_frame(tmp_path, blobs=TWO)
    monkeypatch.setattr(child_mod, "_load_face_models", lambda root, gpu: models(TWO_BOXES))

    def refuse(frame_dir, mask):
        raise PermissionError(13, "Access is denied", str(d / "auto_mask.npy.part"))
    monkeypatch.setattr(FJ, "save_auto_mask", refuse)
    with pytest.raises(SystemExit) as info:
        child_mod._run_face_job(_args(d), 0.0)
    assert info.value.code == 4
    last = _events(capsys)[-1]
    assert last["kind"] == "error" and "auto_mask.npy.part" in last["message"]
