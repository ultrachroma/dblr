"""V0101B-W49: library output on the worker's stdout must never break the JSON message channel.
Child: protocol goes to a private dup of the original stdout, fd 1 / sys.stdout point at stderr, lines carry a prefix.
Parent: only prefixed, well-formed lines count; other lines are logged and skipped."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from app.contracts.params import FaceDetectParams
from app.contracts.worker import RuntimeConfig
from app.wp_worker import child as child_mod
from app.wp_worker import worker as worker_mod
from app.wp_worker.worker import Worker
from app.tests.wp_worker.test_faces_worker import TWO_BOXES, make_frame, models  # noqa: F401  (models used by the launcher)

APP_ROOT = Path(__file__).resolve().parents[2]
NOISE = "Skip loading CUDA and cuDNN DLLs since torch is imported."


def test_prefix_is_identical_in_child_and_parent():
    assert child_mod.PROTO_PREFIX == worker_mod.PROTO_PREFIX


LAUNCHER = r'''
import importlib.util, os, sys
sys.path.insert(0, {root!r})
print({noise!r}, flush=True)                 # python-level noise before the first message
spec = importlib.util.spec_from_file_location("child_real", {child!r}); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m._facejobs(); m.claim_protocol_channel()
from app.tests.wp_worker.test_faces_worker import TWO_BOXES, models
m._load_face_models = lambda root, gpu: models(TWO_BOXES)
orig = m.emit_message
def noisy(obj):                                # noise between messages: python print and C-level write to fd 1
    print({noise!r}, flush=True); os.write(1, b"fd-level noise\n"); orig(obj)
m.emit_message = noisy
m.main(sys.argv[1:])
'''


def _launcher(tmp_path):
    p = tmp_path / "noisy_child.py"
    p.write_text(LAUNCHER.format(root=str(APP_ROOT), noise=NOISE, child=str(Path(child_mod.__file__))), encoding="utf-8")
    return p


def test_real_child_faces_job_with_noise_reaches_done(tmp_path, caplog):
    d, _ = make_frame(tmp_path, blobs=[(300, 300, 520, 560), (2300, 400, 2520, 660)])
    events = []
    w = Worker(RuntimeConfig(sys.executable, sys.executable, str(tmp_path)), child_path=_launcher(tmp_path))
    job = w.detect_faces(str(d), FaceDetectParams(0.5, 0.0, 8), True, events.append)
    assert job.wait(60) == 0
    time.sleep(.3)
    kinds = [e.kind for e in events]
    assert kinds[-1] == "done" and "error" not in kinds
    assert not any("Malformed" in e.message for e in events)
    assert (d / "auto_mask.npy").is_file() and not list(d.rglob("*.part"))
    assert np.load(d / "auto_mask.npy").any()


def test_parent_skips_non_protocol_lines_and_malformed_framed_line(tmp_path):
    src = ("import json\n"
           "print('Skip loading CUDA and cuDNN DLLs since torch is imported.', flush=True)\n"
           "print('{\"kind\": \"done\"}', flush=True)\n"             # looks like a message but is unframed: ignored
           "print('@@DEBLUR1 {broken', flush=True)\n"             # framed but malformed: logged as Malformed
           "print('@@DEBLUR1 ' + json.dumps({'v':1,'kind':'progress','stage':'face_mask','fraction':.5,'elapsed_s':0}), flush=True)\n"
           "print('more noise', flush=True)\n"
           "print('@@DEBLUR1 ' + json.dumps({'v':1,'kind':'done','stage':'ready','fraction':1,'elapsed_s':0}), flush=True)\n")
    script = tmp_path / "c.py"; script.write_text(src, encoding="utf-8")
    proc, pj = worker_mod._spawn_in_kill_job([sys.executable, str(script)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                             text=True, encoding="utf-8", bufsize=1)
    events = []; job = worker_mod._Job(proc, tmp_path, events.append, pj)
    assert job.wait(10) == 0
    kinds = [e.kind for e in events]
    assert kinds.count("done") == 1 and kinds.count("progress") == 1 and kinds[-1] == "done"
    assert sum(1 for e in events if e.kind == "log" and "Malformed" in e.message) == 1
    assert not any(NOISE in e.message for e in events)


def test_claim_channel_moves_library_output_off_the_message_channel(tmp_path):
    """Real child code path in a subprocess: noise via print and via fd 1 goes to stderr, messages only on the original stdout."""
    script = tmp_path / "claim.py"
    script.write_text(
        "import importlib.util, os, sys\n"
        f"spec = importlib.util.spec_from_file_location('c', {str(Path(child_mod.__file__))!r}); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m.claim_protocol_channel()\n"
        "print('py noise'); os.write(1, b'fd noise\\n'); sys.stdout.write('late noise\\n')\n"
        "m.emit_message({'v': 1, 'kind': 'done'})\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=30)
    assert r.stdout.splitlines() == [child_mod.PROTO_PREFIX + json.dumps({"v": 1, "kind": "done"})]
    assert "py noise" in r.stderr and "fd noise" in r.stderr and "late noise" in r.stderr
