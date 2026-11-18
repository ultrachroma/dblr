"""V0101B-W27 acceptance tests for wp_core.faces. CPU only, fake detector/parser, no models.
BINARY/WEIGHT below are verbatim copies of v03/motion_cmp/facemask.py binary()/weight() (that module loads an ONNX model at import)."""
import cv2
import numpy as np
import pytest

from app.wp_core import faces as FC


def BINARY(p, thr=0.5):
    m = (p > thr).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(m); k = np.zeros_like(m)
    for i in range(1, n):
        if st[i, 4] > 0.15 * st[1:, 4].max(): k[cc == i] = 1
    return k


def WEIGHT(m, offset=0, feather=12):
    sd = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    t = np.clip((sd + offset) / max(feather, 1e-3) + 0.5, 0, 1); return (t * t * (3 - 2 * t)).astype(np.float32)


def parser(win):          # fake parser: "skin" = pixels brighter than 128 in channel 0
    return (win[..., 0] > 128).astype(np.float32)


def make_detector(boxes, jitter=2.0):
    """boxes: [(box_xyxy_fullframe, score)]; returns the same faces at every scale, 0.25 scale jittered by `jitter` px."""
    def det(img, scale):
        out = []
        for b, s in boxes:
            j = jitter * scale if scale < 0.4 else 0.0
            out.append(([v * scale + j for v in b], s))
        return out
    return det


def frame(shape=(1000, 1400), blobs=()):
    img = np.zeros(shape + (3,), np.uint8)
    for (x0, y0, x1, y1) in blobs:
        img[y0:y1, x0:x1] = 255
    return img


def v1_recipe(bgr, dets):
    """Independent re-statement of chain_v4.face_mask selection + window + parse."""
    H, W = bgr.shape[:2]; best = None
    for sc in (0.5, 0.25):
        for b, s in dets(cv2.resize(bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), sc):
            bx = [v / sc for v in b]; a = (bx[2] - bx[0]) * (bx[3] - bx[1])
            if best is None or s * a > best[0]: best = (s * a, bx)
    x0b, y0b, x1b, y1b = best[1]; cx, cy = (x0b + x1b) / 2, (y0b + y1b) / 2; half = max(x1b - x0b, y1b - y0b) / 2 * 1.6 + 320
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, H)); x0, x1 = int(max(cx - half, 0)), int(min(cx + half, W))
    m = np.zeros((H, W), np.float32); m[y0:y1, x0:x1] = WEIGHT(BINARY(parser(bgr[y0:y1, x0:x1])), 0, 48)
    return m, [x0, y0, x1, y1]


def test_one_detection_equals_v1_recipe_bit_for_bit():
    img = frame(blobs=[(500, 300, 700, 560)]); det = make_detector([((480, 280, 720, 580), 0.85)])
    ref, win = v1_recipe(img, det)
    r = FC.compute_faces(img, det, parser, BINARY, WEIGHT)
    assert r["status"] == "ok" and len(r["faces"]) == 1 and r["faces"][0]["window"] == win
    assert np.array_equal(r["mask"], ref) and r["mask"].dtype == np.float32 and r["mask"].max() > 0.9


def test_two_detections_union_is_pixel_max_and_windows_follow_formula():
    img = frame(shape=(1200, 3000), blobs=[(300, 300, 520, 560), (2300, 400, 2520, 660)])
    boxes = [((280, 280, 540, 580), 0.9), ((2280, 380, 2540, 680), 0.8)]
    r = FC.compute_faces(img, make_detector(boxes), parser, BINARY, WEIGHT)
    assert r["status"] == "ok" and [f["enabled"] for f in r["faces"]] == [True, True]
    for f in r["faces"]:
        assert tuple(f["window"]) == FC.face_window(f["box"], img.shape)
        half = max(f["box"][2] - f["box"][0], f["box"][3] - f["box"][1]) / 2 * 1.6 + 320
        cx, cy = (f["box"][0] + f["box"][2]) / 2, (f["box"][1] + f["box"][3]) / 2
        assert f["window"] == [int(max(cx - half, 0)), int(max(cy - half, 0)), int(min(cx + half, 3000)), int(min(cy + half, 1200))]
    expected = np.zeros(img.shape[:2], np.float32)
    for f, c in zip(r["faces"], r["crops"]):
        x0, y0, x1, y1 = f["window"]; expected[y0:y1, x0:x1] = np.maximum(expected[y0:y1, x0:x1], c)
    assert np.array_equal(r["mask"], expected)
    assert r["mask"][420, 400] > 0.9 and r["mask"][520, 2400] > 0.9


def test_relative_size_gate_off_065_on_149_at_010():
    boxes = [((0, 0, 1000, 1000), 0.9), ((1100, 0, 1350, 260), 0.8), ((1500, 0, 2000, 298), 0.8)]   # areas 1e6, 65000, 149000
    cands = FC.select_faces([FC.Candidate(b, s, FC._area(b)) for b, s in boxes], FC.FaceDetectParams(min_rel_size=0.10))
    rel = {round(c.rel_size, 3): c.enabled for c in cands}
    assert rel == {1.0: True, 0.065: False, 0.149: True}
    assert [c.enabled for c in FC.select_faces([FC.Candidate(b, s, FC._area(b)) for b, s in boxes], FC.FaceDetectParams(min_rel_size=0.0))] == [True] * 3


def test_cap_8_and_min_score():
    cs = [FC.Candidate((i * 100, 0, i * 100 + 90, 90), 0.9 - i * 0.01, 8100.0) for i in range(12)]
    out = FC.select_faces(cs, FC.FaceDetectParams())
    assert len(out) == 8 and out[0].score >= out[-1].score
    assert len(FC.select_faces(cs, FC.FaceDetectParams(max_faces=99))) == 8
    assert len(FC.select_faces(cs, FC.FaceDetectParams(max_faces=3))) == 3
    assert len(FC.select_faces(cs, FC.FaceDetectParams(min_score=0.855))) == 5      # 0.90 ... 0.86


def test_dedupe_across_scales_and_rank_order():
    img = frame(blobs=[(500, 300, 700, 560)])
    det = make_detector([((480, 280, 720, 580), 0.85), ((100, 100, 200, 220), 0.6)], jitter=3.0)
    c = FC.detect_candidates(img, det)
    assert len(c) == 2 and c[0].score == 0.85 and c[0].rank_score >= c[1].rank_score
    # rank 0 equals v1 "best" box exactly (not the jittered 0.25-scale twin)
    _, win = v1_recipe(img, det)
    assert list(FC.face_window(c[0].box, img.shape)) == win


def test_detect_thresh_filters():
    img = frame()
    assert FC.detect_candidates(img, make_detector([((10, 10, 100, 100), 0.29)])) == []


def test_window_clipped_to_frame():
    for box in [(-50, -50, 100, 120), (1300, 900, 1450, 1050), (0, 0, 1400, 1000)]:
        x0, y0, x1, y1 = FC.face_window(box, (1000, 1400))
        assert 0 <= x0 < x1 <= 1400 and 0 <= y0 < y1 <= 1000
    x0, y0, x1, y1 = FC.click_window(5, 5, (1000, 1400))
    assert (x0, y0) == (0, 0) and x1 <= 1400 and y1 <= 1000
    x0, y0, x1, y1 = FC.click_window(1395, 995, (1000, 1400))
    assert x1 == 1400 and y1 == 1000


def test_component_under_centre_keeps_small_face_that_15pct_rule_drops():
    big, small = (100, 100, 600, 700), (900, 300, 960, 380)       # small ~1 % of big
    img = frame(shape=(900, 1100), blobs=[big, small])
    prob = parser(img)
    assert BINARY(prob)[340, 930] == 0                              # v1 rule drops it
    cc = FC.centre_component(prob, (900, 300, 960, 380))
    assert cc[340, 930] == 1 and cc[400, 300] == 0                  # kept; big face not included
    (win, wm) = FC.extra_mask(img, (880, 280, 980, 400), parser, WEIGHT)
    placed = FC.place(img.shape, win, wm)
    assert placed[340, 930] > 0.9 and placed[400, 300] < 0.01


def test_centre_component_fallback_and_empty():
    prob = np.zeros((200, 200), np.float32); prob[20:60, 20:60] = 1
    assert FC.centre_component(prob, (10, 10, 70, 70)).sum() > 0          # centre (40,40) inside blob
    prob2 = np.zeros((200, 200), np.float32); prob2[20:60, 20:60] = 1
    assert FC.centre_component(prob2, (100, 100, 190, 190)).sum() == 0    # no skin near the box at all


def test_toggle_off_then_on_restores_when_no_edit():
    img = frame(shape=(900, 1100), blobs=[(300, 200, 520, 480)])
    r = FC.compute_faces(img, make_detector([((280, 180, 540, 500), 0.9)]), parser, BINARY, WEIGHT)
    x0, y0, x1, y1 = r["faces"][0]["window"]; crop = r["crops"][0]; orig = r["mask"][y0:y1, x0:x1].copy()
    off = FC.toggle_patch_values(orig, crop, on=False)
    assert off.max() < 1e-6
    back = FC.toggle_patch_values(off, crop, on=True)
    assert np.abs(back - orig).max() <= 1e-6


def test_toggle_off_scales_brush_edit_and_protects_enabled_neighbour():
    crop = np.zeros((50, 50), np.float32); crop[10:30, 10:30] = 1
    edited = crop.copy(); edited[35:45, 35:45] = 1                       # brush edit outside the face
    off = FC.toggle_patch_values(edited, crop, on=False)
    assert off[20, 20] == 0 and off[40, 40] == 1                        # edit outside face weight untouched
    edited2 = np.maximum(crop, 0.5); off2 = FC.toggle_patch_values(edited2, crop, on=False)
    assert np.allclose(off2[10:30, 10:30], 0.0)                         # edit inside the face is scaled with it
    other = np.zeros_like(crop); other[10:30, 10:30] = 1                # fully enabled neighbour overlapping the window
    assert np.array_equal(FC.toggle_patch_values(crop, crop, on=False, others_max=other), crop)
    r = FC.toggle_patch_values(np.full_like(crop, 7.0), crop, on=True)  # clipped
    assert r.max() <= 1.0 and r.min() >= 0.0


def test_no_face_gives_zero_mask_and_status():
    img = frame()
    r = FC.compute_faces(img, make_detector([]), parser, BINARY, WEIGHT)
    assert r["status"] == "no_face" and r["faces"] == [] and not r["mask"].any() and r["mask"].shape == img.shape[:2]


def test_parser_or_detector_exception_is_models_missing():
    img = frame(blobs=[(500, 300, 700, 560)]); det = make_detector([((480, 280, 720, 580), 0.85)])
    def bad(_): raise RuntimeError("no model")
    r = FC.compute_faces(img, det, bad, BINARY, WEIGHT)
    assert r["status"] == "models_missing" and not r["mask"].any()
    def bad_det(*_): raise RuntimeError("no detector")
    assert FC.compute_faces(img, bad_det, parser, BINARY, WEIGHT)["status"] == "models_missing"


def test_disabled_face_not_in_auto_mask_but_has_crop():
    img = frame(shape=(1200, 3000), blobs=[(300, 300, 700, 800), (2300, 400, 2340, 440)])
    boxes = [((280, 280, 720, 820), 0.9), ((2280, 380, 2360, 460), 0.8)]     # second area 6400 / 237600 = 2.7 % -> off
    r = FC.compute_faces(img, make_detector(boxes), parser, BINARY, WEIGHT)
    assert [f["enabled"] for f in r["faces"]] == [True, False] and len(r["crops"]) == 2
    assert r["mask"][420, 2320] == 0 and r["crops"][1].max() > 0.5


def test_add_click_face():
    img = frame(shape=(900, 1100), blobs=[(300, 200, 420, 340)])
    a = FC.add_click_face(img, 360, 270, parser, WEIGHT, face_half_px=100)
    assert a["face"]["source"] == "click" and a["face"]["enabled"] and a["crop"].max() > 0.9
    x0, y0, x1, y1 = a["face"]["window"]; assert a["crop"].shape == (y1 - y0, x1 - x0)


def test_deterministic_and_no_input_mutation():
    img = frame(shape=(1200, 3000), blobs=[(300, 300, 520, 560), (2300, 400, 2520, 660)]); keep = img.copy()
    det = make_detector([((280, 280, 540, 580), 0.9), ((2280, 380, 2540, 680), 0.8)])
    a = FC.compute_faces(img, det, parser, BINARY, WEIGHT); b = FC.compute_faces(img, det, parser, BINARY, WEIGHT)
    assert np.array_equal(a["mask"], b["mask"]) and np.array_equal(img, keep)
