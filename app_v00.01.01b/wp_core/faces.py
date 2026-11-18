"""V0101B-W27 faces core: multi-face detection candidates, selection, per-face windows and union masks.

Pure functions, plain types, no I/O, no model imports. Models are injected:
  detector(image_bgr_resized, scale) -> [(box_xyxy, score), ...]   box in the coordinates of the RESIZED image
  parser(window_bgr) -> float32 probability map (h, w)             (v04 facemask.prob(..., sizes=(768,), flip=False))
  binary(prob) -> uint8 (h, w) 0/1, weight(binary, offset, feather) -> float32 (h, w)   (v04 facemask.binary / weight)

Compatibility: the PRIMARY face (rank 0 = max score x area, first seen wins ties, exactly `chain_v4.face_mask` / `wp_worker\\child.py`)
goes through the v1 recipe unchanged, so a frame with one detection reproduces the v1 mask bit for bit. Extra faces use the same
window formula and recipe except they keep the skin component under the detected box centre (W02 section 5) instead of the 15 % rule.

Contract note: `FaceDetectParams` is a local plain dataclass (W25 contract extension not merged yet); W25/W29 may replace it by the contract type.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

DETECT_SCALES = (0.5, 0.25)
DETECT_THRESH = 0.3
PARSE_SIZE = 768            # informational: the injected parser uses sizes=(768,), flip=False
OFFSET_PX = 0
FEATHER_PX = 48
MAX_FACES_CAP = 8
WINDOW_FACE_FACTOR = 1.6
WINDOW_PAD_PX = 320
CLICK_FACE_HALF_PX = 450    # nominal face half-size for a click-to-add window (W02: faces 230-600 px half on 24 MP frames)
STATUS_OK, STATUS_NO_FACE, STATUS_MODELS_MISSING = "ok", "no_face", "models_missing"


@dataclass(frozen=True)
class FaceDetectParams:
    min_score: float = 0.30
    min_rel_size: float = 0.10     # box area / largest box area; below -> detected but OFF
    max_faces: int = MAX_FACES_CAP

    def clamped(self) -> "FaceDetectParams":
        return FaceDetectParams(min(max(float(self.min_score), 0.0), 1.0), min(max(float(self.min_rel_size), 0.0), 1.0),
                                int(min(max(int(self.max_faces), 1), MAX_FACES_CAP)))


@dataclass
class Candidate:
    box: tuple            # (x0, y0, x1, y1) full-frame float coordinates
    score: float
    area: float
    rel_size: float = 1.0
    enabled: bool = True
    source: str = "auto"  # auto | click

    @property
    def rank_score(self) -> float:
        return self.score * self.area

    def centre(self):
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


def _area(box) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def _inside(pt, box) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def detect_candidates(bgr, detector: Callable, scales: Sequence[float] = DETECT_SCALES, thresh: float = DETECT_THRESH) -> list:
    """All detections of all scales, de-duplicated by box centre, ranked by score x area (descending, stable).
    Rank 0 equals v1's `best` (strict `>` keeps the first of equal scores). Returns list[Candidate]."""
    import cv2
    raw = []
    for sc in scales:
        small = cv2.resize(bgr, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        for box, score in detector(small, sc):
            b = tuple(float(v) / sc for v in box)
            if float(score) < thresh:
                continue
            raw.append(Candidate(b, float(score), _area(b)))
    order = sorted(range(len(raw)), key=lambda i: (-raw[i].rank_score, i))   # stable: earlier detection wins ties
    kept = []
    for i in order:
        c = raw[i]
        if any(_inside(c.centre(), k.box) or _inside(k.centre(), c.box) for k in kept):
            continue
        kept.append(c)
    return kept


def select_faces(candidates: Sequence[Candidate], params: FaceDetectParams | None = None) -> list:
    """Apply min score (removes), cap (keeps best ranked), relative size (sets enabled False, keeps listed). Returns new list."""
    p = (params or FaceDetectParams()).clamped()
    ok = [c for c in candidates if c.score >= p.min_score]
    ok = sorted(ok, key=lambda c: -c.rank_score)[:p.max_faces]
    if not ok:
        return []
    largest = max(c.area for c in ok)
    out = []
    for k, c in enumerate(ok):
        rel = c.area / largest if largest > 0 else 1.0
        out.append(Candidate(c.box, c.score, c.area, rel, enabled=(k == 0 or rel >= p.min_rel_size), source=c.source))
    return out


def _window_from_centre(cx, cy, half, shape):
    H, W = shape[:2]
    return int(max(cy - half, 0)), int(min(cy + half, H)), int(max(cx - half, 0)), int(min(cx + half, W))


def face_window(box, shape) -> tuple:
    """v1 window: half = 1.6 * (longer box side / 2) + 320, square, clipped. Returns (x0, y0, x1, y1)."""
    x0b, y0b, x1b, y1b = box
    cx, cy = (x0b + x1b) / 2, (y0b + y1b) / 2
    half = max(x1b - x0b, y1b - y0b) / 2 * WINDOW_FACE_FACTOR + WINDOW_PAD_PX
    y0, y1, x0, x1 = _window_from_centre(cx, cy, half, shape)
    return x0, y0, x1, y1


def click_window(x, y, shape, face_half_px: float = CLICK_FACE_HALF_PX) -> tuple:
    """Window centred on a click, same formula with a nominal face half-size. Returns (x0, y0, x1, y1)."""
    half = float(face_half_px) * WINDOW_FACE_FACTOR + WINDOW_PAD_PX
    y0, y1, x0, x1 = _window_from_centre(float(x), float(y), half, shape)
    return x0, y0, x1, y1


def click_box(x, y, face_half_px: float = CLICK_FACE_HALF_PX) -> tuple:
    h = float(face_half_px)
    return (float(x) - h, float(y) - h, float(x) + h, float(y) + h)


def primary_mask(bgr, box, parser, binary, weight):
    """The exact v1 expression on the v1 window. Returns (window, float32 window mask)."""
    x0, y0, x1, y1 = face_window(box, bgr.shape)
    return (x0, y0, x1, y1), weight(binary(parser(bgr[y0:y1, x0:x1])), OFFSET_PX, FEATHER_PX)


def centre_component(prob, box_in_window, thr: float = 0.5):
    """Binary mask keeping only the skin component under the detected box centre (fallback: the component
    with most pixels inside the box; none -> empty). Same threshold and 25x25 closing as v04 `facemask.binary`."""
    import cv2
    m = (prob > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, cc = cv2.connectedComponents(m)
    h, w = m.shape
    bx0, by0, bx1, by1 = [int(round(v)) for v in box_in_window]
    bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, w), min(by1, h)
    cx, cy = min(max((bx0 + bx1) // 2, 0), w - 1), min(max((by0 + by1) // 2, 0), h - 1)
    lab = int(cc[cy, cx])
    if lab == 0 and n > 1 and bx1 > bx0 and by1 > by0:
        inbox = cc[by0:by1, bx0:bx1]
        counts = np.bincount(inbox[inbox > 0].ravel(), minlength=n) if (inbox > 0).any() else None
        if counts is not None and counts.max() > 0:
            lab = int(counts.argmax())
    return (cc == lab).astype(np.uint8) if lab else np.zeros_like(m)


def extra_mask(bgr, box, parser, weight):
    """Extra face: v1 window and weight, but keep the component under the box centre. Returns (window, float32 window mask)."""
    x0, y0, x1, y1 = face_window(box, bgr.shape)
    prob = parser(bgr[y0:y1, x0:x1])
    local_box = (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0)
    return (x0, y0, x1, y1), weight(centre_component(prob, local_box), OFFSET_PX, FEATHER_PX)


def place(shape, window, wmask, out=None):
    """Paste a window mask into a (H, W) float32 canvas (max with existing content)."""
    out = np.zeros(shape[:2], np.float32) if out is None else out
    x0, y0, x1, y1 = window
    out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], wmask)
    return out


def union_max(shape, items) -> np.ndarray:
    """Pixel-wise max of [(window, window_mask), ...] on a zero float32 (H, W) canvas."""
    out = np.zeros(shape[:2], np.float32)
    for window, wmask in items:
        place(shape, window, wmask, out)
    return out


def toggle_patch_values(mask_window, face_crop, on: bool, others_max=None):
    """New values of the mask inside a face window after toggling that face.
    on: max(mask, face);  off: mask - face * (1 - others_max), others_max = max of the OTHER enabled faces' crops in the same
    window (zeros if none) so an enabled neighbour in an overlapping window is not erased. Result float32 clipped to [0, 1].
    DEVIATION from DECISIONS.md S4/S5 ("mask * (1 - f*(1-o))"): the multiplicative form leaves a visible residue f*(1-f) <= 0.25 on
    the feather ring of the face's own mask (measured in test_toggle_off_then_on_restores_when_no_edit); the subtractive form removes
    exactly the face's own contribution (0 where mask == face) and equals the multiplicative form where mask == 1 (brush white over
    the face is scaled by 1 - f). Exact restore (off then on) holds when no brush edit and no partially overlapping neighbour."""
    m = np.asarray(mask_window, np.float32)
    f = np.asarray(face_crop, np.float32)
    if on:
        r = np.maximum(m, f)
    else:
        o = np.zeros_like(f) if others_max is None else np.asarray(others_max, np.float32)
        r = m - f * (1.0 - o)
    return np.clip(r, 0.0, 1.0).astype(np.float32)


def compute_faces(bgr, detector, parser, binary, weight, params: FaceDetectParams | None = None,
                  detect_thresh: float = DETECT_THRESH) -> dict:
    """Full pipeline. Returns dict(status, mask float32 (H, W) = union of enabled faces, faces list, crops list).
    faces[i] = dict(box, score, rel_size, enabled, source, window); crops[i] = float32 window mask (parsed for every listed face,
    so toggling never needs a model run). Any detector/parser exception -> models_missing and a zero mask (v1 behaviour)."""
    shape = bgr.shape
    zeros = np.zeros(shape[:2], np.float32)
    try:
        cands = select_faces(detect_candidates(bgr, detector, thresh=detect_thresh), params)
        if not cands:
            return dict(status=STATUS_NO_FACE, mask=zeros, faces=[], crops=[])
        faces, crops = [], []
        for k, c in enumerate(cands):
            window, wm = primary_mask(bgr, c.box, parser, binary, weight) if k == 0 else extra_mask(bgr, c.box, parser, weight)
            faces.append(dict(box=[round(v) for v in c.box], score=round(c.score, 4), rel_size=round(c.rel_size, 4),
                              enabled=c.enabled, source=c.source, window=list(window)))
            crops.append(wm)
        mask = union_max(shape, [(tuple(f["window"]), w) for f, w in zip(faces, crops) if f["enabled"]])
        return dict(status=STATUS_OK, mask=mask, faces=faces, crops=crops)
    except Exception:
        return dict(status=STATUS_MODELS_MISSING, mask=zeros, faces=[], crops=[])


def add_click_face(bgr, x, y, parser, weight, face_half_px: float = CLICK_FACE_HALF_PX) -> dict:
    """Click-to-add: window centred on the click, centre-component rule. Returns dict(face, crop); raises on parser failure."""
    box = click_box(x, y, face_half_px)
    window = click_window(x, y, bgr.shape, face_half_px)
    x0, y0, x1, y1 = window
    prob = parser(bgr[y0:y1, x0:x1])
    wm = weight(centre_component(prob, (box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0)), OFFSET_PX, FEATHER_PX)
    return dict(face=dict(box=[round(v) for v in box], score=1.0, rel_size=1.0, enabled=True, source="click", window=list(window)), crop=wm)
