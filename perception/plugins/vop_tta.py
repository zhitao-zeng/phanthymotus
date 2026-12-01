"""Horizontal-flip fusion and per-class gating for the frozen VOP detector.

The shipped engine is NMS-free and its single-view boxes are already close to
the annotation: on 1,999 held-out clean-data images, rescaling every box by
anything in 0.90..1.10 lowers macro-F1, so there is no global box bias left to
correct.  What is left is variance.  Averaging the identity view with a mirrored
view (weighted-box fusion, score = max over views) moves matched boxes closer to
their targets and recovers objects only one view fired on: +1.10 macro-F1 on
the 8k fit split, +0.94 on the disjoint 2k split, at ~2x inference cost.

Gating is per class because the official metric matches per class and takes the
macro mean: each class's F1(threshold) curve is independent of the others, and
rare classes genuinely prefer a different operating point than `person`.  The
table lives in vop_calibration.py; it is shrunk toward the global point so a
class with few examples cannot drag the score with its own noise.
"""

from __future__ import annotations

import numpy as np

from plugins.vop_calibration import DEFAULT_THRESHOLD, THRESHOLDS

DEFAULT_TTA_VIEWS = 2
DEFAULT_FUSION_IOU = 0.575
# Lowest score any view may carry into fusion. The per-class table never goes
# below 0.37, so 0.25 leaves headroom without paying for boxes nothing keeps.
DECODE_FLOOR = 0.25
# The consensus fusion below is a one-to-one-box rematch: an identity box is
# kept or corrected by the best same-class mirrored box at IoU >= 0.70, and the
# score is the max over the pair.  A box below 0.25 can still be lifted over its
# class gate by the mirrored view, so the consensus path decodes down to the
# floor the calibration cache was built at (0.02) instead of DECODE_FLOOR.
CONSENSUS_DECODE_FLOOR = 0.02
CONSENSUS_IOU = 0.70
# The id<->flip rematch above is deliberately left at 0.70: that threshold
# decides which mirrored box is treated as the same physical object, and
# loosening it would average together distinct neighbours.  Duplicate
# suppression after fusion is a different decision -- two same-class boxes
# whose IoU is in [0.60, 0.70) are still the same object to a strict IoU>=0.70
# matcher (they cost one FP and one FN), so they are removed at 0.60.  On the
# clean 8k split this is +0.019 / +0.043 gt-active macro-F1 over 0.70.
DEDUPE_IOU = 0.60
# Global tightening of the shipped per-class gate, applied only on the
# consensus path.  The table in vop_calibration.py was fitted on single-view
# scores; taking the max of the identity and mirrored views shifts the score
# distribution upward and makes it recall-biased.  On the clean 8k split
# (two disjoint halves, strict IoU>=0.70) `GATE + 0.05` gains +0.49 / +0.34
# gt-active macro-F1 over `GATE` and raises the union-macro primary by
# +1.15 / +0.65, while retaining 96% of the matched boxes.  The emitted
# confidences are unchanged; only the keep decision moves.
SCORE_DELTA = 0.05


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def flip_boxes(boxes: np.ndarray, width: float) -> np.ndarray:
    """Mirror boxes decoded from a horizontally flipped frame back into frame
    coordinates. The order swap is the whole point: forgetting it returns a box
    that still looks plausible and is silently on the wrong side."""
    out = np.asarray(boxes, dtype=np.float32).copy()
    if out.size == 0:
        return out
    x1 = width - out[:, 2]
    x2 = width - out[:, 0]
    out[:, 0], out[:, 2] = x1, x2
    return out


def fuse_views(views, n_views: int | None = None, iou_thr: float = DEFAULT_FUSION_IOU):
    """Weighted-box fusion over views: (boxes, scores, classes) -> fused triple.

    Boxes are clustered per class, in descending score order, against the
    running weighted mean of each cluster, so a long chain of drifting boxes
    cannot merge two objects. The fused score is the max over member views --
    the identity view's own confidence stays meaningful, which is what keeps a
    global threshold comparable to the single-view one.
    """
    boxes, scores, classes = [], [], []
    for b, s, c in views:
        for k in range(len(s)):
            boxes.append(b[k]); scores.append(float(s[k])); classes.append(int(c[k]))
    if not scores:
        return (np.zeros((0, 4), np.float32), np.zeros(0, np.float32),
                np.zeros(0, np.int32))
    boxes = np.asarray(boxes, np.float32)
    scores = np.asarray(scores, np.float32)
    classes = np.asarray(classes, np.int32)
    order = np.argsort(-scores)

    out_b, out_s, out_c = [], [], []
    for cls in np.unique(classes):
        members = []            # list[list[int]]
        fused = np.zeros((0, 4), np.float32)
        for i in order[classes[order] == cls]:
            if len(members):
                ious = np.array([_iou(boxes[i], fb) for fb in fused], np.float32)
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    members[j].append(i)
                    w = scores[members[j]]
                    fused[j] = (boxes[members[j]] * w[:, None]).sum(0) / w.sum()
                    continue
            members.append([i])
            fused = np.vstack([fused, boxes[i:i + 1]])
        for mem in members:
            w = scores[mem]
            out_b.append((boxes[mem] * w[:, None]).sum(0) / w.sum())
            out_s.append(float(scores[mem].max()))
            out_c.append(int(cls))
    out_b = np.asarray(out_b, np.float32)
    out_s = np.asarray(out_s, np.float32)
    out_c = np.asarray(out_c, np.int32)
    order = np.argsort(-out_s)
    return out_b[order], out_s[order], out_c[order]


def class_threshold(cls_id: int) -> float:
    if 0 <= cls_id < len(THRESHOLDS):
        return THRESHOLDS[cls_id]
    return DEFAULT_THRESHOLD


def gate(boxes, scores, classes, thresholds=None, score_delta: float = 0.0):
    """Keep each detection against its own class threshold (or one global one).

    ``score_delta`` tightens the per-class table by a common amount; it does not
    apply to the single global threshold, which is passed explicitly by callers
    that disabled calibration.
    """
    if len(scores) == 0:
        return boxes, scores, classes
    if thresholds is None:
        keep = np.array([float(s) >= class_threshold(int(c)) + score_delta
                         for s, c in zip(scores, classes)], bool)
    else:
        keep = scores >= float(thresholds)
    return boxes[keep], scores[keep], classes[keep]


def _clip_to_frame(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.asarray(boxes, np.float32).copy()
    if out.size == 0:
        return out
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(width))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(height))
    return out


def fuse_consensus(views, width: int, height: int, iou_thr: float = CONSENSUS_IOU):
    """Consensus of the identity and mirrored views, one identity box at a time.

    For every identity detection (in descending score order) find the best
    same-class mirrored detection with IoU >= ``iou_thr``; when one exists the
    fused box is the coordinate midpoint and the fused score is the max of the
    two scores, otherwise the identity detection is kept untouched.  Mirrored
    detections never add boxes on their own: this variant only lifts the score
    of identity boxes and nudges their geometry, which is what the local dev
    replay measured.  A same-class dedupe at ``DEDUPE_IOU`` (0.60) then removes
    near-duplicates, keeping the higher-scoring box; the 0.70 match above is
    unaffected because it uses ``CONSENSUS_IOU``.
    """
    prepared = []
    for b, s, c in views:
        b = _clip_to_frame(b, width, height)
        s = np.asarray(s, np.float32)
        c = np.asarray(c, np.int32)
        order = np.argsort(-s, kind='stable')
        prepared.append((b[order], s[order], c[order]))

    if len(prepared) == 1:
        return prepared[0]

    ib, isc, ic = prepared[0]
    fb, fs, fc = prepared[1]
    out_b, out_s, out_c = [], [], []
    for k in range(len(isc)):
        best_j, best_iou = -1, iou_thr
        for j in np.where(fc == ic[k])[0]:
            iou = _iou(ib[k], fb[j])
            if iou >= best_iou:
                best_j, best_iou = int(j), iou
        if best_j >= 0:
            out_b.append((ib[k] + fb[best_j]) / 2.0)
            out_s.append(float(max(isc[k], fs[best_j])))
        else:
            out_b.append(ib[k])
            out_s.append(float(isc[k]))
        out_c.append(int(ic[k]))
    out_b = (np.asarray(out_b, np.float32) if out_b
             else np.zeros((0, 4), np.float32))
    out_s = np.asarray(out_s, np.float32)
    out_c = np.asarray(out_c, np.int32)
    return out_b, out_s, out_c


def _dedupe_same_class(boxes, scores, classes, iou_thr: float = DEDUPE_IOU):
    order = np.argsort(-scores, kind='stable')
    keep = []
    for i in order:
        duplicate = False
        for j in keep:
            if classes[i] == classes[j] and _iou(boxes[i], boxes[j]) >= iou_thr:
                duplicate = True
                break
        if not duplicate:
            keep.append(int(i))
    keep = np.asarray(keep, np.int32)
    return boxes[keep], scores[keep], classes[keep]


def detect_with_fusion(infer, decode, frame, *, confidence: float,
                       tta_views: int = DEFAULT_TTA_VIEWS,
                       fusion_iou: float = DEFAULT_FUSION_IOU,
                       use_class_thresholds: bool = True):
    """Run one frame through the engine (optionally twice) and gate the result.

    `infer` is the engine's ``infer(frame) -> (outputs, meta)``; `decode` is
    ``decode_detections(outputs, meta, conf) -> (boxes, scores, classes)``. Both
    are passed in rather than imported so this module stays free of the engine
    and the plugin, and so a test can drive it with plain arrays.
    """
    if tta_views >= 2:
        # Both views must be decoded at the same floor the dev replay used;
        # otherwise a low-score identity box can never be lifted by its
        # mirrored partner and the runtime output drifts from the candidate.
        floor = CONSENSUS_DECODE_FLOOR if use_class_thresholds else min(
            CONSENSUS_DECODE_FLOOR, float(confidence))
        height, width = frame.shape[:2]
        outputs, meta = infer(frame)
        boxes, scores, classes = decode(outputs, meta, floor)
        outputs2, meta2 = infer(frame[:, ::-1])
        b2, s2, c2 = decode(outputs2, meta2, floor)
        boxes, scores, classes = fuse_consensus(
            [(boxes, scores, classes), (flip_boxes(b2, width), s2, c2)],
            width, height)
        boxes, scores, classes = gate(
            boxes, scores, classes,
            None if use_class_thresholds else confidence,
            score_delta=SCORE_DELTA if use_class_thresholds else 0.0)
        return _dedupe_same_class(boxes, scores, classes)

    floor = DECODE_FLOOR if use_class_thresholds else confidence
    outputs, meta = infer(frame)
    boxes, scores, classes = decode(outputs, meta, floor)
    return gate(boxes, scores, classes, None if use_class_thresholds else confidence)
