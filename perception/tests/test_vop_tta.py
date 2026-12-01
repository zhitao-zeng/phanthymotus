"""Tests for the mirrored-view fusion and per-class confidence gate."""

import numpy as np

from plugins import vop_tta
from plugins.vop_calibration import DEFAULT_THRESHOLD, THRESHOLDS


def _views(boxes, scores, classes):
    return (np.asarray(boxes, np.float32), np.asarray(scores, np.float32),
            np.asarray(classes, np.int32))


def test_flip_boxes_mirrors_and_swaps_edges():
    boxes = np.array([[0.0, 0.0, 10.0, 20.0]], np.float32)
    out = vop_tta.flip_boxes(boxes, 200)
    assert out[0].tolist() == [190.0, 0.0, 200.0, 20.0]


def test_flip_boxes_accepts_an_empty_result():
    out = vop_tta.flip_boxes(np.zeros((0, 4), np.float32), 640)
    assert out.shape == (0, 4)


def test_fusion_merges_a_mirrored_duplicate_and_keeps_max_score():
    """The same object seen in both views must collapse to one box whose score
    is the max of the two -- not the average, which would silently move the
    global operating point."""
    box = np.array([[100.0, 40.0, 160.0, 120.0]], np.float32)
    mirrored = vop_tta.flip_boxes(box, 640)
    fused = vop_tta.fuse_views([
        _views(box, [0.9], [0]),
        # A view decodes in mirrored-frame coordinates; map it back first.
        _views(vop_tta.flip_boxes(mirrored, 640), [0.6], [0]),
    ])
    boxes, scores, classes = fused
    assert len(scores) == 1
    assert abs(float(scores[0]) - 0.9) < 1e-6
    assert classes.tolist() == [0]
    assert np.allclose(boxes[0], box[0], atol=1e-4)


def test_fusion_averages_boxes_weighted_by_score():
    a = np.array([[0.0, 0.0, 10.0, 10.0]], np.float32)
    b = np.array([[2.0, 0.0, 12.0, 10.0]], np.float32)
    boxes, scores, _ = vop_tta.fuse_views([_views(a, [0.9], [3]), _views(b, [0.3], [3])])
    assert len(scores) == 1
    expected_x1 = (0.0 * 0.9 + 2.0 * 0.3) / 1.2
    assert abs(float(boxes[0][0]) - expected_x1) < 1e-4


def test_fusion_keeps_separate_objects_and_classes_apart():
    a = np.array([[0.0, 0.0, 10.0, 10.0]], np.float32)
    far = np.array([[300.0, 300.0, 320.0, 320.0]], np.float32)
    boxes, scores, classes = vop_tta.fuse_views([
        _views(a, [0.9], [1]),
        _views(far, [0.8], [1]),
        _views(a, [0.7], [2]),
    ])
    assert len(scores) == 3
    assert sorted(classes.tolist()) == [1, 1, 2]


def test_gate_uses_each_class_own_threshold():
    boxes = np.zeros((3, 4), np.float32)
    scores = np.array([0.44, 0.44, 0.44], np.float32)
    # class 0 -> 0.454, class 2 -> 0.412 per the shipped table
    classes = np.array([0, 2, 0], np.int32)
    _, kept_scores, kept_classes = vop_tta.gate(boxes, scores, classes)
    assert kept_classes.tolist() == [2]
    assert len(kept_scores) == 1


def test_gate_falls_back_to_a_global_threshold_when_asked():
    boxes = np.zeros((2, 4), np.float32)
    scores = np.array([0.5, 0.3], np.float32)
    classes = np.array([2, 2], np.int32)
    _, kept, _ = vop_tta.gate(boxes, scores, classes, 0.4)
    assert kept.tolist() == [0.5]


def test_shipped_table_covers_the_frozen_vocabulary():
    assert len(THRESHOLDS) == 220
    assert all(0.25 <= t <= 0.75 for t in THRESHOLDS)
    assert 0.25 <= DEFAULT_THRESHOLD <= 0.75


class _Counter:
    def __init__(self, rows):
        self.rows = np.asarray(rows, np.float32)
        self.calls = 0


def _decode_via_rows(outputs, meta, conf):
    rows = np.asarray(outputs[0])[0]
    keep = rows[:, 4] >= conf
    return rows[keep, :4], rows[keep, 4], rows[keep, 5].astype(np.int32)


def test_detect_with_fusion_runs_one_forward_for_one_view():
    fake = _Counter([[10.0, 10.0, 30.0, 30.0, 0.9, 0]])

    def infer(frame):
        fake.calls += 1
        return [fake.rows.reshape(1, -1, 6)], None

    boxes, scores, _ = vop_tta.detect_with_fusion(
        infer, _decode_via_rows, np.zeros((20, 40, 3), np.uint8),
        confidence=0.5, tta_views=1, use_class_thresholds=False)
    assert fake.calls == 1
    assert len(scores) == 1


def test_detect_with_fusion_runs_two_forwards_and_refuses_an_empty_result():
    """A mirrored view that returns the same centred box must not invent a
    second detection: the shared box is one object."""
    fake = _Counter([[10.0, 10.0, 30.0, 30.0, 0.9, 0]])

    def infer(frame):
        fake.calls += 1
        return [fake.rows.reshape(1, -1, 6)], None

    boxes, scores, _ = vop_tta.detect_with_fusion(
        infer, _decode_via_rows, np.zeros((20, 40, 3), np.uint8),
        confidence=0.5, tta_views=2, use_class_thresholds=False)
    assert fake.calls == 2
    assert len(scores) == 1


def test_consensus_midpoints_a_match_and_keeps_the_max_score():
    identity = np.array([[0.0, 0.0, 10.0, 10.0]], np.float32)
    mirrored = np.array([[1.0, 0.0, 11.0, 10.0]], np.float32)
    boxes, scores, classes = vop_tta.fuse_consensus(
        [_views(identity, [0.5], [1]), _views(mirrored, [0.9], [1])], 100, 100)
    assert classes.tolist() == [1]
    assert abs(float(scores[0]) - 0.9) < 1e-6
    assert np.allclose(boxes[0], [0.5, 0.0, 10.5, 10.0], atol=1e-6)


def test_consensus_never_adds_a_flip_only_detection():
    empty = np.zeros((0, 4), np.float32)
    mirrored = np.array([[50.0, 50.0, 60.0, 60.0]], np.float32)
    boxes, scores, classes = vop_tta.fuse_consensus(
        [_views(empty, [], []), _views(mirrored, [0.9], [2])], 100, 100)
    assert len(scores) == 0
    assert boxes.shape == (0, 4)


def test_gate_score_delta_tightens_the_per_class_table():
    thr = vop_tta.class_threshold(0)
    boxes = np.array([[0.0, 0.0, 1.0, 1.0]] * 2, np.float32)
    scores = np.array([thr + 0.02, thr + 0.06], np.float32)
    classes = np.array([0, 0], np.int32)
    _, kept, _ = vop_tta.gate(boxes, scores, classes, score_delta=0.05)
    assert len(kept) == 1
    assert abs(float(kept[0]) - (thr + 0.06)) < 1e-6


def test_dedupe_uses_060_while_the_consensus_match_stays_at_070():
    """The id<->flip rematch and duplicate suppression are separate decisions:
    a pair at IoU 0.65 must not seed a consensus midpoint, yet it must be
    collapsed by the post-fusion dedupe (it would score as one FP + one FN)."""
    assert abs(vop_tta.CONSENSUS_IOU - 0.70) < 1e-12
    assert abs(vop_tta.DEDUPE_IOU - 0.60) < 1e-12
    a = np.array([[0.0, 0.0, 10.0, 10.0]], np.float32)
    b = np.array([[0.0, 0.0, 10.0, 6.5]], np.float32)   # IoU vs a == 0.65
    boxes, scores, classes = vop_tta.fuse_consensus(
        [_views(a, [0.9], [1]), _views(b, [0.8], [1])], 100, 100)
    assert len(scores) == 1
    assert np.allclose(boxes[0], a[0], atol=1e-6)
    boxes = np.concatenate([a, b])
    boxes, scores, classes = vop_tta._dedupe_same_class(
        boxes, np.array([0.9, 0.8], np.float32), np.array([1, 1], np.int32))
    assert len(scores) == 1
    assert abs(float(scores[0]) - 0.9) < 1e-6
