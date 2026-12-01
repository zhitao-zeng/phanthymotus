"""Detection retries reuse the head and return source-image geometry."""
from types import SimpleNamespace

import numpy as np

from plugins import face_runtime as runtime
from plugins.face_runtime import DetectedFace, FaceAnalyzer
from plugins.face_service import FaceService


def analyzer():
    value = object.__new__(FaceAnalyzer)
    value._cv2 = SimpleNamespace(
        resize=lambda image, size: np.zeros((size[1], size[0], 3), np.uint8),
        copyMakeBorder=lambda image, top, bottom, left, right, *_args, **_kwargs: np.pad(
            image, ((top, bottom), (left, right), (0, 0)), constant_values=127),
        BORDER_CONSTANT=0,
    )
    value._det_size = (640, 640)
    value._det_thresh = 0.15
    value._nms_thresh = 0.4
    value._empty_retry_threshold = 0.10
    value._empty_retry_padding = 0.10
    value._det_input = 'input'
    value._det_outputs = ['out']
    calls = []

    def run(*args):
        calls.append(args)
        return [np.array([len(calls)])]

    value._det = SimpleNamespace(run=run)
    return value, calls


def empty():
    return np.zeros((0, 4)), np.zeros((0, 5, 2)), np.zeros(0)


def one(score=0.9):
    return (np.array([[10, 20, 110, 80]], np.float32),
            np.array([[[30, 35], [85, 35], [55, 45], [35, 60], [80, 60]]], np.float32),
            np.array([score], np.float32))


def test_existing_detection_does_not_trigger_another_decode(monkeypatch):
    model, calls = analyzer()
    thresholds = []
    def decode(_outputs, _h, _w, _scale, threshold, _nms):
        thresholds.append(threshold)
        return one()
    monkeypatch.setattr(runtime.scrfd_decode, 'decode', decode)
    result = model.detect(np.zeros((100, 200, 3), np.uint8))
    assert len(calls) == 1 and thresholds == [0.15]
    assert not result[0].recovered


def test_weak_detection_reuses_the_original_network_output(monkeypatch):
    model, calls = analyzer()
    def decode(_outputs, _h, _w, _scale, threshold, _nms):
        return empty() if threshold > 0.12 else one(0.12)
    monkeypatch.setattr(runtime.scrfd_decode, 'decode', decode)
    result = model.detect(np.zeros((100, 200, 3), np.uint8))
    assert len(calls) == 1
    assert result[0].recovered
    assert model.detection_floor(result[0], 0.15) == 0.10


def test_padding_maps_box_and_landmarks_back_once(monkeypatch):
    model, calls = analyzer()
    def decode(outputs, *_args):
        return empty() if outputs[0][0] == 1 else one()
    monkeypatch.setattr(runtime.scrfd_decode, 'decode', decode)
    result = model.detect(np.zeros((100, 200, 3), np.uint8))
    assert len(calls) == 2
    assert result[0].bbox == (0.0, 10.0, 100.0, 70.0)
    np.testing.assert_array_equal(result[0].kps, one()[1][0]-10)
    assert result[0].recovered


def test_no_face_retry_is_bounded(monkeypatch):
    model, calls = analyzer()
    monkeypatch.setattr(runtime.scrfd_decode, 'decode', lambda *_: empty())
    assert model.detect(np.zeros((100, 200, 3), np.uint8)) == []
    assert len(calls) == 2


def test_registration_flip_does_not_change_query_embeddings():
    model, _calls = analyzer()
    face = DetectedFace((0, 0, 100, 100), 0.12, np.zeros((5, 2)),
                        blur=100, recovered=True)
    image = np.zeros((112, 112, 3), np.uint8)
    image[:, :56] = 255
    face.aligned = image
    model.decode_image = lambda *_args, **_kwargs: image
    model.detect = lambda *_args, **_kwargs: [face]
    model.prepare = lambda *_args: face
    vectors = [np.array([1., 0.], np.float32), np.array([0., 1.], np.float32)]
    calls = []
    def embed(crop):
        calls.append(crop.copy())
        return vectors[0] if crop[0, 0, 0] else vectors[1]
    model.embed = embed
    service = object.__new__(FaceService)
    service._analyzer = model
    service._max_side = 2048
    service._max_pixels = 60000000
    service._registration_flip_tta = True
    query = service.recognise(b'jpeg', det_thresh=0.15)
    np.testing.assert_allclose(query['faces'][0]['embedding'], [1, 0])
    assert len(calls) == 1 and query['faces'][0]['usable']
    enrolled = service.recognise(b'jpeg', det_thresh=0.15, embed_all=True)
    np.testing.assert_allclose(enrolled['faces'][0]['embedding'], np.array([1, 1])/np.sqrt(2))
    assert len(calls) == 3
