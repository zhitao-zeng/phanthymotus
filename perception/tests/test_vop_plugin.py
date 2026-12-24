"""
tests/test_vop_plugin.py — vop lifecycle, model-name aliasing, and the
frozen-vocabulary rejection paths (host-side, no GPU).

ROS stubs come from vision_stubs (installed by conftest before collection).
Run: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest perception/tests -q
"""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest

from vision_stubs import (  # noqa: F401
    _FakeCompressedImage,
    _FakeExecutor,
    _FakeNode,
    _wait_until,
    frame_bytes,
)

import plugins.vop as vop_plugin  # noqa: E402
from plugins.vision_runtime import LetterboxMeta  # noqa: E402


class _FakeModel:
    """Stands in for VisionEngineSession: infer(frame) -> (outputs, meta)."""

    def __init__(self, rows=()):
        self.calls = 0
        # (1, N, 6) of [x1, y1, x2, y2, score, class], the NMS-free head layout.
        self._output = np.array(list(rows), dtype=np.float32).reshape(1, -1, 6)

    @property
    def input_size(self):
        return (640, 640)

    def infer(self, frame):
        self.calls += 1
        h, w = frame.shape[:2]
        # Identity letterbox keeps the coordinate assertions readable.
        return [self._output], LetterboxMeta(1.0, 0, 0, w, h)


def _plugin(cfg=None, model=None):
    executor = _FakeExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin(cfg or {}, "testns", executor)
    if model is not None:
        plugin._model = model
    plugin._vocabulary = ["person", "door", "forklift"]
    return plugin, executor


# ── model name aliasing ──────────────────────────────────────────────────────

@pytest.mark.parametrize("configured,expected", [
    ("yolov8s-worldv2", "yoloe-26s-seg"),
    ("yolov8s-worldv2.pt", "yoloe-26s-seg"),
    ("yolov8s-world", "yoloe-26s-seg"),
    ("yoloe-26s", "yoloe-26s-seg"),
    ("yoloe-26s-seg", "yoloe-26s-seg"),
    ("", "yoloe-26s-seg"),
])
def test_legacy_model_names_still_resolve(configured, expected):
    """A card saved before the model switch must not become state: error."""
    assert vop_plugin.canonical_model_name(configured) == expected


def test_explicit_engine_path_keeps_its_suffix():
    """An explicit engine path is a dev-box escape hatch, not an alias miss.

    The suffix has to survive: `_resolve_engine` only takes the configured-file
    branch while the name still ends in `.engine`, so stripping it here made
    every such config quietly load the pinned bundle instead.
    """
    assert vop_plugin.canonical_model_name("/models/custom.engine") == "/models/custom.engine"


# ── frozen vocabulary ────────────────────────────────────────────────────────

def test_set_classes_is_refused_with_the_vocabulary_named():
    plugin, _ = _plugin()
    with pytest.raises(ValueError) as excinfo:
        plugin.dispatch("vop", {"action": "set_classes", "classes": ["zebra crossing"]})
    message = str(excinfo.value)
    assert "zebra crossing" in message          # what was asked for
    assert "frozen" in message                  # why it failed
    assert "person" in message                  # what it can do instead


def test_config_with_classes_is_refused_wholesale():
    """Half-applying a config is the silent failure this guards against."""
    plugin, _ = _plugin()
    with pytest.raises(ValueError):
        plugin.dispatch("vop", {"action": "config", "classes": ["forklift"], "fps": 9})
    # fps must NOT have been applied — the call was rejected, not partially done.
    assert plugin._fps == 5


def test_config_without_classes_still_works():
    plugin, _ = _plugin()
    result = plugin.dispatch("vop", {"action": "config", "fps": 9, "confidence": 0.7})
    assert result["status"] == "configured"
    assert plugin._fps == 9
    assert plugin._confidence == 0.7


def test_yaml_configured_classes_surface_in_info():
    """Config that cannot be honoured has to be visible, not swallowed."""
    plugin, _ = _plugin(cfg={"classes": ["forklift", "pallet"]})
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["ignored_config_classes"] == ["forklift", "pallet"]
    assert "frozen" in info["warning"]
    assert info["vocabulary_frozen"] is True


def test_info_reports_the_engine_vocabulary():
    plugin, _ = _plugin()
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["total_classes"] == 3
    assert info["classes"] == ["person", "door", "forklift"]
    assert info["classes_loaded"] is True
    assert "warning" not in info          # nothing was rejected in this one


def test_info_before_the_vocabulary_is_known_does_not_claim_zero():
    """A freshly deployed robot must not show a vop card reading "0 classes".

    The engine loads lazily on first start, so until then the list is unknown —
    which is not the same as empty, and an operator reads 0 as "detects
    nothing" and files a bug.
    """
    plugin, _ = _plugin()
    plugin._vocabulary = []
    info = plugin.dispatch("vop", {"action": "info"})
    assert info["total_classes"] is None
    assert info["classes_loaded"] is False


def test_rejection_message_does_not_say_zero_classes():
    plugin, _ = _plugin()
    plugin._vocabulary = []
    message = plugin._frozen_vocab_error(["forklift"])
    assert "0 classes" not in message
    assert "not loaded yet" in message


# ── vocab.json reading ───────────────────────────────────────────────────────

def test_vocab_json_is_read_from_the_bundle(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"classes": ["a", "b"]}), encoding="utf-8")
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(str(path)) == ["a", "b"]


def test_vocab_json_accepts_a_bare_list(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps(["a", "b"]), encoding="utf-8")
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(str(path)) == ["a", "b"]


@pytest.mark.parametrize("content", ["not json at all", json.dumps({"nope": 1})])
def test_unreadable_vocab_is_not_fatal(tmp_path, content):
    """The engine still detects what it detects; only the labels are lost."""
    path = tmp_path / "vocab.json"
    path.write_text(content, encoding="utf-8")
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(str(path)) == []


def test_missing_vocab_is_not_fatal():
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab(None) == []
    assert vop_plugin.VideoObjectPerceptionPlugin._read_vocab("/nope/vocab.json") == []


# ── lifecycle / concurrency ──────────────────────────────────────────────────

def test_start_then_stop_retires_the_node():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 1
    node = executor.nodes[0]

    plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})
    assert executor.nodes == []
    # destroy_node(), not just remove_node() — otherwise the publisher and the
    # ROS node name leak and the next start trips "already registered".
    assert node.destroyed is True
    assert plugin._nodes == {}


def test_concurrent_starts_create_exactly_one_node():
    """Two HTTP threads racing on start must not orphan a live node."""
    plugin, executor = _plugin(model=_FakeModel())
    barrier = threading.Barrier(8)

    def _start():
        barrier.wait()
        plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})

    threads = [threading.Thread(target=_start) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert len(executor.nodes) == 1
    assert len(plugin._nodes) == 1


def test_stop_all_retires_every_instance():
    plugin, executor = _plugin(model=_FakeModel())
    for topic in ("/cam/a", "/cam/b", "/cam/c"):
        plugin.dispatch("vop", {"action": "start", "input_topic": topic})
    assert len(executor.nodes) == 3

    result = plugin.dispatch("vop", {"action": "stop"})
    assert sorted(result["stopped_instances"]) == ["/cam/a", "/cam/b", "/cam/c"]
    assert executor.nodes == []


def test_stop_of_an_unknown_instance_is_idle_not_an_error():
    plugin, _ = _plugin(model=_FakeModel())
    assert plugin.dispatch("vop", {"action": "stop", "instance_id": "/nope"}) == {"state": "idle"}


def test_repeated_start_stop_cycles_leave_nothing_behind():
    """The canvas really does config→start→stop→start within seconds."""
    plugin, executor = _plugin(model=_FakeModel())
    for _ in range(10):
        plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
        plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})
    assert executor.nodes == []
    assert plugin._nodes == {}


# ── detection output ─────────────────────────────────────────────────────────

def _node_with(plugin, executor):
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    return executor.nodes[0]


def test_objects_are_published_with_center_relative_coordinates():
    # 200x100 frame, box centered at (150, 25) → x_norm=+0.5, y_norm=-0.5
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)

    boxes = np.array([[100.0, 0.0, 200.0, 50.0]], dtype=np.float32)
    objects = node._extract_objects(boxes, np.array([0.9]), np.array([0]), (100, 200, 3))
    # `bbox` rides along because publish_bbox defaults to on. No colour: this
    # path is given a bare shape tuple rather than pixels.
    assert objects == [{"name": "person", "position": [0.5, -0.5],
                        "confidence": 0.9, "bbox": [100.0, 0.0, 200.0, 50.0]}]


def test_bbox_can_be_switched_off():
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    node._publish_bbox = False

    boxes = np.array([[100.0, 0.0, 200.0, 50.0]], dtype=np.float32)
    objects = node._extract_objects(boxes, np.array([0.9]), np.array([0]), (100, 200, 3))
    assert objects == [{"name": "person", "position": [0.5, -0.5], "confidence": 0.9}]


def test_the_streamed_bbox_matches_the_one_shot_bbox():
    """The two paths must not disagree about where the object is.

    They compute the box from the same decode and round it the same way; this
    pins that, because a consumer that samples a depth map by box has no way to
    notice a half-pixel divergence and every way to be quietly wrong about it.
    """
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    boxes = np.array([[100.4, 0.0, 200.6, 50.0]], dtype=np.float32)
    streamed = node._extract_objects(boxes, np.array([0.9]), np.array([0]), (100, 200, 3))
    assert streamed[0]["bbox"] == [round(float(v), 1) for v in (100.4, 0.0, 200.6, 50.0)]


def test_publish_settings_are_reported_by_info():
    """An operator has to be able to see which level a card is actually on —
    a trimmed payload and a broken detector look identical from downstream."""
    plugin, executor = _plugin(model=_FakeModel())
    _node_with(plugin, executor)
    info = plugin.dispatch("vop", {"action": "info"})
    instance = next(iter(info["instances"].values()))
    assert instance["publish_bbox"] is True
    assert instance["publish_color"] == "name"


def test_class_ids_resolve_through_the_frozen_vocabulary():
    plugin, executor = _plugin(model=_FakeModel())   # vocab: person, door, forklift
    node = _node_with(plugin, executor)
    assert node._class_name(1) == "door"
    assert node._class_name(2) == "forklift"


def test_an_unresolvable_class_id_stays_numeric():
    """Better a useless label than a confidently wrong one."""
    plugin, executor = _plugin(model=_FakeModel())
    node = _node_with(plugin, executor)
    assert node._class_name(99) == "99"


def test_the_full_frame_path_publishes_decoded_objects():
    """End to end through infer → decode_detections → publish."""
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    )
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    # The whole object, not a subset: `publish_bbox` and `publish_color`
    # default to on, so bbox/colour/brightness are part of the streamed
    # contract. Asserting only the three original keys let them be added
    # without anything pinning their shape.
    assert payload["objects"] == [
        {"name": "door", "position": [0.5, -0.5], "confidence": 0.9,
         "bbox": [100.0, 0.0, 200.0, 50.0],
         "color": "black gray neutral", "brightness": 0.0}
    ]


def test_low_confidence_detections_are_dropped():
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[10.0, 10.0, 20.0, 20.0, 0.05, 0]])
    )
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    assert json.loads(pub.messages[0])["objects"] == []


# ── discoverability ──────────────────────────────────────────────────────────

def test_description_names_the_vocabulary_once_it_is_known():
    """The dashboard renders `description` and drops the rest of info.

    canvas.js keeps only `topic_out` from an info payload, so the `classes`
    list never reaches the card. Removing the `classes` config field took away
    the last thing the UI showed about what vop detects — the description is
    the one channel left.
    """
    plugin, _ = _plugin()          # vocabulary: person, door, forklift
    description = plugin.get_tools()[0]["description"]
    assert "3 classes" in description
    assert "person" in description
    assert "cannot be changed at runtime" in description


def test_description_falls_back_before_the_vocabulary_arrives():
    plugin, _ = _plugin()
    plugin._vocabulary = []
    assert plugin.get_tools() is vop_plugin.TOOLS


def test_get_tools_does_not_mutate_the_module_level_TOOLS():
    """A per-call rewrite must not leave the shared dict edited."""
    original = vop_plugin.TOOLS[0]["description"]
    plugin, _ = _plugin()
    plugin.get_tools()
    assert vop_plugin.TOOLS[0]["description"] == original


# ── one-shot recognition ─────────────────────────────────────────────────────

def _photo_plugin(tmp_path, rows=(), **cfg):
    """A plugin whose image roots are tmp_path and whose engine is already up."""
    base = {"image_roots": [str(tmp_path)], "max_image_bytes": 1 << 20}
    base.update(cfg)
    plugin, executor = _plugin(cfg=base, model=_FakeModel(rows=rows))
    return plugin, executor


def _write_frame(tmp_path, name="scene.jpg", marker=frame_bytes(200, 100)):
    path = tmp_path / name
    path.write_bytes(marker)
    return str(path)


def test_recognize_by_photo_reports_objects_without_any_instance(tmp_path):
    """The point of the action: answer about a picture with no camera running."""
    plugin, executor = _photo_plugin(
        tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]])
    result = plugin.dispatch("vop", {
        "action": "recognize_by_photo", "image_path": _write_frame(tmp_path)})

    assert executor.nodes == []          # nothing was started
    assert result["ok"] is True
    assert result["count"] == 1
    obj = result["objects"][0]
    assert obj["name"] == "door"         # vocab index 1
    assert obj["position"] == [0.5, -0.5]
    assert obj["confidence"] == 0.9
    # The caller cannot see the frame, so the pixel box is the only way back
    # to where in the image this was.
    assert obj["bbox"] == [100.0, 0.0, 200.0, 50.0]
    assert result["image_size"] == [200, 100]


def test_recognize_by_photo_honours_a_per_call_confidence(tmp_path):
    plugin, _ = _photo_plugin(tmp_path, rows=[[10.0, 10.0, 20.0, 20.0, 0.4, 0]])
    photo = _write_frame(tmp_path)

    loose = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                    "image_path": photo, "confidence": 0.2})
    strict = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": photo, "confidence": 0.8})
    assert loose["count"] == 1
    assert strict["count"] == 0
    assert strict["confidence_threshold"] == 0.8


def test_recognize_by_photo_falls_back_to_the_card_confidence(tmp_path):
    plugin, _ = _photo_plugin(tmp_path, rows=[], confidence=0.55)
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["confidence_threshold"] == 0.55


def test_recognize_by_photo_refuses_a_path_outside_the_roots(tmp_path):
    plugin, _ = _photo_plugin(tmp_path)
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": "/etc/passwd"})
    assert result["ok"] is False
    assert result["reason"] == "bad_input"
    # Must name vop's own action, not "the _by_url action".
    assert "recognize_by_url" in result["detail"]


def test_recognize_by_photo_on_an_undecodable_file(tmp_path):
    plugin, _ = _photo_plugin(tmp_path)
    path = _write_frame(tmp_path, "junk.jpg", b"this is not an image")
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": path})
    assert result["ok"] is False
    assert "decode" in result["detail"]


def test_recognize_by_url_shares_the_photo_path(tmp_path, monkeypatch):
    import plugins.image_input as image_input
    monkeypatch.setattr(image_input, "fetch_url", lambda url, max_bytes: frame_bytes(200, 100))
    plugin, _ = _photo_plugin(tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]])
    result = plugin.dispatch("vop", {"action": "recognize_by_url",
                                     "url": "https://example.com/a.jpg"})
    assert result["ok"] is True
    assert result["source"] == "https://example.com/a.jpg"
    assert result["objects"][0]["name"] == "person"


# ── list_recognizable_objects ────────────────────────────────────────────────

def test_list_recognizable_objects_returns_the_frozen_vocabulary():
    plugin, _ = _plugin()
    result = plugin.dispatch("vop", {"action": "list_recognizable_objects"})
    assert result["ok"] is True
    assert result["count"] == 3
    assert result["objects"] == ["person", "door", "forklift"]
    assert result["frozen"] is True
    # The note is the actionable half: an agent that reads "not listed here
    # will never be detected" stops rephrasing and reports the limit.
    assert "cannot be changed at runtime" in result["note"]


def test_list_recognizable_objects_needs_no_engine():
    """It answers from the prefetched vocab.json, not from a loaded engine."""
    plugin, executor = _plugin()      # no model installed
    assert plugin._model is None
    assert plugin.dispatch("vop", {"action": "list_recognizable_objects"})["ok"] is True
    assert executor.nodes == []


def test_list_recognizable_objects_says_so_when_it_does_not_know_yet():
    plugin, _ = _plugin()
    plugin._vocabulary = []
    result = plugin.dispatch("vop", {"action": "list_recognizable_objects"})
    assert result["ok"] is False
    assert result["reason"] == "vocabulary_unavailable"


def test_the_new_actions_are_advertised_with_their_params():
    schema = vop_plugin.TOOLS[0]["inputSchema"]
    actions = set(schema["properties"]["action"]["enum"])
    assert {"recognize_by_photo", "recognize_by_url",
            "list_recognizable_objects"} <= actions
    params = schema["x-action-params"]
    assert params["recognize_by_photo"]["params"] == ["image_path", "confidence"]
    assert params["recognize_by_url"]["params"] == ["url", "confidence"]
    # The card renders a file picker only for format=file + uploadTo=mcp.
    image_path = schema["properties"]["image_path"]
    assert image_path["format"] == "file"
    assert image_path["uploadTo"] == "mcp"


def test_start_without_a_topic_comes_up_on_demand():
    """A card with no camera still starts, as tts's does.

    It loads the engine and owns a publisher; it just has nothing to subscribe
    to. Before this it raised, so a photo-only card could never show `running`.
    """
    plugin, executor = _plugin(model=_FakeModel())
    result = plugin.dispatch("vop", {"action": "start"})

    assert result["state"] == "running"
    assert result["mode"] == "on_demand"
    assert result["input"] == ""
    assert result["output"] == vop_plugin.DEFAULT_OUTPUT_TOPIC
    assert len(executor.nodes) == 1
    # No topic means no subscription and no frame worker to feed.
    assert executor.nodes[0].subscriptions == []


def test_start_with_a_topic_still_subscribes():
    plugin, executor = _plugin(model=_FakeModel())
    result = plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert result["mode"] == "stream"
    assert result["output"] == "/cam/rgb/objects"
    assert len(executor.nodes[0].subscriptions) == 1


def test_the_topic_less_instance_is_keyed_apart_from_a_stream_one():
    plugin, executor = _plugin(model=_FakeModel())
    plugin.dispatch("vop", {"action": "start"})
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert len(executor.nodes) == 2
    assert set(plugin._nodes) == {"_default", "/cam/rgb"}


def test_a_one_shot_result_is_echoed_onto_a_running_cards_topic(tmp_path):
    """The reason a topic-less card is startable: the canvas shows flow."""
    plugin, executor = _photo_plugin(
        tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]])
    plugin.dispatch("vop", {"action": "start"})
    node = executor.nodes[0]

    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    # Asserted on the bus, not on a field in the reply: where the echo went is
    # plumbing, not an answer, so it is no longer reported back.
    assert "published_to" not in result
    published = json.loads(node.publishers[0].messages[-1])
    assert published["objects"] == result["objects"]
    assert node.publishers[0].topic == vop_plugin.DEFAULT_OUTPUT_TOPIC


def test_a_one_shot_result_without_any_running_card_publishes_nothing(tmp_path):
    plugin, executor = _photo_plugin(tmp_path, rows=[[1.0, 1.0, 2.0, 2.0, 0.9, 0]])
    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["ok"] is True
    # Checked on the executor, not by the absence of a reply field — that
    # field is gone now, so asserting on it would pass vacuously.
    assert executor.nodes == []


def test_the_loading_reply_names_the_right_output_topic():
    """It built "None/objects" — the topic was derived inline from a None."""
    executor = _FakeExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", executor)
    plugin._vocabulary = ["person"]
    result = plugin.dispatch("vop", {"action": "start"})   # engine not loaded
    assert result["state"] == "loading"
    assert result["output"] == vop_plugin.DEFAULT_OUTPUT_TOPIC
    assert result["input"] == ""


@pytest.mark.parametrize("topic,expected", [
    ("/cam/rgb", "/cam/rgb/objects"),
    ("", "/perception/vop"),
    (None, "/perception/vop"),
])
def test_output_topic_derivation_is_one_function(topic, expected):
    assert vop_plugin.output_topic_for(topic) == expected


def test_retire_leaves_the_executor_before_destroying_anything():
    """Order matters: destroying a handle the executor still holds kills spin.

    rclpy raises `InvalidHandle: cannot use Destroyable because destruction was
    requested` from the executor's own thread, which took down every
    subscription in the process — ASR, OCR and vop — while the MCP server kept
    answering, so the service looked healthy and simply stopped perceiving.
    """
    order = []

    class _RecordingExecutor(_FakeExecutor):
        def remove_node(self, node):
            order.append("remove_node")
            super().remove_node(node)

    executor = _RecordingExecutor()
    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", executor)
    plugin._vocabulary = ["person", "door", "forklift"]
    plugin._model = _FakeModel()
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})

    node = executor.nodes[0]
    original_destroy = node.destroy_node
    def _tracking_destroy():
        order.append("destroy_node")
        original_destroy()
    node.destroy_node = _tracking_destroy
    node.destroy_subscription = lambda sub: order.append("destroy_subscription")

    plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})

    assert "destroy_subscription" not in order, (
        "stop() must not destroy the subscription — destroy_node does it after "
        "the node has left the executor"
    )
    assert order == ["remove_node", "destroy_node"]


# ── payload fields ───────────────────────────────────────────────────────────

def test_published_payload_carries_count_and_latency():
    """Mirrors plugins/face.py: a consumer should not have to len() the list,
    and latency is the number an operator actually watches."""
    plugin, executor = _plugin(
        model=_FakeModel(rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 1]]))
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 1
    assert payload["count"] == len(payload["objects"])
    assert isinstance(payload["latency_ms"], int)
    assert payload["latency_ms"] >= 0
    # `timestamp` keeps its name — face calls it `ts`, but renaming vop's would
    # break every existing reader of {topic}/objects.
    assert "timestamp" in payload


def test_an_empty_detection_still_reports_count_zero():
    plugin, executor = _plugin(model=_FakeModel(rows=[]))
    plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    node = executor.nodes[0]
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))

    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 0
    assert payload["objects"] == []
    assert "latency_ms" in payload


def test_the_one_shot_reply_reports_the_same_two_numbers(tmp_path):
    """The MCP reply and {topic}/objects must not disagree about a frame."""
    plugin, executor = _photo_plugin(
        tmp_path, rows=[[100.0, 0.0, 200.0, 50.0, 0.9, 0]])
    plugin.dispatch("vop", {"action": "start"})
    node = executor.nodes[0]

    result = plugin.dispatch("vop", {"action": "recognize_by_photo",
                                     "image_path": _write_frame(tmp_path)})
    assert result["count"] == 1
    assert isinstance(result["latency_ms"], int)

    published = json.loads(node.publishers[0].messages[-1])
    assert published["count"] == result["count"]
    assert "latency_ms" in published


# ── e864 threshold & serial ONNX->TRT cache tests ────────────────────────────

def test_default_confidence_is_023_everywhere():
    """Config YAML, tool configSchema, and plugin fallback must all default to 0.23."""
    import pathlib
    import yaml

    schema_default = vop_plugin.TOOLS[0]["configSchema"]["properties"]["confidence"]["default"]
    assert schema_default == pytest.approx(0.23)

    plugin, _ = _plugin(cfg={})
    assert plugin._confidence == pytest.approx(0.23)

    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["plugins"]["vop"]["confidence"] == pytest.approx(0.23)


def test_confidence_threshold_applies_before_rounding(tmp_path):
    """Score 0.229 must be dropped at conf=0.23 even though round(0.229, 2) == 0.23."""
    rows = [
        [10.0, 10.0, 40.0, 40.0, 0.229, 0],
        [50.0, 10.0, 80.0, 40.0, 0.230, 1],
        [90.0, 10.0, 120.0, 40.0, 0.231, 2],
    ]
    plugin, executor = _photo_plugin(tmp_path, rows=rows)
    assert plugin._confidence == pytest.approx(0.23)

    # One-shot path
    res = plugin.dispatch("vop", {
        "action": "recognize_by_photo", "image_path": _write_frame(tmp_path)
    })
    assert res["ok"] is True
    assert res["count"] == 2
    assert [o["name"] for o in res["objects"]] == ["door", "forklift"]
    assert [o["confidence"] for o in res["objects"]] == [0.23, 0.23]

    # Stream path
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))
    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 2
    assert [o["name"] for o in payload["objects"]] == ["door", "forklift"]


def test_serial_shared_cache_leader_builds_once_and_followers_reuse(tmp_path, monkeypatch):
    """Multi-container launch sharing /dev/shm must download & build ONNX exactly once,
    reuse the verified engine on followers, and serialize VisionEngineSession loading."""
    import hashlib
    import time
    from utils import model_downloader as md
    from utils import tensorrt_runtime as trt_rt
    from utils import trt_onnx_builder as builder_mod

    onnx_bytes = b"fake-e864-onnx-payload-bytes"
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    vocab_bytes = json.dumps(["person", "door", "forklift"]).encode("utf-8")
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    fake_engine_bytes = b"serialized-trt-10.4-engine-payload"
    fake_engine_sha = hashlib.sha256(fake_engine_bytes).hexdigest()

    fake_bundles = {
        "jp61": {
            "base_url": "http://172.28.4.81:34567/test/bundle",
            "files": {
                "detector.onnx": {"size": len(onnx_bytes), "sha256": onnx_sha},
                "vocab.json": {"size": len(vocab_bytes), "sha256": vocab_sha},
            },
        }
    }

    shared_cache = tmp_path / "shm_cache"
    monkeypatch.setattr(md, "VOP_MODEL_BUNDLES", fake_bundles)
    monkeypatch.setattr(md, "select_bundle_family", lambda bundles, family=None: "jp61")
    monkeypatch.setattr(md, "require_models_subpath", lambda path: str(path))
    monkeypatch.setattr(trt_rt, "tensorrt_version", lambda: "10.4.0.26")
    monkeypatch.setenv("VOP_TRT_CACHE_DIR", str(shared_cache))

    download_calls = []
    build_calls = []
    active_deser = 0
    max_concurrent_deser = 0
    deser_lock = threading.Lock()
    deser_paths = []

    def fake_ensure_vop_model(model_dir, family=None, progress_cb=None):
        download_calls.append(model_dir)
        os.makedirs(model_dir, exist_ok=True)
        onnx_p = os.path.join(model_dir, "detector.onnx")
        vocab_p = os.path.join(model_dir, "vocab.json")
        with open(onnx_p, "wb") as f:
            f.write(onnx_bytes)
        with open(vocab_p, "wb") as f:
            f.write(vocab_bytes)
        return {"detector.onnx": onnx_p, "vocab.json": vocab_p}

    def fake_run_builder(onnx_path, engine_path, expected_sha):
        build_calls.append((onnx_path, engine_path, expected_sha))
        assert expected_sha == onnx_sha
        time.sleep(0.05)  # widen race window for followers
        os.makedirs(os.path.dirname(engine_path), exist_ok=True)
        with open(engine_path, "wb") as f:
            f.write(fake_engine_bytes)
        policy = builder_mod.resolve_build_policy(fp16=True)
        digest = builder_mod.compute_build_policy_digest(
            onnx_sha, "10.4.0.26", **policy
        )
        meta = {
            "onnx_sha256": onnx_sha,
            "onnx_bytes": len(onnx_bytes),
            "trt_version": "10.4.0.26",
            "engine_sha256": fake_engine_sha,
            "engine_bytes": len(fake_engine_bytes),
            "fp16": True,
            "policy_digest": digest,
        }
        with open(builder_mod.meta_path_for(engine_path), "w", encoding="utf-8") as f:
            json.dump(meta, f)

    class _FakeSession:
        def __init__(self, path):
            nonlocal active_deser, max_concurrent_deser
            with deser_lock:
                active_deser += 1
                max_concurrent_deser = max(max_concurrent_deser, active_deser)
                deser_paths.append(path)
            try:
                time.sleep(0.03)
                assert open(path, "rb").read() == fake_engine_bytes
            finally:
                with deser_lock:
                    active_deser -= 1

        @property
        def input_size(self):
            return (768, 768)

        def class_names(self):
            return []

    monkeypatch.setattr(md, "ensure_vop_model", fake_ensure_vop_model)
    monkeypatch.setattr(
        vop_plugin.VideoObjectPerceptionPlugin, "_run_trt_onnx_builder",
        staticmethod(fake_run_builder),
    )

    import os
    n_containers = 4
    barrier = threading.Barrier(n_containers)
    results = []
    errors = []

    shared_local = str(tmp_path / "models_vop")
    monkeypatch.setenv("VOP_MODEL_DIR", shared_local)

    def _concurrent_worker(_idx):
        try:
            plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
            barrier.wait()
            sess, vocab, prov = plugin._load_engine_session(_FakeSession)
            results.append((sess, vocab, prov))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_concurrent_worker, args=(i,)) for i in range(n_containers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors, f"worker errors: {errors}"
    assert len(results) == n_containers
    # Each container independently instantiated its own runtime session (no shared proxy).
    assert len({id(sess) for sess, _, _ in results}) == n_containers
    assert len(download_calls) == 1, f"expected 1 ONNX download, got {len(download_calls)}"
    assert len(build_calls) == 1, f"expected 1 TRT build, got {len(build_calls)}"
    assert max_concurrent_deser == 1, f"deserialization was not serialized (max={max_concurrent_deser})"
    assert not os.path.exists(os.path.join(shared_local, "detector.onnx")), "temporary ONNX was not cleaned up"
    # Zero redundant engine copies into container-local model_dir.
    assert not [f for f in os.listdir(shared_local) if f.endswith(".engine")]
    for _sess, vocab, prov in results:
        assert vocab == ["person", "door", "forklift"]
        assert prov["onnx_sha256"] == onnx_sha
        assert prov["engine_sha256"] == fake_engine_sha
        assert os.path.dirname(prov["engine_path"]) == str(shared_cache)

    # Now simulate a separate follower container with a fresh local model_dir
    # joining after the leader already populated shared cache: direct load, ZERO local copy.
    follower_dir = str(tmp_path / "follower_container_models")
    monkeypatch.setenv("VOP_MODEL_DIR", follower_dir)
    follower = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _sess, vocab, prov = follower._load_engine_session(_FakeSession)
    assert len(download_calls) == 1  # still 1 — follower skipped ONNX download
    assert len(build_calls) == 1     # still 1 — follower skipped TRT build
    assert vocab == ["person", "door", "forklift"]
    assert os.path.dirname(prov["engine_path"]) == str(shared_cache)
    assert open(prov["engine_path"], "rb").read() == fake_engine_bytes
    assert not [f for f in os.listdir(follower_dir) if f.endswith(".engine")]


# ── P0-1: per-frame BGR/JPEG reference release ───────────────────────────────

def test_inference_worker_releases_frame_and_jpeg_immediately_after_frame(monkeypatch):
    """After processing a frame and returning to queue.get(), the worker must
    hold zero strong references to the decoded BGR frame or incoming JPEG buffer."""
    import gc
    import weakref

    class _TrackableArray(np.ndarray):
        pass

    class _TrackableBytes(bytearray):
        """Python 3.10+ C-buffer compatible object that also supports weakref."""
        pass

    decoded_refs = []

    import cv2
    real_imdecode = cv2.imdecode

    def _tracking_imdecode(buf, flags):
        arr = real_imdecode(buf, flags)
        if arr is None:
            return None
        tracked = arr.view(_TrackableArray)
        decoded_refs.append(weakref.ref(tracked))
        return tracked

    monkeypatch.setattr(cv2, "imdecode", _tracking_imdecode)

    plugin, executor = _plugin(
        model=_FakeModel(rows=[[10.0, 10.0, 50.0, 50.0, 0.9, 0]])
    )
    node = _node_with(plugin, executor)
    pub = node.publishers[0]

    jpeg_obj = _TrackableBytes(frame_bytes(200, 100))
    jpeg_ref = weakref.ref(jpeg_obj)
    node._image_cb(_FakeCompressedImage(jpeg_obj))
    del jpeg_obj

    assert _wait_until(lambda: len(pub.messages) == 1)
    # Give worker a brief moment to loop back to queue.get(timeout=1.0)
    assert _wait_until(lambda: (gc.collect(), decoded_refs and decoded_refs[0]() is None and jpeg_ref() is None)[1])

    plugin.dispatch("vop", {"action": "stop", "instance_id": "/cam/rgb"})


# ── P0-3 & P1-2: /dev/shm 10-loader cleanup, late restart, non-shm retention,
#    isolated fallback, policy-keyed invalidation, and prebuilt lock ─────────

def _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir):
    import hashlib
    import os
    from utils import model_downloader as md
    from utils import tensorrt_runtime as trt_rt
    from utils import trt_onnx_builder as builder_mod

    onnx_bytes = b"fake-e864-onnx-for-shm-tests"
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
    vocab_bytes = json.dumps(["person", "chair"]).encode("utf-8")
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    engine_bytes = b"serialized-trt-engine-payload-xyz"
    engine_sha = hashlib.sha256(engine_bytes).hexdigest()

    fake_bundles = {
        "jp61": {
            "base_url": "http://172.28.4.81:34567/test/bundle",
            "files": {
                "detector.onnx": {"size": len(onnx_bytes), "sha256": onnx_sha},
                "vocab.json": {"size": len(vocab_bytes), "sha256": vocab_sha},
            },
        }
    }
    monkeypatch.setattr(md, "VOP_MODEL_BUNDLES", fake_bundles)
    monkeypatch.setattr(md, "select_bundle_family", lambda bundles, family=None: "jp61")
    monkeypatch.setattr(md, "require_models_subpath", lambda path: str(path))
    monkeypatch.setattr(trt_rt, "tensorrt_version", lambda: "10.4.0.26")
    if cache_dir is not None:
        monkeypatch.setenv("VOP_TRT_CACHE_DIR", str(cache_dir))
    else:
        monkeypatch.delenv("VOP_TRT_CACHE_DIR", raising=False)

    state = {"downloads": 0, "builds": 0, "desers": 0}

    def fake_ensure_vop_model(model_dir, family=None, progress_cb=None):
        state["downloads"] += 1
        os.makedirs(model_dir, exist_ok=True)
        onnx_p = os.path.join(model_dir, "detector.onnx")
        vocab_p = os.path.join(model_dir, "vocab.json")
        with open(onnx_p, "wb") as f:
            f.write(onnx_bytes)
        with open(vocab_p, "wb") as f:
            f.write(vocab_bytes)
        return {"detector.onnx": onnx_p, "vocab.json": vocab_p}

    def fake_run_builder(onnx_path, engine_path, expected_sha):
        state["builds"] += 1
        os.makedirs(os.path.dirname(engine_path), exist_ok=True)
        with open(engine_path, "wb") as f:
            f.write(engine_bytes)
        policy = builder_mod.resolve_build_policy(fp16=True)
        digest = builder_mod.compute_build_policy_digest(
            onnx_sha, "10.4.0.26", **policy
        )
        meta = {
            "onnx_sha256": onnx_sha,
            "onnx_bytes": len(onnx_bytes),
            "trt_version": "10.4.0.26",
            "engine_sha256": engine_sha,
            "engine_bytes": len(engine_bytes),
            "fp16": True,
            "policy_digest": digest,
        }
        with open(builder_mod.meta_path_for(engine_path), "w", encoding="utf-8") as f:
            json.dump(meta, f)

    class _FakeSession:
        def __init__(self, path):
            state["desers"] += 1
            self.path = path
            assert open(path, "rb").read() == engine_bytes

        @property
        def input_size(self):
            return (768, 768)

        def class_names(self):
            return []

    monkeypatch.setattr(md, "ensure_vop_model", fake_ensure_vop_model)
    monkeypatch.setattr(
        vop_plugin.VideoObjectPerceptionPlugin, "_run_trt_onnx_builder",
        staticmethod(fake_run_builder),
    )
    return state, _FakeSession, builder_mod


def test_shm_cache_auto_cleans_after_10_loaders_and_late_restart_rebuilds(tmp_path, monkeypatch):
    """After 10 unique loaders deserialize from /dev/shm, .engine/.meta.json/.loaders.json
    are unlinked while build.lock remains; an 11th late-restarting container cleanly rebuilds."""
    import os
    import shutil
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_shm_")
    try:
        state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")

        sessions = []
        engine_path = None
        for idx in range(10):
            local_dir = str(tmp_path / f"container_{idx}")
            monkeypatch.setenv("VOP_MODEL_DIR", local_dir)
            plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
            sess, vocab, prov = plugin._load_engine_session(fake_session_cls)
            sessions.append(sess)
            engine_path = prov["engine_path"]
            assert vocab == ["person", "chair"]
            assert not [f for f in os.listdir(local_dir) if f.endswith(".engine")]
            if idx < 9:
                assert prov["shm_cleaned"] is False
                assert os.path.isfile(engine_path)
                assert os.path.isfile(builder_mod.meta_path_for(engine_path))
                assert os.path.isfile(plugin._loaders_path_for(engine_path))
            else:
                assert prov["shm_cleaned"] is True

        # 10 independent sessions loaded from 1 build, then /dev/shm cache freed.
        assert state["downloads"] == 1
        assert state["builds"] == 1
        assert state["desers"] == 10
        assert len({id(s) for s in sessions}) == 10
        assert not os.path.exists(engine_path)
        assert not os.path.exists(builder_mod.meta_path_for(engine_path))
        assert not os.path.exists(vop_plugin.VideoObjectPerceptionPlugin._loaders_path_for(engine_path))
        assert os.path.isfile(os.path.join(shm_dir, "build.lock"))

        # Late/restarting 11th container sees cache miss and cleanly rebuilds.
        restart_dir = str(tmp_path / "container_restart")
        monkeypatch.setenv("VOP_MODEL_DIR", restart_dir)
        late_plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _sess, _vocab, prov = late_plugin._load_engine_session(fake_session_cls)
        assert state["downloads"] == 2
        assert state["builds"] == 2
        assert state["desers"] == 11
        assert prov["shm_cleaned"] is False
        assert os.path.isfile(engine_path)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_shm_cleanup_disabled_with_zero_and_never_deletes_disk_cache(tmp_path, monkeypatch):
    """VOP_TRT_SHM_CLEANUP_AFTER=0 disables /dev/shm deletion, and non-/dev/shm
    disk paths are NEVER auto-deleted regardless of loader count."""
    import os
    import shutil
    import tempfile

    # 1) Non-/dev/shm disk cache path: NEVER auto-deleted even with cleanup_after=2.
    disk_cache = tmp_path / "persistent_disk_cache"
    state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, disk_cache)
    monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "2")
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m_disk"))
    for _ in range(3):
        plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _sess, _vocab, prov = plugin._load_engine_session(fake_session_cls)
        assert prov["shm_cleaned"] is False
    assert state["builds"] == 1
    assert os.path.isfile(prov["engine_path"])
    assert os.path.isfile(builder_mod.meta_path_for(prov["engine_path"]))

    # 2) /dev/shm with VOP_TRT_SHM_CLEANUP_AFTER=0: also retained.
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_noclean_")
        try:
            state2, fake_session_cls2, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
            monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "0")
            monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m_shm_keep"))
            for _ in range(3):
                plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
                _sess, _vocab, prov2 = plugin._load_engine_session(fake_session_cls2)
                assert prov2["shm_cleaned"] is False
            assert state2["builds"] == 1
            assert os.path.isfile(prov2["engine_path"])
        finally:
            shutil.rmtree(shm_dir, ignore_errors=True)


def test_isolated_container_without_writable_shm_falls_back_to_local_model_dir(tmp_path, monkeypatch):
    """Without --ipc=host or writable /dev/shm, a single container cleanly falls
    back to its local model_dir and never auto-deletes it."""
    import os

    local_dir = str(tmp_path / "isolated_local_models")
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, None)
    monkeypatch.setenv("VOP_MODEL_DIR", local_dir)
    monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "1")
    # Point cache dir to an unwritable/invalid path to simulate unavailable /dev/shm
    monkeypatch.setenv("VOP_TRT_CACHE_DIR", "/proc/nonexistent_shm_dir")

    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _sess, vocab, prov = plugin._load_engine_session(fake_session_cls)
    assert vocab == ["person", "chair"]
    assert state["builds"] == 1
    assert os.path.dirname(prov["engine_path"]) == local_dir
    assert prov["shm_cleaned"] is False
    assert os.path.isfile(prov["engine_path"])


def test_policy_change_invalidates_cache_and_uses_distinct_policy_key(tmp_path, monkeypatch):
    """Changing VOP_TRT_OPT_LEVEL or VOP_TRT_WORKSPACE_MB must produce a new
    policy-keyed engine filename and rebuild instead of reusing an old engine."""
    cache_dir = tmp_path / "policy_cache"
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m_pol"))

    monkeypatch.setenv("VOP_TRT_OPT_LEVEL", "1")
    monkeypatch.setenv("VOP_TRT_WORKSPACE_MB", "384")
    p1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _, _, prov1 = p1._load_engine_session(fake_session_cls)
    assert state["builds"] == 1

    # Same policy -> cache hit
    p2 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _, _, prov2 = p2._load_engine_session(fake_session_cls)
    assert state["builds"] == 1
    assert prov2["policy_digest"] == prov1["policy_digest"]
    assert prov2["engine_path"] == prov1["engine_path"]

    # Changed opt_level -> distinct policy digest & engine filename, clean rebuild
    monkeypatch.setenv("VOP_TRT_OPT_LEVEL", "2")
    p3 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _, _, prov3 = p3._load_engine_session(fake_session_cls)
    assert state["builds"] == 2
    assert prov3["policy_digest"] != prov1["policy_digest"]
    assert prov3["engine_path"] != prov1["engine_path"]
    assert prov3["policy_digest"] in prov3["engine_path"]


def test_prebuilt_engine_path_serializes_deserialization_without_requiring_shm(tmp_path, monkeypatch):
    """Prebuilt .engine bundles (e.g. JP5.11 or future prebuilt JP6.1) must
    serialize deserialization across concurrent containers with ZERO /dev/shm
    dependency, using VOP_TRT_LOAD_LOCK_DIR when provided."""
    import os
    import time
    from utils import model_downloader as md

    engine_file = tmp_path / "yoloe-26s-seg.engine"
    engine_file.write_bytes(b"prebuilt-trt-engine-bytes")
    vocab_file = tmp_path / "vocab.json"
    vocab_file.write_text(json.dumps(["person", "door"]), encoding="utf-8")

    fake_bundles = {
        "jp511": {
            "base_url": "http://example.invalid/prebuilt",
            "files": {
                "yoloe-26s-seg.engine": {"size": 25, "sha256": "0" * 64},
                "vocab.json": {"size": 18, "sha256": "1" * 64},
            },
        }
    }
    monkeypatch.setattr(md, "VOP_MODEL_BUNDLES", fake_bundles)
    monkeypatch.setattr(md, "select_bundle_family", lambda bundles, family=None: "jp511")
    monkeypatch.setattr(
        md,
        "ensure_vop_model",
        lambda model_dir, progress_cb=None: {
            "yoloe-26s-seg.engine": str(engine_file),
            "vocab.json": str(vocab_file),
        },
    )
    lock_dir = tmp_path / "prebuilt_lock_dir"
    monkeypatch.setenv("VOP_TRT_LOAD_LOCK_DIR", str(lock_dir))

    active = 0
    max_active = 0
    lock = threading.Lock()
    sessions = []

    class _FakePrebuiltSession:
        def __init__(self, path):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.04)
                assert path == str(engine_file)
            finally:
                with lock:
                    active -= 1

    n_containers = 4
    barrier = threading.Barrier(n_containers)
    errors = []

    def _worker():
        try:
            plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
            barrier.wait()
            sess, vocab, prov = plugin._load_engine_session(_FakePrebuiltSession)
            assert vocab == ["person", "door"]
            assert prov["engine_path"] == str(engine_file)
            with lock:
                sessions.append(sess)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(n_containers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert not errors, f"worker errors: {errors}"
    assert len(sessions) == n_containers
    assert len({id(s) for s in sessions}) == n_containers
    assert max_active == 1, f"prebuilt deserialization was not serialized (max={max_active})"
    assert os.path.isfile(str(engine_file))  # never auto-deleted
    assert os.path.isfile(str(lock_dir / "vop_trt_prebuilt_load.lock"))


def test_prebuilt_engine_never_touches_dev_shm_and_handles_readonly_model_dir(tmp_path, monkeypatch):
    """Without VOP_TRT_LOAD_LOCK_DIR, prebuilt lock uses writable model_dir and
    falls back to tempfile.gettempdir() when model_dir is read-only — never /dev/shm."""
    import os
    import tempfile

    monkeypatch.delenv("VOP_TRT_LOAD_LOCK_DIR", raising=False)
    monkeypatch.delenv("VOP_TRT_CACHE_DIR", raising=False)

    # 1) Writable model_dir -> lock stays inside model_dir, never /dev/shm.
    writable_dir = tmp_path / "writable_models"
    writable_dir.mkdir()
    writable_engine = writable_dir / "model.engine"
    writable_engine.write_bytes(b"prebuilt")
    lock1 = vop_plugin.VideoObjectPerceptionPlugin._resolve_prebuilt_load_lock_path(str(writable_engine))
    assert not lock1.startswith("/dev/shm")
    assert os.path.dirname(lock1) == str(writable_dir)

    # 2) Read-only model_dir -> falls back to tempfile.gettempdir() cleanly!
    ro_dir = tmp_path / "readonly_models"
    ro_dir.mkdir()
    ro_engine = ro_dir / "model.engine"
    ro_engine.write_bytes(b"prebuilt")
    os.chmod(ro_dir, 0o555)
    try:
        if os.geteuid() == 0:
            # Root bypasses 0o555 DAC bits; simulate EACCES on ro_dir open instead.
            real_open = open

            def _ro_open(path, *args, **kwargs):
                if str(path).startswith(str(ro_dir)):
                    raise PermissionError("read-only model_dir")
                return real_open(path, *args, **kwargs)

            monkeypatch.setattr("builtins.open", _ro_open)

        lock2 = vop_plugin.VideoObjectPerceptionPlugin._resolve_prebuilt_load_lock_path(str(ro_engine))
        assert not lock2.startswith("/dev/shm")
        assert os.path.dirname(lock2) == os.path.realpath(tempfile.gettempdir()) or os.path.dirname(lock2) == tempfile.gettempdir()

        # Full deserialize path succeeds cleanly against read-only model_dir.
        plugin = vop_plugin.VideoObjectPerceptionPlugin(
            {"model": str(ro_engine)}, "testns", _FakeExecutor()
        )
        loaded = []
        sess, _vocab, prov = plugin._load_engine_session(lambda p: (loaded.append(p), p)[1])
        assert sess == str(ro_engine)
        assert prov["engine_path"] == str(ro_engine)
    finally:
        os.chmod(ro_dir, 0o755)


def test_small_dev_shm_capacity_falls_back_to_local_model_dir(tmp_path, monkeypatch):
    """A private/small /dev/shm (e.g. 64 MiB default Docker shm) passes a 1-byte
    write probe but fails os.statvfs free-space check and must fall back to model_dir."""
    import os
    import types

    small_shm = tmp_path / "small_shm"
    local_dir = str(tmp_path / "local_model_dir")
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, small_shm)
    monkeypatch.setenv("VOP_MODEL_DIR", local_dir)
    monkeypatch.delenv("VOP_TRT_CACHE_MIN_FREE_MB", raising=False)
    monkeypatch.delenv("VOP_TRT_CACHE_MIN_FREE_BYTES", raising=False)

    real_statvfs = os.statvfs

    def _fake_statvfs(path):
        if os.path.abspath(str(path)).startswith(os.path.abspath(str(small_shm))):
            # Simulate 64 MiB free (< 256 MiB threshold)
            return types.SimpleNamespace(f_bavail=16384, f_frsize=4096)
        return real_statvfs(path)

    monkeypatch.setattr(os, "statvfs", _fake_statvfs)

    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _sess, vocab, prov = plugin._load_engine_session(fake_session_cls)
    assert vocab == ["person", "chair"]
    assert state["builds"] == 1
    assert os.path.dirname(prov["engine_path"]) == local_dir
    assert prov["shm_cleaned"] is False
    assert os.path.isfile(prov["engine_path"])


def test_enospc_during_cache_build_falls_back_to_local_model_dir(tmp_path, monkeypatch):
    """If the selected shared cache hits ENOSPC mid-build/write, clean up partial
    files in the cache dir and transparently rebuild + load inside local model_dir."""
    import errno
    import os

    shared_cache = tmp_path / "full_shm_cache"
    local_dir = str(tmp_path / "fallback_local_models")
    state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shared_cache)
    monkeypatch.setenv("VOP_MODEL_DIR", local_dir)

    orig_builder = vop_plugin.VideoObjectPerceptionPlugin._run_trt_onnx_builder
    attempts = []

    def _enospc_on_shared(onnx_path, engine_path, expected_sha):
        attempts.append(engine_path)
        if os.path.abspath(engine_path).startswith(os.path.abspath(str(shared_cache))):
            os.makedirs(os.path.dirname(engine_path), exist_ok=True)
            with open(engine_path, "wb") as f:
                f.write(b"partial-truncated")
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_builder(onnx_path, engine_path, expected_sha)

    monkeypatch.setattr(
        vop_plugin.VideoObjectPerceptionPlugin, "_run_trt_onnx_builder",
        staticmethod(_enospc_on_shared),
    )

    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _sess, vocab, prov = plugin._load_engine_session(fake_session_cls)
    assert vocab == ["person", "chair"]
    assert len(attempts) == 2
    assert os.path.dirname(attempts[0]) == str(shared_cache)
    assert os.path.dirname(attempts[1]) == local_dir
    assert os.path.dirname(prov["engine_path"]) == local_dir
    assert not os.path.exists(attempts[0])  # partial file in shared_cache cleaned up
    assert os.path.isfile(prov["engine_path"])


def test_stale_dead_pids_and_pid1_without_batch_id_do_not_prematurely_delete_shm(tmp_path, monkeypatch):
    """Job A leaving 9 dead PIDs in .loaders.json must NOT trigger deletion when
    Job B container #1 loads; only 10 live Job B loaders trigger cleanup. Also
    pid==1 without VOP_TRT_BATCH_ID skips auto-cleanup to prevent cross-job deletion."""
    import os
    import shutil
    import tempfile
    import time

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_stale_")
    try:
        state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.delenv("VOP_TRT_BATCH_ID", raising=False)
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m_stale"))

        # 1) Leader builds engine (container #1 of Job A -> we'll inject 9 dead Job A PIDs)
        p_init = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _, _, prov0 = p_init._load_engine_session(fake_session_cls)
        engine_path = prov0["engine_path"]
        engine_sha = prov0["engine_sha256"]
        loaders_path = vop_plugin.VideoObjectPerceptionPlugin._loaders_path_for(engine_path)

        # Simulate Job A leaving 9 exited PIDs (dead processes) + 1 expired entry
        dead_pids = [999900 + i for i in range(9)]
        real_kill = os.kill

        def _fake_kill(pid, sig):
            if pid in dead_pids:
                raise ProcessLookupError(f"dead pid {pid}")
            return real_kill(pid, sig)

        monkeypatch.setattr(os, "kill", _fake_kill)
        now = time.time()
        stale_records = [
            {"loader_id": f"jobA-{i}", "pid": pid, "created_at": now, "batch_id": ""}
            for i, pid in enumerate(dead_pids)
        ] + [
            {"loader_id": "expired-old", "pid": os.getpid(), "created_at": now - 7200, "batch_id": ""}
        ]
        with open(loaders_path, "w", encoding="utf-8") as handle:
            json.dump({"engine_sha256": engine_sha, "loaders": stale_records}, handle)

        # Failed deserialization must NOT be counted
        class _FailingSession:
            def __init__(self, _path):
                raise RuntimeError("simulated CUDA deser error")

        p_fail = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        with pytest.raises(RuntimeError, match="simulated CUDA deser error"):
            p_fail._load_engine_session(_FailingSession)
        assert os.path.isfile(engine_path)

        # 2) Job B runs 10 containers: container #1 must prune dead/expired records
        #    and NOT prematurely delete; only container #10 cleans up /dev/shm!
        for idx in range(10):
            p_b = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
            _, _, prov_b = p_b._load_engine_session(fake_session_cls)
            if idx < 9:
                assert prov_b["shm_cleaned"] is False
                assert os.path.isfile(engine_path)
            else:
                assert prov_b["shm_cleaned"] is True
                assert not os.path.exists(engine_path)
        assert state["builds"] == 1

        # 3) pid == 1 without VOP_TRT_BATCH_ID must NOT auto-delete even after 10 loads
        monkeypatch.setattr(os, "getpid", lambda: 1)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "2")
        for _ in range(3):
            p_pid1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
            _, _, prov_p1 = p_pid1._load_engine_session(fake_session_cls)
            assert prov_p1["shm_cleaned"] is False
        assert os.path.isfile(engine_path)

        # 4) pid == 1 WITH VOP_TRT_BATCH_ID scopes cleanly and cleans up at threshold
        monkeypatch.setenv("VOP_TRT_BATCH_ID", "batch-20261224-b")
        p_b1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _, _, pr1 = p_b1._load_engine_session(fake_session_cls)
        assert pr1["shm_cleaned"] is False
        p_b2 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _, _, pr2 = p_b2._load_engine_session(fake_session_cls)
        assert pr2["shm_cleaned"] is True
        assert not os.path.exists(engine_path)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_shm_bookkeeping_io_error_does_not_fail_loaded_session(tmp_path, monkeypatch):
    """Any I/O error writing .loaders.json or unlinking cache files must log a
    warning and still return the successfully deserialized session."""
    import os
    import shutil
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_ioerr_")
    try:
        _state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m_ioerr"))

        # Inject write failure into _atomic_write_json during bookkeeping
        monkeypatch.setattr(
            builder_mod,
            "_atomic_write_json",
            lambda _p, _d: (_ for _ in ()).throw(OSError("simulated shm write failure")),
        )
        p1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        sess1, vocab1, prov1 = p1._load_engine_session(fake_session_cls)
        assert sess1 is not None
        assert vocab1 == ["person", "chair"]
        assert prov1["shm_cleaned"] is False

        # Inject unlink failure when threshold=1 is reached -> shm_cleaned must be False
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "1")
        monkeypatch.setattr(
            vop_plugin.VideoObjectPerceptionPlugin,
            "_unlink_quiet",
            staticmethod(lambda _p: False),
        )
        p2 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        sess2, _vocab2, prov2 = p2._load_engine_session(fake_session_cls)
        assert sess2 is not None
        assert prov2["shm_cleaned"] is False
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_cv2_set_num_threads_defaults_to_1_and_respects_env_override_threadsafe(monkeypatch):
    import time
    import types

    calls = []
    call_lock = threading.Lock()

    def _recording_set_threads(n):
        time.sleep(0.02)  # widen race window for concurrent callers
        with call_lock:
            calls.append(n)

    fake_cv2 = types.SimpleNamespace(setNumThreads=_recording_set_threads)

    monkeypatch.delenv("VOP_CV2_NUM_THREADS", raising=False)
    barrier = threading.Barrier(8)
    results = []

    def _worker():
        barrier.wait()
        results.append(vop_plugin._configure_cv2_threads(fake_cv2))

    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert results == [1] * 8
    assert calls == [1], f"expected single thread-safe cv2.setNumThreads(1) call, got {calls}"

    monkeypatch.setenv("VOP_CV2_NUM_THREADS", "2")
    assert vop_plugin._configure_cv2_threads(fake_cv2) == 2
    assert calls == [1, 2]
