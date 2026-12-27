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


# ── 461c threshold & serial ONNX->TRT cache tests ────────────────────────────

def test_default_confidence_is_043_everywhere():
    """Config YAML, tool configSchema, and plugin fallback must all default to 0.43."""
    import pathlib
    import yaml

    schema_default = vop_plugin.TOOLS[0]["configSchema"]["properties"]["confidence"]["default"]
    assert schema_default == pytest.approx(0.43)

    plugin, _ = _plugin(cfg={})
    assert plugin._confidence == pytest.approx(0.43)

    cfg_path = pathlib.Path(__file__).resolve().parents[1] / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["plugins"]["vop"]["confidence"] == pytest.approx(0.43)


def test_confidence_threshold_applies_before_rounding(tmp_path):
    """Score 0.429 must be dropped at conf=0.43; 0.43 and 0.431 are kept."""
    rows = [
        [10.0, 10.0, 40.0, 40.0, 0.429, 0],
        [50.0, 10.0, 80.0, 40.0, 0.43, 1],
        [90.0, 10.0, 120.0, 40.0, 0.431, 2],
    ]
    plugin, executor = _photo_plugin(tmp_path, rows=rows)
    assert plugin._confidence == pytest.approx(0.43)

    # One-shot path
    res = plugin.dispatch("vop", {
        "action": "recognize_by_photo", "image_path": _write_frame(tmp_path)
    })
    assert res["ok"] is True
    assert res["count"] == 2
    assert [o["name"] for o in res["objects"]] == ["door", "forklift"]
    assert [o["confidence"] for o in res["objects"]] == [0.43, 0.43]

    # Stream path
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(200, 100)))
    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[0])
    assert payload["count"] == 2
    assert [o["name"] for o in payload["objects"]] == ["door", "forklift"]


def test_output0_150_rows_no_outer_nms_and_461c_lighter_builder_cli(tmp_path, monkeypatch):
    """Verify [1, 150, 6] output decoding applies zero outer NMS (overlapping
    same-class boxes above 0.43 are both preserved) and _run_trt_onnx_builder
    forwards 461c-lighter's exact TRT 10.4.0 flags (--fp16 --no-tf32
    --workspace-mb 384 --opt-level 1 --fp32-policy 461c-fp16-native-v1)."""
    import subprocess
    import types

    rows_150 = np.zeros((150, 6), dtype=np.float32)
    # Two heavily overlapping same-class boxes above 0.43 + one below 0.43
    rows_150[0] = [20.0, 20.0, 80.0, 80.0, 0.88, 0]
    rows_150[1] = [22.0, 22.0, 82.0, 82.0, 0.65, 0]
    rows_150[2] = [100.0, 20.0, 150.0, 80.0, 0.429, 1]
    plugin, _ = _photo_plugin(tmp_path, rows=rows_150)

    res = plugin.dispatch("vop", {
        "action": "recognize_by_photo", "image_path": _write_frame(tmp_path)
    })
    assert res["ok"] is True
    assert res["confidence_threshold"] == pytest.approx(0.43)
    assert res["count"] == 2
    assert [o["name"] for o in res["objects"]] == ["person", "person"]

    # Subprocess CLI forwarding check
    monkeypatch.delenv("VOP_TRT_OPT_LEVEL", raising=False)
    monkeypatch.delenv("VOP_TRT_WORKSPACE_MB", raising=False)
    monkeypatch.delenv("VOP_TRT_TF32", raising=False)
    monkeypatch.delenv("VOP_TRT_FP32_POLICY", raising=False)

    captured = {}

    def _fake_run(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        return types.SimpleNamespace(returncode=0, stdout="{}\n")

    monkeypatch.setattr(subprocess, "run", _fake_run)
    vop_plugin.VideoObjectPerceptionPlugin._run_trt_onnx_builder(
        "/tmp/detector.onnx", "/tmp/detector.engine", "09daf813" * 8
    )
    cmd = captured["cmd"]
    assert "--fp16" in cmd
    assert "--no-tf32" in cmd
    assert cmd[cmd.index("--workspace-mb") + 1] == "384"
    assert cmd[cmd.index("--opt-level") + 1] == "1"
    assert cmd[cmd.index("--fp32-policy") + 1] == "461c-fp16-native-v1"


def test_jetson_dockerfile_pins_glibc_mmap_thresholds_and_forbids_malloc_trim():
    """Verify Dockerfile.jetson disables glibc dynamic mmap_threshold ratcheting
    for multi-MiB cv2.imdecode buffers (without ctypes malloc_trim(0))."""
    from pathlib import Path

    perception_dir = Path(__file__).resolve().parents[1]
    dockerfile_text = (perception_dir / "Dockerfile.jetson").read_text(encoding="utf-8")
    assert "MALLOC_ARENA_MAX=2" in dockerfile_text
    assert "MALLOC_MMAP_THRESHOLD_=131072" in dockerfile_text
    assert "MALLOC_TRIM_THRESHOLD_=131072" in dockerfile_text
    assert "OMP_NUM_THREADS=1" in dockerfile_text
    assert "OPENBLAS_NUM_THREADS=1" in dockerfile_text
    assert "CUDA_MODULE_LOADING=LAZY" in dockerfile_text

    # Safety redline: ZERO ctypes malloc_trim(0) in VOP runtime or Dockerfile.
    for rel in (
        "Dockerfile.jetson",
        "plugins/vop.py",
        "plugins/vision_runtime.py",
        "utils/tensorrt_runtime.py",
        "utils/trt_onnx_builder.py",
    ):
        src = (perception_dir / rel).read_text(encoding="utf-8")
        assert "malloc_trim" not in src, f"forbidden malloc_trim found in {rel}"


def test_vop_engine_ready_log_includes_device_memory_size_plan_bytes_and_trt_knobs(
    tmp_path, monkeypatch, caplog
):
    """Engine-ready log must record device_memory_size, plan_bytes, trt_opt,
    and trt_ws cleanly both when exposed on the session and when absent on mocks."""
    import logging
    import plugins.vision_runtime as vr

    cache_dir = tmp_path / "obs_cache"
    _state, base_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "obs_models"))
    monkeypatch.delenv("VOP_TRT_OPT_LEVEL", raising=False)
    monkeypatch.delenv("VOP_TRT_WORKSPACE_MB", raising=False)

    # 1) Session exposing device_memory_size & plan_bytes
    class _RichSession(base_session_cls):
        device_memory_size = 133389312
        plan_bytes = 72224044

    monkeypatch.setattr(vr, "VisionEngineSession", _RichSession)
    p1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    with caplog.at_level(logging.INFO, logger=vop_plugin.log.name):
        p1._ensure_model()

    loaded_msgs = [r.message for r in caplog.records if "[vop] engine loaded:" in r.message]
    assert loaded_msgs
    assert "plan_bytes=72224044" in loaded_msgs[-1]
    assert "device_memory_size=133389312" in loaded_msgs[-1]
    assert "trt_opt=1" in loaded_msgs[-1]
    assert "trt_ws=384" in loaded_msgs[-1]

    # 2) Mock session without device_memory_size or plan_bytes -> logs cleanly without raising
    caplog.clear()
    monkeypatch.setattr(vr, "VisionEngineSession", base_session_cls)
    p2 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    with caplog.at_level(logging.INFO, logger=vop_plugin.log.name):
        p2._ensure_model()

    loaded_msgs2 = [r.message for r in caplog.records if "[vop] engine loaded:" in r.message]
    assert loaded_msgs2
    assert "device_memory_size=None" in loaded_msgs2[-1]
    assert "plan_bytes=" in loaded_msgs2[-1]
    assert "trt_opt=1" in loaded_msgs2[-1]
    assert "trt_ws=384" in loaded_msgs2[-1]


def test_pad_clamped_zero_area_box_dropped_in_photo_and_stream_paths(tmp_path):
    """S1 regression: on a 640x360 frame letterboxed to 768x768, raw box
    [12, 20, 40, 100, 0.9, 4] inside the top pad collapses to y1=y2=0 after
    unletterbox/clamp and must yield 0 objects in both photo and stream paths."""
    from plugins.vision_runtime import LetterboxMeta

    meta_640x360 = LetterboxMeta(scale=1.2, pad_x=0, pad_y=168, orig_w=640, orig_h=360)

    class _PadBoxSession:
        def __init__(self, rows):
            self._rows = np.asarray(rows, dtype=np.float32)[None]
            self.input_size = (768, 768)

        def class_names(self):
            return []

        def infer(self, frame):
            return [self._rows], meta_640x360

    plugin, executor = _plugin(cfg={"image_roots": [str(tmp_path)]})
    plugin._vocabulary = ["person", "door", "forklift", "chair", "box"]
    plugin._model = _PadBoxSession([[12.0, 20.0, 40.0, 100.0, 0.9, 4.0]])

    # Photo path: 0 objects emitted
    frame_path = _write_frame(tmp_path, marker=frame_bytes(640, 360))
    res = plugin.dispatch("vop", {
        "action": "recognize_by_photo",
        "image_path": frame_path,
    })
    assert res["ok"] is True
    assert res["count"] == 0
    assert res["objects"] == []

    # Stream path: 0 objects emitted
    node = _node_with(plugin, executor)
    node._image_cb(_FakeCompressedImage(frame_bytes(640, 360)))
    pub = node.publishers[0]
    assert _wait_until(lambda: bool(pub.messages))
    payload = json.loads(pub.messages[-1])
    assert payload["count"] == 0
    assert payload["objects"] == []

    # Mixed with a valid positive-area box: only the valid box survives
    plugin._model = _PadBoxSession([
        [12.0, 20.0, 40.0, 100.0, 0.9, 4.0],
        [120.0, 200.0, 360.0, 440.0, 0.88, 1.0],
    ])
    res2 = plugin.dispatch("vop", {
        "action": "recognize_by_photo",
        "image_path": frame_path,
    })
    assert res2["ok"] is True
    assert res2["count"] == 1
    assert res2["objects"][0]["name"] == "door"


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
    """Changing VOP_TRT_OPT_LEVEL, VOP_TRT_WORKSPACE_MB, or VOP_TRT_TF32 must
    produce a new policy-keyed engine filename and rebuild instead of reusing an old engine."""
    cache_dir = tmp_path / "policy_cache"
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m_pol"))

    monkeypatch.setenv("VOP_TRT_OPT_LEVEL", "0")
    monkeypatch.setenv("VOP_TRT_WORKSPACE_MB", "96")
    monkeypatch.setenv("VOP_TRT_TF32", "0")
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
    monkeypatch.setenv("VOP_TRT_OPT_LEVEL", "1")
    p3 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _, _, prov3 = p3._load_engine_session(fake_session_cls)
    assert state["builds"] == 2
    assert prov3["policy_digest"] != prov1["policy_digest"]
    assert prov3["engine_path"] != prov1["engine_path"]
    assert prov3["policy_digest"] in prov3["engine_path"]

    # Changed TF32 flag -> distinct policy digest & engine filename, clean rebuild
    monkeypatch.setenv("VOP_TRT_TF32", "1")
    p4 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    _, _, prov4 = p4._load_engine_session(fake_session_cls)
    assert state["builds"] == 3
    assert prov4["policy_digest"] not in (prov1["policy_digest"], prov3["policy_digest"])
    assert prov4["engine_path"] != prov3["engine_path"]
    assert prov4["policy_digest"] in prov4["engine_path"]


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


# ── Startup retry, download verification & 10-way lock-relay hardening ───────

def test_bg_start_retries_transient_download_errors_keeps_loading_and_cleans_temps(
    tmp_path, monkeypatch
):
    """Transient ONNX/vocab download failures on attempts 1-2 via real
    model_downloader clean their own per-attempt temp files (never deleting
    unrelated .part files), keep state='loading' (never 'error'), and converge
    to 'running'."""
    import hashlib
    import io
    import os
    from utils import model_downloader as md

    cache_dir = tmp_path / "shm_retry_dl"
    local_dir = tmp_path / "models_retry_dl"
    local_dir.mkdir(parents=True, exist_ok=True)
    # Unrelated worker temp file that must NEVER be deleted (S3).
    unrelated_part = local_dir / "other.part"
    unrelated_part.write_bytes(b"other-worker-in-progress")

    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(local_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "4")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0.02")

    # Restore real ensure_vop_model so real _fetch_pinned_file creates and cleans
    # its own unique per-attempt temp file without internal sleep(3) (S1).
    onnx_bytes = b"fake-e864-onnx-for-shm-tests"
    vocab_bytes = json.dumps(["person", "chair"]).encode("utf-8")
    real_ensure = md._ensure_vision_bundle

    def _real_ensure_vop(model_dir, family=None, progress_cb=None, *, max_attempts=3):
        return real_ensure(
            "vop", md.VOP_MODEL_BUNDLES, model_dir, family,
            progress_cb=progress_cb, max_attempts=max_attempts,
        )

    monkeypatch.setattr(md, "ensure_vop_model", _real_ensure_vop)
    dl_attempts = 0
    observed_states = []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def _flaky_open_url(url, *, timeout=120):
        nonlocal dl_attempts
        if str(url).endswith("detector.onnx"):
            dl_attempts += 1
            if dl_attempts <= 2:
                observed_states.append(plugin.dispatch("vop", {"action": "info"})["state"])
                raise OSError(f"transient network reset #{dl_attempts}")
            return _Resp(onnx_bytes)
        return _Resp(vocab_bytes)

    monkeypatch.setattr(md, "_open_url", _flaky_open_url)
    import plugins.vision_runtime as vr
    monkeypatch.setattr(vr, "VisionEngineSession", fake_session_cls)

    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    reply = plugin.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})
    assert reply["state"] == "loading"

    assert _wait_until(
        lambda: plugin.dispatch("vop", {"action": "info"})["state"] == "running",
        timeout=5.0,
    )
    assert dl_attempts == 3
    assert state["builds"] == 1
    assert state["desers"] == 1
    assert observed_states == ["loading", "loading"]
    assert plugin._model_load_error is None
    assert not [f for f in os.listdir(local_dir) if ".tmp." in f or f.endswith(".onnx")]
    assert unrelated_part.read_bytes() == b"other-worker-in-progress"
    plugin.dispatch("vop", {"action": "stop"})


def test_corrupt_sha256_download_cleaned_and_retried_in_downloader_and_vop(
    tmp_path, monkeypatch
):
    """Both model_downloader._fetch_pinned_file (per-attempt temp + atomic replace)
    and vop.py leader verification reject corrupt/SHA-256-mismatched downloads,
    unlink temp & corrupt targets, and succeed cleanly on retry."""
    import hashlib
    import io
    import os
    from utils import model_downloader as md

    # Part A: _fetch_pinned_file writes unique per-attempt tmp, verifies SHA256,
    # unlinks tmp & corrupt target on mismatch, and atomically replaces on success.
    good_bytes = b"verified-model-payload-1234567890"
    good_meta = {
        "size": len(good_bytes),
        "sha256": hashlib.sha256(good_bytes).hexdigest(),
    }
    dest = tmp_path / "pinned.onnx"
    dest.write_bytes(b"stale-corrupt-existing-file")

    monkeypatch.setattr(md.time, "sleep", lambda _s: None)
    fetch_calls = []

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def _flaky_open_url(url, *, timeout=120):
        fetch_calls.append(url)
        if len(fetch_calls) == 1:
            # Same length, wrong SHA-256
            return _FakeResp(b"X" * len(good_bytes))
        return _FakeResp(good_bytes)

    monkeypatch.setattr(md, "_open_url", _flaky_open_url)
    md._fetch_pinned_file("vop/jp61", "http://example.invalid/pinned.onnx", str(dest), good_meta)
    assert len(fetch_calls) == 2
    assert dest.read_bytes() == good_bytes
    assert not [f for f in os.listdir(tmp_path) if ".tmp." in f]

    # Part B: vop.py catches corrupt ONNX returned by ensure_vop_model, unlinks it,
    # and succeeds cleanly on the retry attempt.
    cache_dir = tmp_path / "shm_corrupt_dl"
    local_dir = tmp_path / "models_corrupt_dl"
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(local_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    orig_ensure = md.ensure_vop_model
    vop_dl_attempts = 0

    def _corrupt_once_ensure(model_dir, family=None, progress_cb=None):
        nonlocal vop_dl_attempts
        vop_dl_attempts += 1
        paths = orig_ensure(model_dir, family=family, progress_cb=progress_cb)
        if vop_dl_attempts == 1:
            with open(paths["detector.onnx"], "wb") as handle:
                handle.write(b"corrupted-onnx-bytes")
        return paths

    monkeypatch.setattr(md, "ensure_vop_model", _corrupt_once_ensure)
    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    sess, vocab, _prov = plugin._load_engine_session(fake_session_cls)
    assert sess is not None
    assert vocab == ["person", "chair"]
    assert vop_dl_attempts == 2
    assert state["builds"] == 1
    assert not os.path.exists(local_dir / "detector.onnx")


def test_leader_failure_cleans_dirty_artifacts_and_relays_lock_to_follower(
    tmp_path, monkeypatch
):
    """Leader A fails on attempt 1, cleans dirty temp/partial files, releases
    build.lock BEFORE backoff sleep; Follower B immediately acquires the same
    build.lock inode, builds & publishes the valid engine; Leader A wakes on
    attempt 2, hits B's verified cache with zero duplicate build, zero 'error'
    state, and exact loader accounting."""
    import os
    import shutil
    import tempfile
    from utils import model_downloader as md

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_relay_")
    try:
        state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0.15")

        orig_builder = vop_plugin.VideoObjectPerceptionPlugin._run_trt_onnx_builder
        leader_failed_ev = threading.Event()
        follower_built_ev = threading.Event()
        leader_entered_build = threading.Event()
        build_attempts = []
        build_lock_inodes = []

        def _relay_builder(onnx_path, engine_path, expected_sha):
            build_lock_inodes.append(os.stat(os.path.join(shm_dir, "build.lock")).st_ino)
            build_attempts.append(threading.current_thread().name)
            if len(build_attempts) == 1:
                leader_entered_build.set()
                # Simulate dirty partial engine + temp files left by failed build.
                with open(engine_path, "wb") as f:
                    f.write(b"partial-dirty-engine")
                with open(f"{engine_path}.tmp.9999", "wb") as f:
                    f.write(b"dirty-tmp")
                with open(os.path.join(shm_dir, f".{os.path.basename(engine_path)}.tmp.9999"), "wb") as f:
                    f.write(b"dirty-hidden-tmp")
                leader_failed_ev.set()
                raise RuntimeError("transient leader TRT build failure")
            # Follower B must see clean cache dir with zero dirty temp files!
            leftovers = [f for f in os.listdir(shm_dir) if ".tmp." in f or f.endswith(".engine")]
            assert leftovers == [], f"dirty files left by failed leader: {leftovers}"
            orig_builder(onnx_path, engine_path, expected_sha)
            follower_built_ev.set()

        monkeypatch.setattr(
            vop_plugin.VideoObjectPerceptionPlugin,
            "_run_trt_onnx_builder",
            staticmethod(_relay_builder),
        )
        import plugins.vision_runtime as vr
        monkeypatch.setattr(vr, "VisionEngineSession", fake_session_cls)

        dir_a = str(tmp_path / "container_a")
        dir_b = str(tmp_path / "container_b")
        monkeypatch.setenv("VOP_MODEL_DIR", dir_a)

        plugin_a = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        plugin_b = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())

        results = {}
        errors = []
        a_states = []

        def _run_a():
            try:
                plugin_a._model_loading = True
                results["a"] = plugin_a._load_engine_session(fake_session_cls)
                plugin_a._model_loading = False
            except Exception as exc:
                errors.append(("a", exc))

        def _run_b():
            try:
                assert leader_entered_build.wait(timeout=5.0)
                # Ensure B runs while A is in backoff sleep after releasing build.lock.
                results["b"] = plugin_b._load_engine_session(fake_session_cls)
            except Exception as exc:
                errors.append(("b", exc))

        ta = threading.Thread(target=_run_a, name="container_A")
        tb = threading.Thread(target=_run_b, name="container_B")
        ta.start()
        tb.start()

        assert leader_failed_ev.wait(timeout=5.0)
        # While A is retrying/backing off, info() stays 'loading', never 'error'.
        a_states.append(plugin_a.dispatch("vop", {"action": "info"})["state"])
        assert follower_built_ev.wait(timeout=5.0)

        ta.join(timeout=10.0)
        tb.join(timeout=10.0)
        assert not errors, f"relay errors: {errors}"
        assert "a" in results and "b" in results
        assert a_states == ["loading"]
        assert plugin_a._model_load_error is None
        # Exactly 1 failed leader attempt + 1 successful follower build (zero duplicate build).
        assert len(build_attempts) == 2
        assert state["builds"] == 1
        assert state["desers"] == 2
        # build.lock inode never changed!
        final_ino = os.stat(os.path.join(shm_dir, "build.lock")).st_ino
        assert set(build_lock_inodes) == {final_ino}

        engine_path = results["b"][2]["engine_path"]
        loaders_data = json.loads(
            open(plugin_a._loaders_path_for(engine_path), encoding="utf-8").read()
        )
        assert {r["loader_id"] for r in loaders_data["loaders"]} == {
            plugin_a._loader_id,
            plugin_b._loader_id,
        }
        assert not [f for f in os.listdir(shm_dir) if ".tmp." in f]
        # Container A did not delete detector.onnx on a mere cache hit (S3),
        # and container B cleaned it after verified build when unused.
        assert not [f for f in os.listdir(dir_a) if ".tmp." in f]
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_follower_transient_deserialize_failure_preserves_valid_shared_engine_and_exact_loaders(
    tmp_path, monkeypatch
):
    """When a follower hits a transient CUDA/TRT deserialize error on a verified
    healthy shared .engine, the shared .engine MUST NOT be deleted, no rebuild
    occurs, failed attempts do not increment .loaders.json, and retry succeeds
    with exact single loader accounting."""
    import os
    import shutil
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_deser_ok_")
    try:
        state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "models_deser_ok"))

        # Leader builds and loads cleanly.
        leader = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _, _, leader_prov = leader._load_engine_session(fake_session_cls)
        engine_path = leader_prov["engine_path"]
        assert state["builds"] == 1

        # Follower fails deserialize once on the valid shared engine, then succeeds.
        follower_calls = 0

        class _FlakyFollowerSession(fake_session_cls):
            def __init__(self, path):
                nonlocal follower_calls
                follower_calls += 1
                if follower_calls == 1:
                    raise RuntimeError("transient CUDA context init hiccup")
                super().__init__(path)

        follower = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        sess, vocab, prov = follower._load_engine_session(_FlakyFollowerSession)
        assert sess is not None
        assert vocab == ["person", "chair"]
        assert follower_calls == 2
        assert state["builds"] == 1, "healthy shared engine must NOT be deleted or rebuilt"
        assert os.path.isfile(engine_path)
        assert prov["shm_cleaned"] is False

        loaders_data = json.loads(
            open(follower._loaders_path_for(engine_path), encoding="utf-8").read()
        )
        loader_ids = [r["loader_id"] for r in loaders_data["loaders"]]
        assert len(loader_ids) == 2
        assert set(loader_ids) == {leader._loader_id, follower._loader_id}
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_corrupt_cached_engine_purged_under_lock_loaders_reset_and_rebuilt(
    tmp_path, monkeypatch
):
    """A corrupt cached .engine (SHA-256 mismatch) — both detected at deserialize
    and detected up-front — is purged under build.lock along with .meta.json and
    .loaders.json, then cleanly rebuilt on retry."""
    import os
    import shutil
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_corrupt_eng_")
    try:
        state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "models_corrupt_eng"))

        # Initial leader build populates cache + .loaders.json (1 entry).
        p1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _, _, prov1 = p1._load_engine_session(fake_session_cls)
        engine_path = prov1["engine_path"]
        loaders_path = p1._loaders_path_for(engine_path)
        assert os.path.isfile(loaders_path)
        assert state["builds"] == 1

        # Case A: Corruption happens right before deserialize (cache passes initial
        # check, file becomes corrupt during deserialize -> deserialize fails ->
        # re-verify catches SHA-256 mismatch -> purges corrupt engine + meta +
        # loaders under lock -> attempt 2 cleanly rebuilds!).
        corrupt_injected = {"done": False}

        class _CorruptingOnceSession(fake_session_cls):
            def __init__(self, path):
                if not corrupt_injected["done"]:
                    corrupt_injected["done"] = True
                    with open(path, "wb") as f:
                        f.write(b"corrupted-truncated-engine")
                    raise RuntimeError("TRT deserialize failed on corrupt plan")
                super().__init__(path)

        p2 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        sess2, _vocab2, prov2 = p2._load_engine_session(_CorruptingOnceSession)
        assert sess2 is not None
        assert state["builds"] == 2
        assert os.path.isfile(engine_path)
        assert os.path.isfile(builder_mod.meta_path_for(engine_path))
        # .loaders.json was reset on purge, so only p2 is recorded after rebuild!
        loaders_after = json.loads(open(loaders_path, encoding="utf-8").read())
        assert [r["loader_id"] for r in loaders_after["loaders"]] == [p2._loader_id]

        # Case B: Pre-existing corrupt .engine on disk before container arrives ->
        # purged up-front under build.lock and rebuilt cleanly on attempt 1.
        with open(engine_path, "wb") as f:
            f.write(b"X" * len(b"serialized-trt-engine-payload-xyz"))
        p3 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        sess3, _vocab3, _prov3 = p3._load_engine_session(fake_session_cls)
        assert sess3 is not None
        assert state["builds"] == 3
        loaders_final = json.loads(open(loaders_path, encoding="utf-8").read())
        assert [r["loader_id"] for r in loaders_final["loaders"]] == [p3._loader_id]
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_exhausted_retry_budget_latches_error_and_stop_cancels_backoff_promptly(
    tmp_path, monkeypatch
):
    """Exhausted retries latch self._model_load_error with attempt count, stage,
    and root-cause message; stop() during backoff cancels promptly without hanging."""
    import time
    from utils import model_downloader as md

    cache_dir = tmp_path / "shm_exhaust"
    local_dir = tmp_path / "models_exhaust"
    _state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(local_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    attempts = 0

    def _always_fail_dl(model_dir, family=None, progress_cb=None):
        nonlocal attempts
        attempts += 1
        raise OSError("persistent upstream 503 outage")

    monkeypatch.setattr(md, "ensure_vop_model", _always_fail_dl)
    import plugins.vision_runtime as vr
    monkeypatch.setattr(vr, "VisionEngineSession", fake_session_cls)

    p_err = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    assert p_err.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})["state"] == "loading"
    assert _wait_until(
        lambda: p_err.dispatch("vop", {"action": "info"})["state"] == "error",
        timeout=5.0,
    )
    assert attempts == 3
    err_info = p_err.dispatch("vop", {"action": "info"})
    assert "3/3" in err_info["desc"]
    assert "stage=download" in err_info["desc"]
    assert "persistent upstream 503 outage" in err_info["desc"]

    # Now verify stop() cancels a long (30s) backoff sleep in < 1.0s!
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "4")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "30.0")
    first_fail_ev = threading.Event()
    cancel_attempts = 0

    def _fail_and_signal(model_dir, family=None, progress_cb=None):
        nonlocal cancel_attempts
        cancel_attempts += 1
        first_fail_ev.set()
        raise OSError("transient link drop before long sleep")

    monkeypatch.setattr(md, "ensure_vop_model", _fail_and_signal)
    p_cancel = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    assert p_cancel.dispatch("vop", {"action": "start", "input_topic": "/cam/rgb"})["state"] == "loading"
    assert first_fail_ev.wait(timeout=5.0)
    # Give _bg_start a tiny moment to enter Event.wait(30.0)
    time.sleep(0.05)

    t0 = time.monotonic()
    p_cancel.dispatch("vop", {"action": "stop"})
    assert _wait_until(lambda: not p_cancel._model_loading, timeout=2.0)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"stop() took too long to cancel backoff: {elapsed:.2f}s"
    assert cancel_attempts == 1
    assert p_cancel._model_load_error is None
    assert p_cancel.dispatch("vop", {"action": "info"})["state"] == "idle"
    assert p_cancel._nodes == {}


def test_ten_way_concurrent_lock_relay_stress_with_injected_failures(
    tmp_path, monkeypatch
):
    """10 concurrent containers sharing /dev/shm with injected transient leader
    download failure + transient follower deserialize failure all converge to
    ready with 0 deadlocks, 0 dirty files, 1 build, 10 independent sessions,
    and exact 10/10 loader cleanup."""
    import os
    import shutil
    import tempfile
    from utils import model_downloader as md

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_stress10_")
    try:
        state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "4")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0.02")

        orig_ensure = md.ensure_vop_model
        inject_lock = threading.Lock()
        dl_failed_once = {"done": False}
        deser_failed_once = {"done": False}
        stress_models = tmp_path / "models_stress10"
        stress_models.mkdir(parents=True, exist_ok=True)
        # Unrelated sibling .part file must survive stress run intact (S3).
        (stress_models / "other.part").write_bytes(b"sibling-active")

        def _flaky_leader_dl(model_dir, family=None, progress_cb=None):
            with inject_lock:
                should_fail = not dl_failed_once["done"]
                if should_fail:
                    dl_failed_once["done"] = True
            if should_fail:
                raise OSError("injected leader download hiccup")
            return orig_ensure(model_dir, family=family, progress_cb=progress_cb)

        class _FlakyOnceDeserSession(fake_session_cls):
            def __init__(self, path):
                with inject_lock:
                    # Inject failure on the 3rd container deserialize (a follower).
                    should_fail = (state["desers"] >= 2) and (not deser_failed_once["done"])
                    if should_fail:
                        deser_failed_once["done"] = True
                if should_fail:
                    raise RuntimeError("injected follower transient CUDA deser hiccup")
                super().__init__(path)

        monkeypatch.setattr(md, "ensure_vop_model", _flaky_leader_dl)
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "models_stress10"))

        n_containers = 10
        barrier = threading.Barrier(n_containers)
        results = []
        errors = []
        res_lock = threading.Lock()

        def _worker(idx):
            try:
                plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
                barrier.wait()
                sess, vocab, prov = plugin._load_engine_session(_FlakyOnceDeserSession)
                with res_lock:
                    results.append((idx, sess, vocab, prov))
            except Exception as exc:
                with res_lock:
                    errors.append((idx, exc))

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_containers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

        assert not errors, f"stress worker errors: {errors}"
        assert len(results) == n_containers
        assert dl_failed_once["done"] is True
        assert deser_failed_once["done"] is True
        assert len({id(sess) for _, sess, _, _ in results}) == n_containers
        assert state["builds"] == 1
        assert state["desers"] == n_containers
        cleaned_flags = [prov["shm_cleaned"] for _, _, _, prov in results]
        assert cleaned_flags.count(True) == 1
        engine_path = results[0][3]["engine_path"]
        assert not os.path.exists(engine_path)
        assert not os.path.exists(builder_mod.meta_path_for(engine_path))
        assert not os.path.exists(vop_plugin.VideoObjectPerceptionPlugin._loaders_path_for(engine_path))
        assert os.path.isfile(os.path.join(shm_dir, "build.lock"))
        assert not [f for f in os.listdir(shm_dir) if ".tmp." in f]
        assert not [f for f in os.listdir(stress_models) if ".tmp." in f]
        assert (stress_models / "other.part").read_bytes() == b"sibling-active"
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_prebuilt_engine_retries_download_corrupt_and_deserialize_with_zero_dev_shm(
    tmp_path, monkeypatch
):
    """Prebuilt .engine path applies bounded retries across download failure,
    corrupt .engine SHA-256 mismatch (purged & re-downloaded), and transient
    deserialize failure on a verified healthy engine (preserved), while making
    ZERO /dev/shm accesses."""
    import hashlib
    import os
    from utils import model_downloader as md

    good_engine = b"verified-prebuilt-jp511-engine-bytes"
    good_vocab = json.dumps(["person", "door"]).encode("utf-8")
    fake_bundles = {
        "jp511": {
            "base_url": "http://example.invalid/prebuilt",
            "files": {
                "yoloe-26s-seg.engine": {
                    "size": len(good_engine),
                    "sha256": hashlib.sha256(good_engine).hexdigest(),
                },
                "vocab.json": {
                    "size": len(good_vocab),
                    "sha256": hashlib.sha256(good_vocab).hexdigest(),
                },
            },
        }
    }

    model_dir = tmp_path / "prebuilt_retry_models"
    lock_dir = tmp_path / "prebuilt_retry_locks"
    monkeypatch.setattr(md, "VOP_MODEL_BUNDLES", fake_bundles)
    monkeypatch.setattr(md, "select_bundle_family", lambda bundles, family=None: "jp511")
    monkeypatch.setattr(md, "require_models_subpath", lambda path: str(path))
    monkeypatch.setenv("VOP_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("VOP_TRT_LOAD_LOCK_DIR", str(lock_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "5")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    # Guarantee zero /dev/shm cache resolution on prebuilt path.
    monkeypatch.setattr(
        vop_plugin.VideoObjectPerceptionPlugin,
        "_resolve_trt_cache_dir",
        classmethod(lambda cls, *a, **k: (_ for _ in ()).throw(AssertionError("prebuilt must never use /dev/shm"))),
    )

    dl_calls = 0
    deser_calls = 0
    eng_existed_before_call = {}

    def _fake_ensure_prebuilt(mdir, progress_cb=None):
        nonlocal dl_calls
        dl_calls += 1
        os.makedirs(mdir, exist_ok=True)
        eng_p = os.path.join(mdir, "yoloe-26s-seg.engine")
        voc_p = os.path.join(mdir, "vocab.json")
        eng_existed_before_call[dl_calls] = os.path.isfile(eng_p)
        if dl_calls == 1:
            # Attempt 1: transient download failure (downloader owns its own temp file).
            raise OSError("transient prebuilt download failure")
        if dl_calls == 2:
            # Attempt 2: corrupt engine bytes (SHA256 mismatch) -> must be purged on deserialize failure
            with open(eng_p, "wb") as f:
                f.write(b"corrupt-prebuilt-bytes")
            with open(voc_p, "wb") as f:
                f.write(good_vocab)
            return {"yoloe-26s-seg.engine": eng_p, "vocab.json": voc_p}
        # Attempt 3+: valid engine bytes (must be preserved on attempt 4!)
        if not os.path.isfile(eng_p):
            with open(eng_p, "wb") as f:
                f.write(good_engine)
        with open(voc_p, "wb") as f:
            f.write(good_vocab)
        return {"yoloe-26s-seg.engine": eng_p, "vocab.json": voc_p}

    class _FlakyPrebuiltSession:
        def __init__(self, path):
            nonlocal deser_calls
            deser_calls += 1
            data = open(path, "rb").read()
            if data != good_engine:
                raise RuntimeError("corrupt prebuilt engine cannot deserialize")
            if deser_calls == 2:
                # Transient deserialize failure on a verified healthy engine:
                # engine MUST NOT be deleted!
                raise RuntimeError("transient CUDA deser hiccup on healthy prebuilt engine")
            self.path = path

    monkeypatch.setattr(md, "ensure_vop_model", _fake_ensure_prebuilt)
    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    sess, vocab, prov = plugin._load_engine_session(_FlakyPrebuiltSession)

    assert sess is not None
    assert vocab == ["person", "door"]
    assert dl_calls == 4  # called once per attempt (reused valid file on attempt 4)
    assert deser_calls == 3  # attempt 2 (corrupt), attempt 3 (healthy transient), attempt 4 (ok)
    assert eng_existed_before_call[3] is False, "corrupt prebuilt engine must be unlinked before attempt 3"
    assert eng_existed_before_call[4] is True, "healthy prebuilt engine must NOT be deleted after transient deser failure"
    assert prov["engine_path"] == str(model_dir / "yoloe-26s-seg.engine")
    assert (model_dir / "yoloe-26s-seg.engine").read_bytes() == good_engine
    assert not [f for f in os.listdir(model_dir) if ".tmp." in f]
    lock_file = vop_plugin.VideoObjectPerceptionPlugin._resolve_prebuilt_load_lock_path(prov["engine_path"])
    assert not lock_file.startswith("/dev/shm")
    assert os.path.isfile(lock_file)


# ── Follow-up review hardening tests (S1-S5, M1-M5) ──────────────────────────

def test_s1_real_downloader_never_sleeps_under_lock_and_lock_nb_succeeds_during_backoff(
    tmp_path, monkeypatch
):
    """S1: Lock-held VOP downloads pass max_attempts=1 to real model_downloader
    so inner time.sleep(3) NEVER runs under build.lock or bundle lock, and a
    concurrent peer can LOCK_NB acquire both build.lock and .vop_jp61.lock
    during VOP's outer backoff."""
    import fcntl
    import io
    import os
    from utils import model_downloader as md

    cache_dir = tmp_path / "s1_cache"
    local_dir = tmp_path / "s1_models"
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(local_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0.25")

    onnx_bytes = b"fake-e864-onnx-for-shm-tests"
    vocab_bytes = json.dumps(["person", "chair"]).encode("utf-8")

    # Use real ensure_vop_model -> ensure_verified_bundle -> _fetch_pinned_file!
    monkeypatch.setattr(
        md,
        "ensure_vop_model",
        lambda model_dir, family=None, progress_cb=None, *, max_attempts=3: md._ensure_vision_bundle(
            "vop", md.VOP_MODEL_BUNDLES, model_dir, family,
            progress_cb=progress_cb, max_attempts=max_attempts,
        ),
    )
    # Fail loudly if model_downloader ever attempts its internal sleep(3)!
    monkeypatch.setattr(
        md.time,
        "sleep",
        lambda s: (_ for _ in ()).throw(AssertionError(f"inner downloader slept {s}s under lock!")),
    )

    entered_backoff = threading.Event()
    peer_probe_done = threading.Event()
    orig_wait = vop_plugin.VideoObjectPerceptionPlugin._wait_retry_backoff

    def _probing_wait(delay_s, cancel_ev):
        entered_backoff.set()
        assert peer_probe_done.wait(timeout=5.0)
        return orig_wait(0.0, cancel_ev)

    monkeypatch.setattr(
        vop_plugin.VideoObjectPerceptionPlugin, "_wait_retry_backoff", staticmethod(_probing_wait)
    )

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    onnx_open_calls = 0

    def _flaky_open(url, *, timeout=120):
        nonlocal onnx_open_calls
        if str(url).endswith("detector.onnx"):
            onnx_open_calls += 1
            if onnx_open_calls == 1:
                raise OSError("single-attempt network hiccup")
            return _Resp(onnx_bytes)
        return _Resp(vocab_bytes)

    monkeypatch.setattr(md, "_open_url", _flaky_open)

    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    holder_err = []
    holder_res = []

    def _runner():
        try:
            holder_res.append(plugin._load_engine_session(fake_session_cls))
        except Exception as exc:
            holder_err.append(exc)

    t = threading.Thread(target=_runner)
    t.start()
    assert entered_backoff.wait(timeout=5.0)

    # While VOP is in outer backoff, BOTH build.lock and .vop_jp61.lock MUST be free!
    for lock_path in (
        os.path.join(str(cache_dir), "build.lock"),
        os.path.join(str(local_dir), ".vop_jp61.lock"),
    ):
        with open(lock_path, "a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    peer_probe_done.set()

    t.join(timeout=10.0)
    assert not holder_err, f"unexpected error: {holder_err}"
    assert len(holder_res) == 1
    assert onnx_open_calls == 2  # exactly 1 attempt per outer retry (never 3!)
    assert state["builds"] == 1


def test_s2_rejected_vop_model_dir_fails_fast_and_never_touches_existing_files(
    tmp_path, monkeypatch
):
    """S2: A VOP_MODEL_DIR outside /models is rejected before any retry or
    cleanup, leaving existing files (e.g. vocab.json) untouched."""
    from utils import model_downloader as md

    outside_dir = tmp_path / "outside_models"
    outside_dir.mkdir()
    existing_vocab = outside_dir / "vocab.json"
    existing_vocab.write_text('["keep_me"]', encoding="utf-8")

    # Test both prebuilt (jp511) and ONNX (jp61) bundle families!
    for family, files in (
        ("jp511", {"yoloe-26s-seg.engine": {"size": 10, "sha256": "a" * 64},
                   "vocab.json": {"size": 99, "sha256": "b" * 64}}),
        ("jp61", {"detector.onnx": {"size": 10, "sha256": "a" * 64},
                  "vocab.json": {"size": 99, "sha256": "b" * 64}}),
    ):
        monkeypatch.setattr(
            md, "VOP_MODEL_BUNDLES", {family: {"base_url": "http://example.invalid", "files": files}}
        )
        monkeypatch.setattr(md, "select_bundle_family", lambda bundles, fam=None, f=family: f)
        monkeypatch.setenv("VOP_MODEL_DIR", str(outside_dir))
        monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "4")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "10.0")

        plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        with pytest.raises(ValueError, match="must resolve under"):
            plugin._load_engine_session(lambda p: p)

        assert existing_vocab.read_text(encoding="utf-8") == '["keep_me"]'


def test_s3_shared_lock_preserves_healthy_vocab_unrelated_part_and_active_onnx(
    tmp_path, monkeypatch
):
    """S3:
    1. Vocab prefetch and full bundle download share the same .vop_jp61.lock and
       a failing prefetch NEVER deletes a healthy published vocab.json.
    2. Unrelated other.part files are never swept.
    3. Shared detector.onnx is NOT deleted on a cache hit and NOT unlinked while
       another builder holds LOCK_SH on .detector.onnx.use.lock."""
    import fcntl
    import hashlib
    import io
    import os
    from utils import model_downloader as md

    model_dir = tmp_path / "s3_models"
    model_dir.mkdir()
    other_part = model_dir / "other.part"
    other_part.write_bytes(b"active-peer-part")

    onnx_bytes = b"fake-e864-onnx-for-shm-tests"
    vocab_bytes = json.dumps(["person", "chair"]).encode("utf-8")
    vocab_meta = {"size": len(vocab_bytes), "sha256": hashlib.sha256(vocab_bytes).hexdigest()}
    cache_dir = tmp_path / "s3_cache"
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    # 1) Failing vocab prefetch against already-published healthy vocab.json
    #    must use unified lock .vop_jp61.lock and NEVER delete vocab.json.
    vocab_file = model_dir / "vocab.json"
    vocab_file.write_bytes(vocab_bytes)
    monkeypatch.setattr(md, "_open_url", lambda url, *, timeout=120: (_ for _ in ()).throw(OSError("net down")))
    p_prefetch = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    p_prefetch._prefetch_vocabulary()
    assert vocab_file.read_bytes() == vocab_bytes
    assert other_part.read_bytes() == b"active-peer-part"

    # Also simulate a failing download when vocab.json is published right before
    # failure under unified lock -> healthy vocab.json survives and lock is unified.
    seen_locks = []
    real_ensure_bundle = md.ensure_verified_bundle

    def _spy_bundle(name, mdir, base_url, files, progress_cb=None, *, max_attempts=3, lock_name=None):
        seen_locks.append(lock_name or name)
        return real_ensure_bundle(
            name, mdir, base_url, files,
            progress_cb=progress_cb, max_attempts=max_attempts, lock_name=lock_name,
        )

    monkeypatch.setattr(md, "ensure_verified_bundle", _spy_bundle)
    p_prefetch._prefetch_vocabulary()
    assert "vop/jp61" in seen_locks

    # 2) While another builder holds LOCK_SH on .detector.onnx.use.lock, a
    #    leader finishing its build MUST defer unlinking shared detector.onnx!
    use_lock_path = model_dir / ".detector.onnx.use.lock"
    with open(use_lock_path, "a+b") as reader_lock:
        fcntl.flock(reader_lock.fileno(), fcntl.LOCK_SH)
        try:
            leader = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
            leader._load_engine_session(fake_session_cls)
            assert (model_dir / "detector.onnx").is_file(), (
                "shared detector.onnx must NOT be unlinked while another builder holds LOCK_SH"
            )
        finally:
            fcntl.flock(reader_lock.fileno(), fcntl.LOCK_UN)

    # 3) Follower cache hit MUST NOT unlink detector.onnx either!
    follower = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    follower._load_engine_session(fake_session_cls)
    assert (model_dir / "detector.onnx").is_file()
    assert other_part.read_bytes() == b"active-peer-part"


def test_s4_failed_session_and_frames_released_before_retry_attempt_two(
    tmp_path, monkeypatch
):
    """S4: Failed deserialize attempts close/drop engine objects and release
    exception frames before retry #2 so peak simultaneous live engines is 1."""
    import weakref

    cache_dir = tmp_path / "s4_cache"
    _state, _fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "s4_models"))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    live_engines = 0
    max_live_engines = 0
    closed_count = 0
    attempt_refs = []
    attempt_num = 0

    class _TrackedEngine:
        def __init__(self):
            nonlocal live_engines, max_live_engines
            live_engines += 1
            max_live_engines = max(max_live_engines, live_engines)
            self.closed = False

        def close(self):
            nonlocal live_engines, closed_count
            if not self.closed:
                self.closed = True
                live_engines -= 1
                closed_count += 1

    class _FlakySessionWithEngine:
        def __init__(self, path):
            nonlocal attempt_num
            attempt_num += 1
            engine = _TrackedEngine()
            attempt_refs.append(weakref.ref(engine))
            if attempt_num == 1:
                try:
                    raise ValueError("simulated post-engine init failure")
                except BaseException:
                    engine.close()
                    raise
            # On attempt 2, attempt 1's engine MUST already be closed AND GC'd!
            assert attempt_refs[0]() is None, "stale engine from attempt 1 still alive on attempt 2!"
            assert live_engines == 1
            self._engine = engine

        @property
        def input_size(self):
            return (768, 768)

        def class_names(self):
            return []

        def close(self):
            self._engine.close()

    plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    sess, _vocab, _prov = plugin._load_engine_session(_FlakySessionWithEngine)
    assert sess is not None
    assert attempt_num == 2
    assert closed_count == 1
    assert max_live_engines == 1


def test_s5_stop_during_build_and_before_publish_and_cross_instance_isolation(
    tmp_path, monkeypatch
):
    """S5:
    1. stop() during build prevents deserialize, .loaders.json registration,
       _model retention, and 'running' transition.
    2. stop(B) while A is loading under an empty _nodes table does NOT cancel A."""
    import os
    import shutil
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_s5_")
    try:
        state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "s5_models"))
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

        orig_builder = vop_plugin.VideoObjectPerceptionPlugin._run_trt_onnx_builder
        in_build = threading.Event()
        release_build = threading.Event()

        def _gated_builder(onnx_path, engine_path, expected_sha):
            in_build.set()
            assert release_build.wait(timeout=5.0)
            orig_builder(onnx_path, engine_path, expected_sha)

        monkeypatch.setattr(
            vop_plugin.VideoObjectPerceptionPlugin, "_run_trt_onnx_builder", staticmethod(_gated_builder)
        )
        import plugins.vision_runtime as vr
        monkeypatch.setattr(vr, "VisionEngineSession", fake_session_cls)

        # Case 1: stop() during build blocks deserialize, loaders, _model, and running!
        p1 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        assert p1.dispatch("vop", {"action": "start", "input_topic": "/cam/a"})["state"] == "loading"
        assert in_build.wait(timeout=5.0)

        # Cross-instance stop("/cam/b") while "/cam/a" is loading MUST NOT cancel "/cam/a"!
        p1.dispatch("vop", {"action": "stop", "instance_id": "/cam/b"})
        assert p1.dispatch("vop", {"action": "info"})["state"] == "loading"

        # Now stop("/cam/a") MUST cancel "/cam/a"!
        p1.dispatch("vop", {"action": "stop", "instance_id": "/cam/a"})
        assert p1.dispatch("vop", {"action": "info"})["state"] == "idle"
        release_build.set()

        # Wait for background thread to exit cleanly.
        assert _wait_until(lambda: not p1._model_lock.locked(), timeout=5.0)
        assert state["desers"] == 0, "stop() during build must prevent deserialize"
        assert p1._model is None
        assert p1._nodes == {}
        assert p1.dispatch("vop", {"action": "info"})["state"] == "idle"
        assert not [f for f in os.listdir(shm_dir) if f.endswith(".loaders.json")]

        # Case 2: stop() right after deserialize closes unpublished session and never flips to running!
        deser_entered = threading.Event()
        deser_release = threading.Event()
        closed_sessions = []

        class _ClosingSession(fake_session_cls):
            def __init__(self, path):
                deser_entered.set()
                assert deser_release.wait(timeout=5.0)
                super().__init__(path)

            def close(self):
                closed_sessions.append(self)

        monkeypatch.setattr(vr, "VisionEngineSession", _ClosingSession)
        p2 = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        assert p2.dispatch("vop", {"action": "start", "input_topic": "/cam/c"})["state"] == "loading"
        assert deser_entered.wait(timeout=5.0)
        p2.dispatch("vop", {"action": "stop", "instance_id": "/cam/c"})
        deser_release.set()
        assert _wait_until(lambda: not p2._model_lock.locked(), timeout=5.0)
        assert len(closed_sessions) == 1, "unpublished session must be closed on cancel"
        assert p2._model is None
        assert p2._nodes == {}
        assert p2.dispatch("vop", {"action": "info"})["state"] == "idle"
        assert not [f for f in os.listdir(shm_dir) if f.endswith(".loaders.json")]
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_m1_nonblocking_flock_cancel_fresh_start_resets_error_and_thread_start_rollback(
    tmp_path, monkeypatch
):
    """M1:
    1. Peer holds build.lock -> waiting container cancels promptly via LOCK_NB on stop().
    2. Fresh start() resets stale _model_load_error and succeeds.
    3. Thread.start() failure rolls back _model_loading cleanly."""
    import fcntl
    import os
    import time
    from utils import model_downloader as md

    cache_dir = tmp_path / "m1_cache"
    cache_dir.mkdir()
    _state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m1_models"))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "2")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    import plugins.vision_runtime as vr
    monkeypatch.setattr(vr, "VisionEngineSession", fake_session_cls)

    # 1) Hold build.lock externally -> start() waits in LOCK_NB loop -> stop() aborts in <1s!
    lock_path = cache_dir / "build.lock"
    with open(lock_path, "a+b") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        p_wait = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        assert p_wait.dispatch("vop", {"action": "start", "input_topic": "/cam/lock"})["state"] == "loading"
        time.sleep(0.1)
        t0 = time.monotonic()
        p_wait.dispatch("vop", {"action": "stop"})
        assert _wait_until(lambda: not p_wait._model_lock.locked(), timeout=2.0)
        assert time.monotonic() - t0 < 1.5
        assert p_wait.dispatch("vop", {"action": "info"})["state"] == "idle"
        fcntl.flock(holder.fileno(), fcntl.LOCK_UN)

    # 2) Exhaust retries -> state='error', then explicit fresh start() resets error & succeeds!
    orig_ensure = md.ensure_vop_model
    fail_mode = {"fail": True}

    def _toggle_ensure(model_dir, family=None, progress_cb=None):
        if fail_mode["fail"]:
            raise OSError("temporary outage")
        return orig_ensure(model_dir, family=family, progress_cb=progress_cb)

    monkeypatch.setattr(md, "ensure_vop_model", _toggle_ensure)
    p_retry = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    p_retry.dispatch("vop", {"action": "start", "input_topic": "/cam/reset"})
    assert _wait_until(lambda: p_retry.dispatch("vop", {"action": "info"})["state"] == "error", timeout=5.0)

    fail_mode["fail"] = False
    fresh = p_retry.dispatch("vop", {"action": "start", "input_topic": "/cam/reset"})
    assert fresh["state"] == "loading"
    assert _wait_until(lambda: p_retry.dispatch("vop", {"action": "info"})["state"] == "running", timeout=5.0)
    assert p_retry._model_load_error is None
    p_retry.dispatch("vop", {"action": "stop"})

    # 3) Thread.start() failure rolls back _model_loading cleanly.
    p_thr = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    monkeypatch.setattr(
        threading.Thread,
        "start",
        lambda self: (_ for _ in ()).throw(RuntimeError("can't start new thread")),
    )
    with pytest.raises(RuntimeError, match="can't start new thread"):
        p_thr.dispatch("vop", {"action": "start", "input_topic": "/cam/thr"})
    assert p_thr._model_loading is False
    assert p_thr.dispatch("vop", {"action": "info"})["state"] == "idle"


def test_m2_transient_eio_reading_meta_retries_without_purging_healthy_cache_or_loaders(
    tmp_path, monkeypatch
):
    """M2: Transient OSError(EIO) reading .meta.json retries cleanly WITHOUT
    wiping a healthy cached .engine, .meta.json, or .loaders.json."""
    import builtins
    import errno
    import os
    import shutil
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_m2_")
    try:
        state, fake_session_cls, builder_mod = _setup_fake_onnx_env(tmp_path, monkeypatch, shm_dir)
        monkeypatch.setenv("VOP_MODEL_DIR", str(tmp_path / "m2_models"))
        monkeypatch.setenv("VOP_TRT_SHM_CLEANUP_AFTER", "10")
        monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
        monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

        # Leader populates healthy cache + .loaders.json (1 loader).
        leader = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        _, _, prov0 = leader._load_engine_session(fake_session_cls)
        engine_path = prov0["engine_path"]
        meta_path = builder_mod.meta_path_for(engine_path)
        loaders_path = leader._loaders_path_for(engine_path)
        assert state["builds"] == 1
        assert os.path.isfile(loaders_path)

        # Inject transient EIO once when follower opens .meta.json!
        real_open = builtins.open
        eio_injected = {"done": False}

        def _eio_once_open(file, *args, **kwargs):
            if str(file) == meta_path and not eio_injected["done"]:
                eio_injected["done"] = True
                raise OSError(errno.EIO, "transient input/output error reading meta")
            return real_open(file, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", _eio_once_open)
        follower = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
        sess, _vocab, _prov = follower._load_engine_session(fake_session_cls)
        assert sess is not None
        assert eio_injected["done"] is True
        assert state["builds"] == 1, "transient EIO must NOT purge or rebuild healthy cache"
        assert os.path.isfile(engine_path)
        assert os.path.isfile(meta_path)
        loaders_data = json.loads(real_open(loaders_path, encoding="utf-8").read())
        assert {r["loader_id"] for r in loaders_data["loaders"]} == {
            leader._loader_id,
            follower._loader_id,
        }
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


def test_m3_transient_makedirs_eio_retries_and_root_cause_wire_timeout_surfaces(
    tmp_path, monkeypatch
):
    """M3: Transient EIO in os.makedirs(model_dir) retries cleanly, and a
    chained TimeoutError('wire_timeout') surfaces in final vop info error."""
    import errno
    import os
    from utils import model_downloader as md

    cache_dir = tmp_path / "m3_cache"
    model_dir = tmp_path / "m3_models"
    state, fake_session_cls, _ = _setup_fake_onnx_env(tmp_path, monkeypatch, cache_dir)
    monkeypatch.setenv("VOP_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "3")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "0")

    # Part A: transient EIO in os.makedirs(model_dir) is retried cleanly.
    real_makedirs = os.makedirs
    makedirs_failed = {"done": False}

    def _flaky_makedirs(name, mode=0o777, exist_ok=False):
        if os.path.abspath(str(name)) == os.path.abspath(str(model_dir)) and not makedirs_failed["done"]:
            makedirs_failed["done"] = True
            raise OSError(errno.EIO, "transient mkdir EIO")
        return real_makedirs(name, mode=mode, exist_ok=exist_ok)

    monkeypatch.setattr(os, "makedirs", _flaky_makedirs)
    p_ok = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    sess, _vocab, _prov = p_ok._load_engine_session(fake_session_cls)
    assert sess is not None
    assert makedirs_failed["done"] is True
    assert state["builds"] == 1

    # Part B: chained TimeoutError("wire_timeout") surfaces in final vop info!
    monkeypatch.setattr(os, "makedirs", real_makedirs)
    cache_dir2 = tmp_path / "m3_cache_err"
    monkeypatch.setenv("VOP_TRT_CACHE_DIR", str(cache_dir2))

    def _wrapped_timeout_ensure(mdir, family=None, progress_cb=None):
        try:
            raise TimeoutError("wire_timeout")
        except TimeoutError as cause:
            raise RuntimeError("[model_downloader] vop/jp61: failed to download detector.onnx") from cause

    monkeypatch.setattr(md, "ensure_vop_model", _wrapped_timeout_ensure)
    import plugins.vision_runtime as vr
    monkeypatch.setattr(vr, "VisionEngineSession", fake_session_cls)

    p_err = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", _FakeExecutor())
    p_err.dispatch("vop", {"action": "start", "input_topic": "/cam/m3"})
    assert _wait_until(lambda: p_err.dispatch("vop", {"action": "info"})["state"] == "error", timeout=5.0)
    desc = p_err.dispatch("vop", {"action": "info"})["desc"]
    assert "wire_timeout" in desc
    assert "TimeoutError" in desc


def test_m4_extreme_and_non_finite_retry_env_vars_never_overflow(monkeypatch):
    """M4: Non-finite BASE_S/CAP_S (inf, nan) and huge MAX clamp safely and
    never raise OverflowError."""
    import math

    monkeypatch.setenv("VOP_STARTUP_RETRY_MAX", "999999")
    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "inf")
    monkeypatch.setenv("VOP_STARTUP_RETRY_CAP_S", "inf")
    max_a, base_s, cap_s = vop_plugin.VideoObjectPerceptionPlugin._startup_retry_config()
    assert 1 <= max_a <= 20
    assert math.isfinite(base_s) and 0.0 <= base_s <= 300.0
    assert math.isfinite(cap_s) and 0.0 <= cap_s <= 300.0

    monkeypatch.setenv("VOP_STARTUP_RETRY_BASE_S", "nan")
    monkeypatch.setenv("VOP_STARTUP_RETRY_CAP_S", "-inf")
    max_a2, base_s2, cap_s2 = vop_plugin.VideoObjectPerceptionPlugin._startup_retry_config()
    assert math.isfinite(base_s2) and math.isfinite(cap_s2)

    # Direct calls with extreme values must also saturate cleanly without OverflowError!
    for args in (
        (999999, 2.0, 15.0),
        (999999, float("inf"), float("inf")),
        (5000, float("nan"), 10.0),
        (5000, 1e300, 1e300),
    ):
        delay = vop_plugin.VideoObjectPerceptionPlugin._startup_backoff_seconds(*args)
        assert math.isfinite(delay) and 0.0 <= delay <= 300.0


def test_m5_prebuilt_engine_strictly_forbids_dev_shm_under_all_env_overrides(
    tmp_path, monkeypatch
):
    """M5 + S1: Prebuilt .engine path filters /dev/shm out of ALL lock candidates
    (including explicit VOP_TRT_LOAD_LOCK_DIR=/dev/shm/x and TMPDIR=/dev/shm with
    tempfile.tempdir=None) without invoking tempfile.gettempdir(), recording 0
    /dev/shm filesystem accesses across os.open, builtins.open, os.makedirs,
    and os.path.realpath."""
    import builtins
    import os

    ro_dir = tmp_path / "m5_ro_models"
    ro_dir.mkdir()
    engine_path = ro_dir / "prebuilt.engine"
    engine_path.write_bytes(b"prebuilt-bytes")

    monkeypatch.setenv("VOP_TRT_LOAD_LOCK_DIR", "/dev/shm/vop_forbidden_lock_dir")
    monkeypatch.setenv("TMPDIR", "/dev/shm")
    monkeypatch.setattr("tempfile.tempdir", None)

    shm_touches = []
    real_open = builtins.open
    real_os_open = os.open
    real_makedirs = os.makedirs
    real_realpath = os.path.realpath

    def _is_shm_raw(path_obj):
        s = os.fspath(path_obj)
        if isinstance(s, bytes):
            s = s.decode("utf-8", errors="replace")
        return s == "/dev/shm" or s.startswith("/dev/shm/")

    def _guard_open(file, *args, **kwargs):
        s = str(file)
        if _is_shm_raw(s):
            shm_touches.append(("open", s))
        if s.startswith(str(ro_dir)) and ("a" in str(args[:1]) or "w" in str(args[:1])):
            raise PermissionError("read-only model dir")
        return real_open(file, *args, **kwargs)

    def _guard_os_open(path, *args, **kwargs):
        if _is_shm_raw(path):
            shm_touches.append(("os.open", str(path)))
        return real_os_open(path, *args, **kwargs)

    def _guard_makedirs(name, mode=0o777, exist_ok=False):
        if _is_shm_raw(name):
            shm_touches.append(("makedirs", str(name)))
        return real_makedirs(name, mode=mode, exist_ok=exist_ok)

    def _guard_realpath(path, *args, **kwargs):
        if _is_shm_raw(path):
            shm_touches.append(("realpath", str(path)))
        return real_realpath(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(os, "open", _guard_os_open)
    monkeypatch.setattr(os, "makedirs", _guard_makedirs)
    monkeypatch.setattr(os.path, "realpath", _guard_realpath)

    lock_path = vop_plugin.VideoObjectPerceptionPlugin._resolve_prebuilt_load_lock_path(
        str(engine_path)
    )
    assert not vop_plugin.VideoObjectPerceptionPlugin._is_dev_shm_path(lock_path)
    assert shm_touches == [], f"prebuilt lock touched /dev/shm: {shm_touches}"

    # Also test with VOP_TRT_LOAD_LOCK_DIR unset, read-only engine dir, TMPDIR=/dev/shm,
    # and tempfile.tempdir=None (previously triggered stdlib tempfile.gettempdir() os.open in /dev/shm).
    monkeypatch.delenv("VOP_TRT_LOAD_LOCK_DIR", raising=False)
    monkeypatch.setattr("tempfile.tempdir", None)
    lock_path2 = vop_plugin.VideoObjectPerceptionPlugin._resolve_prebuilt_load_lock_path(
        str(engine_path)
    )
    assert not vop_plugin.VideoObjectPerceptionPlugin._is_dev_shm_path(lock_path2)
    assert shm_touches == [], f"prebuilt lock touched /dev/shm without explicit dir: {shm_touches}"

    # Full configured prebuilt load also makes 0 /dev/shm accesses.
    plugin = vop_plugin.VideoObjectPerceptionPlugin(
        {"model": str(engine_path)}, "testns", _FakeExecutor()
    )
    sess, _vocab, prov = plugin._load_engine_session(lambda p: p)
    assert sess == str(engine_path)
    assert prov["engine_path"] == str(engine_path)
    assert shm_touches == []


def test_multiprocess_distinct_pids_lock_relay_and_shm_cleanup(tmp_path):
    """Multi-process (distinct OS PIDs) 4-container lock-relay stress test in
    /dev/shm verifying cross-process flock serialization, leader failure relay,
    independent sessions, and exact 4/4 /dev/shm cleanup."""
    import os
    import pathlib
    import shutil
    import subprocess
    import sys
    import tempfile

    if not (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)):
        pytest.skip("/dev/shm not writable on this host")

    shm_dir = tempfile.mkdtemp(dir="/dev/shm", prefix="pytest_vop_mp_")
    perception_root = str(pathlib.Path(__file__).resolve().parents[1])
    worker_script = tmp_path / "mp_worker.py"
    worker_script.write_text(
        """
import hashlib, json, os, sys, time
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
import vision_stubs  # installs ROS stubs
import plugins.vop as vop_plugin
from utils import model_downloader as md, tensorrt_runtime as trt_rt, trt_onnx_builder as tb

shm_dir = sys.argv[2]
model_dir = sys.argv[3]
worker_idx = int(sys.argv[4])
fail_flag_file = sys.argv[5]
release_flag_file = sys.argv[6]

onnx_bytes = b"mp-fake-e864-onnx"
onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()
vocab_bytes = json.dumps(["person", "chair"]).encode("utf-8")
vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
engine_bytes = b"mp-serialized-engine"
engine_sha = hashlib.sha256(engine_bytes).hexdigest()

md.VOP_MODEL_BUNDLES = {
    "jp61": {
        "base_url": "http://example.invalid",
        "files": {
            "detector.onnx": {"size": len(onnx_bytes), "sha256": onnx_sha},
            "vocab.json": {"size": len(vocab_bytes), "sha256": vocab_sha},
        },
    }
}
md.select_bundle_family = lambda bundles, family=None: "jp61"
md.require_models_subpath = lambda path: str(path)
trt_rt.tensorrt_version = lambda: "10.4.0.26"

os.environ["VOP_TRT_CACHE_DIR"] = shm_dir
os.environ["VOP_MODEL_DIR"] = model_dir
os.environ["VOP_TRT_SHM_CLEANUP_AFTER"] = "4"
os.environ["VOP_STARTUP_RETRY_MAX"] = "4"
os.environ["VOP_STARTUP_RETRY_BASE_S"] = "0.05"

def fake_ensure(mdir, family=None, progress_cb=None):
    # First process to reach download fails once to trigger cross-process lock relay!
    try:
        fd = os.open(fail_flag_file, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        raise OSError("injected cross-process leader download error")
    except FileExistsError:
        pass
    os.makedirs(mdir, exist_ok=True)
    op = os.path.join(mdir, "detector.onnx")
    vp = os.path.join(mdir, "vocab.json")
    open(op, "wb").write(onnx_bytes)
    open(vp, "wb").write(vocab_bytes)
    return {"detector.onnx": op, "vocab.json": vp}

def fake_build(onnx_path, engine_path, expected_sha):
    time.sleep(0.05)
    open(engine_path, "wb").write(engine_bytes)
    pol = tb.resolve_build_policy(fp16=True)
    dig = tb.compute_build_policy_digest(onnx_sha, "10.4.0.26", **pol)
    meta = {
        "onnx_sha256": onnx_sha, "onnx_bytes": len(onnx_bytes),
        "trt_version": "10.4.0.26", "engine_sha256": engine_sha,
        "engine_bytes": len(engine_bytes), "fp16": True, "policy_digest": dig,
    }
    open(tb.meta_path_for(engine_path), "w", encoding="utf-8").write(json.dumps(meta))

class FakeSess:
    def __init__(self, path):
        assert open(path, "rb").read() == engine_bytes
        self.pid = os.getpid()
    @property
    def input_size(self):
        return (768, 768)
    def class_names(self):
        return []

md.ensure_vop_model = fake_ensure
vop_plugin.VideoObjectPerceptionPlugin._run_trt_onnx_builder = staticmethod(fake_build)
plugin = vop_plugin.VideoObjectPerceptionPlugin({}, "testns", vision_stubs._FakeExecutor())
sess, vocab, prov = plugin._load_engine_session(FakeSess)
print(json.dumps({"pid": os.getpid(), "vocab": vocab, "shm_cleaned": prov["shm_cleaned"], "engine_path": prov["engine_path"]}), flush=True)
# Stay alive like real inference containers until all 4 workers finish loading.
deadline = time.monotonic() + 10.0
while not os.path.exists(release_flag_file) and time.monotonic() < deadline:
    time.sleep(0.02)
""",
        encoding="utf-8",
    )

    try:
        fail_flag = str(tmp_path / "mp_fail_once.flag")
        release_flag = str(tmp_path / "mp_release.flag")
        procs = []
        for i in range(4):
            mdir = str(tmp_path / f"mp_model_{i}")
            procs.append(
                subprocess.Popen(
                    [sys.executable, "-B", str(worker_script), perception_root, shm_dir, mdir, str(i), fail_flag, release_flag],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        outputs = []
        try:
            for p in procs:
                line = p.stdout.readline()
                assert line, f"worker exited early without output: {p.stderr.read()}"
                outputs.append(json.loads(line.strip()))
        finally:
            (tmp_path / "mp_release.flag").write_text("done", encoding="utf-8")
            for p in procs:
                _, err = p.communicate(timeout=15)
                assert p.returncode == 0, f"worker failed (rc={p.returncode}): {err}"

        assert len({o["pid"] for o in outputs}) == 4
        assert [o["shm_cleaned"] for o in outputs].count(True) == 1
        assert all(o["vocab"] == ["person", "chair"] for o in outputs)
        assert not os.path.exists(outputs[0]["engine_path"])
        assert os.path.isfile(os.path.join(shm_dir, "build.lock"))
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)
