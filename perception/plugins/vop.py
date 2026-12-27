#!/usr/bin/env python3
"""
plugins/vop.py — VideoObjectPerceptionPlugin: YOLOE-26 open-vocabulary object detection.

Subscribes to image/jpeg topics, runs a prebuilt TensorRT engine, publishes
detected objects with center-relative normalized coordinates. Supports
multi-instance (one instance per input topic).

Two things changed together here, and the second is a consequence of the first:

* **TensorRT directly, not PyTorch and not ultralytics.** The previous version
  loaded a `.pt` and ran ultralytics in eager mode, ~35.6 ms/frame on an Orin
  NX 8GB. Loading a TensorRT engine *through ultralytics* measured 37.3 ms — no
  better — because its Python pre/post-processing dominates whatever the
  backend. So the engine is driven through
  `utils.tensorrt_runtime.TensorRTEngine` with the letterbox and decode in
  `plugins/vision_runtime.py`. Engines are built offline and shipped as pinned
  bundles (`utils.model_downloader.ensure_vop_model`), as OCR ships its own.

* **The vocabulary is frozen.** Ultralytics bakes the open-vocabulary class list
  into the weights at export time; on an exported model `set_classes()` raises.
  So the runtime `set_classes` action and the per-instance `classes` config that
  this plugin used to offer cannot work against an engine. Both now fail with an
  explicit message naming the baked vocabulary rather than silently doing
  nothing — a card that quietly stops honouring its configured classes is far
  worse than one that says why.

The vocabulary is read out of the engine's own metadata, with the bundled
`vocab.json` as a fallback; it is never hardcoded here, so what the plugin
reports and what the engine can actually detect cannot drift apart.
"""

from __future__ import annotations

import errno
import gc
import inspect
import json
import logging
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional

try:  # Linux only; Jetson perception containers are Linux.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String

from utils.ros_lifecycle import dispose_node

from plugins.image_input import BadInput, load_image_bytes

log = logging.getLogger(__name__)

_LOW_LAT_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
    durability=DurabilityPolicy.VOLATILE,
)

_PUB_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    durability=DurabilityPolicy.VOLATILE,
)

# Where a topic-less card publishes. Fixed, because with no input topic
# there is nothing to derive it from — same rule as tts's /perception/tts.
DEFAULT_OUTPUT_TOPIC = "/perception/vop"

# Instance key for the topic-less card, mirroring tts's `_default`.
_DEFAULT_INSTANCE = "_default"

DEFAULT_MODEL = "yoloe-26s-seg"

# Names that already exist in deployed canvas cards and yaml. A card saved when
# this plugin ran YOLOv8-World must keep loading after an upgrade: the engine it
# gets is the current one, but the name it asks for still resolves. Dropping the
# alias would turn every such card into `state: error` on its next restart.
_MODEL_ALIASES = {
    "yolov8s-worldv2": DEFAULT_MODEL,
    "yolov8s-world": DEFAULT_MODEL,
    "yoloe-26s": DEFAULT_MODEL,
}


_HUE_NAMES = (
    # OpenCV hue is 0-179 (degrees / 2). Twelve bins around the colour wheel.
    (8, "red"), (18, "orange"), (30, "yellow"), (42, "lime"), (70, "green"),
    (85, "teal"), (97, "cyan"), (110, "azure"), (128, "blue"), (140, "violet"),
    (155, "magenta"), (170, "pink"), (180, "red"),
)
_BRIGHTNESS_NAMES = (
    (30, "black"), (70, "dark"), (110, "dim"), (150, "medium"), (200, "bright"),
    (256, "white"),
)
_SATURATION_NAMES = ((25, "gray"), (80, "muted"), (256, "vivid"))


def _bucket(value: float, table) -> str:
    for upper, name in table:
        if value < upper:
            return name
    return table[-1][1]


def dominant_hue(h_mean: float, s_mean: float, v_mean: float = 0.0) -> str:
    """Name the hue a mean HSV triple lands on; "neutral" when saturation is
    too low for the hue to mean anything (a white wall, a black chair)."""
    if s_mean < _SATURATION_NAMES[0][0]:
        return "neutral"
    return _bucket(h_mean, _HUE_NAMES)


def dominant_brightness(v_mean: float) -> str:
    return _bucket(v_mean, _BRIGHTNESS_NAMES)


def dominant_saturation(s_mean: float) -> str:
    return _bucket(s_mean, _SATURATION_NAMES)


def color_name(h_mean: float, s_mean: float, v_mean: float) -> str:
    """One phrase an LLM can repeat verbatim: "dark red", "bright cyan",
    "light gray". Neutral colours are named by brightness alone."""
    brightness = dominant_brightness(v_mean)
    hue = dominant_hue(h_mean, s_mean, v_mean)
    if hue == "neutral":
        return {"black": "black", "dark": "dark gray", "dim": "gray",
                "medium": "gray", "bright": "light gray", "white": "white"}[brightness]
    if brightness in ("black", "dark"):
        return f"dark {hue}"
    if brightness in ("bright", "white"):
        return f"bright {hue}"
    return hue


def _region(frame_bgr, bbox=None):
    """The pixels a box selects, clamped to the frame. None if it selects none.

    Shared by `color_stats` and `color_block` so the clamping exists once — the
    box comes from a detector and routinely runs off the edge of the frame.
    """
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) < 2:
        return None
    height, width = frame_bgr.shape[:2]
    if height <= 0 or width <= 0:
        return None
    if bbox is None:
        return frame_bgr
    x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return frame_bgr[y1:y2, x1:x2]


def color_triple(h_mean: float, s_mean: float, v_mean: float) -> str:
    """The three labels as one space-joined string: "dim muted azure".

    This is what the *stream* carries, and it is deliberately not `color_name`.

    `color_name` is a **lossy projection** of the three, not a concatenation of
    them: it never calls `dominant_saturation` at all (saturation reaches it only
    as the `s < 25 -> neutral` threshold inside `dominant_hue`, so muted/vivid
    vanishes), and it collapses six brightness levels into three prefixes.
    Enumerated over the whole HSV space that is **150 distinct triples against 41
    distinct color_names** — 73% of the distinctions gone. The other direction is
    lossless: `color_name` is a pure function of `dominant_brightness` and
    `dominant_hue`, both of which are here, so a consumer can recompute it
    exactly (`test_color_name_recoverable_from_triple` pins that).

    So the triple strictly dominates, and it costs one byte more.

    Ordered brightness-saturation-hue because that reads as English. Splittable
    on spaces because every word in all three vocabularies is a single token —
    a property worth preserving if you ever add a name here.

    Neutral colours always come out as "<brightness> gray neutral": `neutral` and
    `gray` are triggered by the same `s < 25` test, so that pair is redundant by
    construction. Emitted anyway rather than special-cased to two tokens — four
    bytes buys every consumer a `split()` with no branch in it.
    """
    return (f"{dominant_brightness(v_mean)} {dominant_saturation(s_mean)} "
            f"{dominant_hue(h_mean, s_mean, v_mean)}")


_COLOR_CHUNK_ROWS = 64
_DEFAULT_STARTUP_RETRY_MAX = 4
_MAX_STARTUP_RETRY_MAX = 20
_DEFAULT_STARTUP_RETRY_BASE_S = 2.0
_DEFAULT_STARTUP_RETRY_CAP_S = 15.0
_MAX_STARTUP_RETRY_BACKOFF_S = 300.0
_FLOCK_POLL_S = 0.05


class _StartupCancelled(RuntimeError):
    """Raised when stop() cancels an in-flight startup retry/backoff."""


_cv2_threads_lock = threading.Lock()
_cv2_threads_applied: Optional[tuple[int, int]] = None


def _configure_cv2_threads(cv2_mod) -> Optional[int]:
    """Converge OpenCV's internal thread pool (default 1 via VOP_CV2_NUM_THREADS)."""
    global _cv2_threads_applied
    set_num_threads = getattr(cv2_mod, "setNumThreads", None)
    if set_num_threads is None:
        return None
    raw = os.environ.get("VOP_CV2_NUM_THREADS", "1").strip()
    try:
        n_threads = max(0, int(raw))
    except ValueError:
        n_threads = 1
    key = (id(cv2_mod), n_threads)
    if _cv2_threads_applied == key:
        return n_threads
    with _cv2_threads_lock:
        if _cv2_threads_applied == key:
            return n_threads
        try:
            set_num_threads(n_threads)
            _cv2_threads_applied = key
        except Exception as exc:
            log.debug("[vop] cv2.setNumThreads(%d) failed: %s", n_threads, exc)
    return n_threads


def _sum_elems_3(arr: np.ndarray, cv2_mod) -> np.ndarray:
    """Return exact float64 per-channel sum for a 3-channel uint8 strip."""
    sum_elems = getattr(cv2_mod, "sumElems", None)
    if sum_elems is not None:
        c0, c1, c2 = sum_elems(arr)[:3]
        return np.array([float(c0), float(c1), float(c2)], dtype=np.float64)
    return arr.reshape(-1, 3).sum(axis=0, dtype=np.float64)


def _chunked_hsv_mean(
    region: np.ndarray,
    cv2_mod,
    chunk_rows: int = _COLOR_CHUNK_ROWS,
) -> tuple[float, float, float]:
    """Compute exact float64 mean (H, S, V) over a BGR ROI in 64-row chunks.

    Uses ``cv2.cvtColor`` per strip + native C++ ``cv2.sumElems`` float64
    accumulation so full-frame / 4K boxes never materialize a full-ROI HSV or
    float32 copy (~119 MiB on 4K -> ~0.7 MiB peak).
    """
    height, width = region.shape[:2]
    total = float(height * width)
    hsv_sum = np.zeros(3, dtype=np.float64)
    for y0 in range(0, height, chunk_rows):
        sub_hsv = cv2_mod.cvtColor(region[y0:y0 + chunk_rows], cv2_mod.COLOR_BGR2HSV)
        hsv_sum += _sum_elems_3(sub_hsv, cv2_mod)
    return float(hsv_sum[0] / total), float(hsv_sum[1] / total), float(hsv_sum[2] / total)


def _chunk_mean_and_var(arr: np.ndarray, cv2_mod) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean[3], var[3]) in float64 for a 3-channel uint8 strip."""
    mean_stddev = getattr(cv2_mod, "meanStdDev", None)
    if mean_stddev is not None:
        m, sd = mean_stddev(arr)
        m64 = np.asarray(m, dtype=np.float64).reshape(3)
        sd64 = np.asarray(sd, dtype=np.float64).reshape(3)
        return m64, sd64 * sd64
    flat = arr.reshape(-1, 3).astype(np.float64)
    return flat.mean(axis=0), flat.var(axis=0)


def _combine_chan_stats(
    count: float,
    mean: np.ndarray,
    m2: np.ndarray,
    chunk_count: float,
    chunk_mean: np.ndarray,
    chunk_var: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Combine (count, mean, M2) with a new strip via Chan's parallel formula."""
    if count == 0.0:
        return chunk_count, chunk_mean.copy(), chunk_var * chunk_count
    new_count = count + chunk_count
    delta = chunk_mean - mean
    mean = mean + delta * (chunk_count / new_count)
    m2 = m2 + chunk_var * chunk_count + (delta * delta) * (count * chunk_count / new_count)
    return new_count, mean, m2


def _chunked_rgb_hsv_stats(
    region: np.ndarray,
    cv2_mod,
    chunk_rows: int = _COLOR_CHUNK_ROWS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute float64 (rgb_mean, rgb_var, hsv_mean, hsv_var) in 64-row chunks.

    Means accumulate exact integer channel sums in float64 via ``cv2.sumElems``
    and divide once at the end (avoiding incremental Chan mean ULP drift across
    bucket thresholds like V=30/110/200), while variances use Chan's parallel
    formula over strips.
    """
    height, width = region.shape[:2]
    total_pixels = float(height * width)
    bgr_sum = np.zeros(3, dtype=np.float64)
    hsv_sum = np.zeros(3, dtype=np.float64)
    bgr_count = 0.0
    bgr_chan_mean = np.zeros(3, dtype=np.float64)
    bgr_m2 = np.zeros(3, dtype=np.float64)
    hsv_count = 0.0
    hsv_chan_mean = np.zeros(3, dtype=np.float64)
    hsv_m2 = np.zeros(3, dtype=np.float64)

    for y0 in range(0, height, chunk_rows):
        sub_bgr = region[y0:y0 + chunk_rows]
        m_px = float(sub_bgr.shape[0] * width)

        bgr_sum += _sum_elems_3(sub_bgr, cv2_mod)
        mb, vb = _chunk_mean_and_var(sub_bgr, cv2_mod)
        bgr_count, bgr_chan_mean, bgr_m2 = _combine_chan_stats(
            bgr_count, bgr_chan_mean, bgr_m2, m_px, mb, vb
        )

        sub_hsv = cv2_mod.cvtColor(sub_bgr, cv2_mod.COLOR_BGR2HSV)
        hsv_sum += _sum_elems_3(sub_hsv, cv2_mod)
        mh, vh = _chunk_mean_and_var(sub_hsv, cv2_mod)
        hsv_count, hsv_chan_mean, hsv_m2 = _combine_chan_stats(
            hsv_count, hsv_chan_mean, hsv_m2, m_px, mh, vh
        )

    rgb_mean = (bgr_sum / total_pixels)[::-1]
    rgb_var = np.maximum(0.0, bgr_m2[::-1] / total_pixels)
    hsv_mean = hsv_sum / total_pixels
    hsv_var = np.maximum(0.0, hsv_m2 / total_pixels)
    return rgb_mean, rgb_var, hsv_mean, hsv_var


def color_stats(frame_bgr, bbox=None) -> dict:
    """RGB/HSV mean and variance for a BGR frame or one box inside it.

    Returns 12 numbers plus four labels: hue, saturation and brightness on
    separate axes, and a combined ``color_name`` an LLM can repeat. The
    variances answer "is this a flat patch or a busy one" (a lit ceiling
    panel is bright *and* flat); ``hsv_mean[2]`` is the raw brightness a
    lights-on check reads.
    """
    import cv2

    _configure_cv2_threads(cv2)
    region = _region(frame_bgr, bbox)
    if region is None:
        return {}
    rgb_mean, rgb_var, hsv_mean, hsv_var = _chunked_rgb_hsv_stats(region, cv2)
    h, sat, val = (float(v) for v in hsv_mean)
    return {
        "rgb_mean": [round(float(v), 1) for v in rgb_mean],
        "rgb_var": [round(float(v), 1) for v in rgb_var],
        "hsv_mean": [round(float(v), 1) for v in hsv_mean],
        "hsv_var": [round(float(v), 1) for v in hsv_var],
        "dominant_hue": dominant_hue(h, sat, val),
        "dominant_saturation": dominant_saturation(sat),
        "dominant_brightness": dominant_brightness(val),
        "color_name": color_name(h, sat, val),
    }


COLOR_LEVELS = ("off", "name", "full")


def _color_level(value) -> str:
    """Normalise whatever `publish_color` was set to into one of COLOR_LEVELS.

    Booleans are accepted because this reads as a switch and somebody will
    eventually write `publish_color: true` in a yaml; mapping it to the default
    level rather than refusing keeps that card running. An unrecognised string
    falls back to the default too — a card that stops reporting colour because
    of a typo would be diagnosed as a model problem, which is a long way from
    the config line that caused it.
    """
    if value is None or value is True:
        return "name"
    if value is False:
        return "off"
    text = str(value).strip().lower()
    return text if text in COLOR_LEVELS else "name"


def color_block(frame_bgr, bbox, level: str) -> dict:
    """The colour fields one streamed object carries, at the configured level.

    Returns a dict to **merge into** the object, not to nest — so `off` is an
    empty dict and the caller needs no branch.

        off     nothing
        name    {"color": "dim muted azure", "brightness": 120.9}
        full    the twelve numbers and four labels of `color_stats`

    `brightness` survives at the `name` level because it is the one *continuous*
    colour value anything reads: the lights-on check wants `hsv_mean[2]` itself,
    and six buckets cannot answer "is the room getting darker". Everything else
    that level drops — `rgb_mean`, `rgb_var`, `hsv_var` — has, at the time of
    writing, no reader anywhere in either repo, and answers "is this patch flat
    or busy", which is a question asked of one photograph rather than five times
    a second.

    Why `name` is the default, and why the stream is worth trimming at all:
    agent-core's topic subscriber puts a subscribed topic's **entire** message
    into the event bus as an event's text (`agent-core/src/topic_subscriber.py`),
    so every published byte is a byte of LLM context, per frame. Full colour is
    239 of the 329 bytes an object used to cost — 73% of the payload, none of it
    read by anything.
    """
    if level == "off":
        return {}
    if level == "full":
        return {"color": color_stats(frame_bgr, bbox)}

    import cv2

    _configure_cv2_threads(cv2)
    region = _region(frame_bgr, bbox)
    if region is None:
        return {}
    h, s, v = _chunked_hsv_mean(region, cv2)
    return {"color": color_triple(h, s, v), "brightness": round(v, 1)}


def output_topic_for(input_topic: Optional[str]) -> str:
    """The one place the output topic is derived from the input.

    Built in three places before — the node, info, and the loading
    reply — and the loading reply forgot the topic-less case, so a
    card starting without a camera reported publishing to
    "None/objects".
    """
    return f"{input_topic}/objects" if input_topic else DEFAULT_OUTPUT_TOPIC


def canonical_model_name(name: str) -> str:
    """Map a configured model name onto the one model this build ships."""
    base = (name or "").strip()
    if base.endswith(".pt"):
        base = base.rsplit(".", 1)[0]
    # An explicit engine path is the dev-box escape hatch that _resolve_engine
    # honours, so its suffix has to survive: stripping it here made every
    # configured .engine look like a bundle name and silently load the pinned
    # model instead.
    if base.endswith(".engine"):
        return base
    return _MODEL_ALIASES.get(base, base or DEFAULT_MODEL)

TOOLS = [
    {
        "name": "vop",
        "type": "processor",
        "multiInstance": True,
        # `set_classes` is deliberately absent from the enum: the engine's
        # vocabulary is frozen at export time, so advertising the action would
        # promise the agent a capability that always fails. dispatch() still
        # answers it — with an explanation — because deployed cards and older
        # conversations can still send it.
        "description": "Video Object Perception — detect objects in camera feed (fixed open-vocabulary set, see info)",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "start", "stop", "info", "config",
                        "recognize_by_photo", "recognize_by_url",
                        "list_recognizable_objects",
                    ],
                    "description": "Action to perform"
                },
                "input_topic": {
                    "type": "string",
                    "description": "ROS2 image topic to subscribe (e.g. /hostname/camera/rgb). 可选：不填则卡片以按需模式启动，不订阅摄像头，只服务 recognize_by_photo / recognize_by_url"
                },
                # `format: file` makes the canvas render a file picker;
                # `uploadTo: mcp` posts it to /api/mcp/<id>/file/upload, which
                # streams the bytes to *this* service and returns the path they
                # landed on here — so the value this field receives is already a
                # path perception can open, with no shared mount.
                "image_path": {"type": "string", "format": "file", "accept": "image/*", "uploadTo": "mcp", "description": "图片文件。从卡片上传，或填一个容器可读的路径（如 /uploads/scene.jpg）。常见格式都支持，过大的图会本地缩放"},
                "url": {"type": "string", "description": "图片的 http(s) 地址，如 https://example.com/scene.jpg。下载后本地解码，格式限制同 image_path"},
                "confidence": {"type": "number", "description": "本次识别的置信度阈值（0-1）。不填则用卡片配置的值"},
            },
            "required": ["action"],
            "x-action-params": {
                "start":  {"params": ["input_topic"], "description": "启动。给 input_topic 则持续检测该摄像头话题；不给则以按需模式启动，只服务单张图片的识别"},
                "stop":   {"params": [], "description": "Stop detection"},
                "info":   {"params": ["input_topic"], "description": "Report state, topics and the frozen class list"},
                "config": {"params": [], "description": "Update confidence / fps"},
                "recognize_by_photo": {
                    "params": ["image_path", "confidence"],
                    "description": "认出一张图片里的物体 — 一次性识别，不需要摄像头也不需要先 start。返回每个物体的名称、画面中的相对位置与置信度",
                },
                "recognize_by_url": {
                    "params": ["url", "confidence"],
                    "description": "认出图片 URL 里的物体 — 与 recognize_by_photo 相同，只是图片来自 http(s) 而非本地文件",
                },
                "list_recognizable_objects": {
                    "params": [],
                    "description": "列出这个引擎能认出的全部物体类别。类别在导出 engine 时固定，运行时不可更改 — 先查这个，就知道某样东西问不问得出来",
                },
            },
        },
        "configSchema": {
            "type": "object",
            "properties": {
                "confidence": {"type": "number", "description": "Detection confidence threshold (0-1)", "default": 0.43, "scope": "instance"},
                "fps":        {"type": "integer", "description": "Max inference frames per second", "default": 5, "scope": "instance"},
                # Both govern the *streamed* payload only. The one-shot photo
                # actions always answer in full: that reply is asked for once
                # and read once, so nothing is gained by trimming it, and a
                # caller who cannot see the frame has no other way to get the
                # pixel box back.
                "publish_bbox":  {"type": "boolean", "description": "在流式结果里带上像素框 [x1,y1,x2,y2]。关掉只剩中心点，下游想按目标区域采样另一张对齐的图（如深度图）就只能取一小块", "default": True, "scope": "instance"},
                "publish_color": {"type": "string", "enum": list(COLOR_LEVELS), "description": "流式结果里的颜色详略：name=三元组+亮度（默认），full=全部 16 个字段，off=不发。每个对象每帧的差别是 27 B 与 239 B", "default": "name", "scope": "instance"},
            },
        },
        "topic_in":  [{"format": "image/jpeg", "desc": "camera image input"}],
        "topic_out": [{"format": "data/json",  "desc": "detected objects with positions"}],
    }
]


# ── ROS2 Node (one per instance/topic) ────────────────────────────────────────

class _VOPNode(Node):
    """Per-topic YOLO inference node."""

    def __init__(self, input_topic: Optional[str], model, confidence: float, fps: float,
                 node_suffix: str, vocabulary: Optional[list] = None,
                 publish_bbox: bool = True, publish_color: str = "name"):
        super().__init__(f"vop_{node_suffix}" if node_suffix else "vop")
        # Topic-less is a supported mode, as in plugins/tts.py: a card driven
        # only by recognize_by_photo has no camera to subscribe to, but still
        # wants somewhere to publish so the canvas shows the flow. The fallback
        # output is fixed because there is no input topic to derive it from.
        self._input_topic = input_topic or ''
        self._output_topic = output_topic_for(input_topic)
        self._model = model
        self._vocabulary = list(vocabulary or [])
        self._confidence = confidence
        self._fps = fps
        self._publish_bbox = bool(publish_bbox)
        self._publish_color = publish_color if publish_color in COLOR_LEVELS else "name"
        self._frame_interval = 1.0 / max(fps, 0.1)

        self._pub = self.create_publisher(String, self._output_topic, _PUB_QOS)
        self._sub: Optional[object] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._last_inference_time = 0.0
        self._detect_count = 0
        self._running = False
        # Serializes start/stop on this node. The plugin calls both from HTTP
        # handler threads, and the canvas routinely does config→start→stop→start
        # within seconds; without this two starts can both pass the running
        # check and the second overwrites the first's subscription, orphaning a
        # live worker nothing can stop. Same rule as plugins/ocr.py.
        self._lifecycle_lock = threading.RLock()

    def request_stop(self) -> None:
        """Signal the worker to wind down without taking the lifecycle lock.

        stop() has to be able to cancel a start() that is still in progress, so
        the cancellation flag must be settable while that start holds the lock.
        """
        self._stop_event.set()

    def _status(self) -> dict:
        return {
            "state": "running" if self._running else "idle",
            "input": self._input_topic,
            "output": self._output_topic,
            "mode": "stream" if self._input_topic else "on_demand",
        }

    def start(self) -> dict:
        with self._lifecycle_lock:
            if self._running:
                return self._status()
            self._stop_event.clear()
            if self._input_topic and self._sub is None:
                self._sub = self.create_subscription(
                    CompressedImage, self._input_topic, self._image_cb, _LOW_LAT_QOS
                )
                self._worker = threading.Thread(target=self._inference_worker, daemon=True,
                                                name=f"vop_worker_{self._input_topic}")
                self._worker.start()
            # Without a topic there is nothing to subscribe to and no frames to
            # consume, so no worker is spawned; the node exists to own the
            # publisher that one-shot results go out on.
            self._running = True
            log.info(f"[vop] started: {self._input_topic or '(no topic, on-demand)'} "
                     f"→ {self._output_topic}")
            return self._status()

    def stop(self) -> dict:
        """Stop this node's worker. Does NOT touch the subscription.

        Destroying a subscription while the node is still registered with the
        executor races the executor's own wait list and kills the spin thread
        with `InvalidHandle: cannot use Destroyable because destruction was
        requested` — which takes every subscription in the process with it,
        silently, because nothing catches it. The subscription is torn down by
        destroy_node() in utils.ros_lifecycle.dispose_node, after the node has
        been removed from the executor. Same order plugins/ocr.py uses.
        """
        # Flag first, lock second: a start() holding the lock will see the flag
        # as soon as it releases, instead of this call queueing behind it.
        self._stop_event.set()
        with self._lifecycle_lock:
            if self._worker and self._worker.is_alive():
                self._worker.join(timeout=3.0)
            self._worker = None
            self._running = False
            log.info(f"[vop] stopped: {self._input_topic or '(no topic)'}")
            return self._status()

    def _image_cb(self, msg: CompressedImage):
        now = time.monotonic()
        if now - self._last_inference_time < self._frame_interval:
            return
        self._last_inference_time = now
        # Drop old frame if queue full (no backpressure)
        try:
            self._frame_queue.put_nowait(msg.data)
        except queue.Full:
            try:
                self._frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._frame_queue.put_nowait(msg.data)
            except queue.Full:
                pass

    def _inference_worker(self):
        import cv2
        from plugins.vision_runtime import decode_detections

        _configure_cv2_threads(cv2)
        while not self._stop_event.is_set():
            try:
                jpeg_bytes = self._frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                self._process_frame(jpeg_bytes, cv2, decode_detections)
            except Exception as e:
                log.error(f"[vop] inference error: {e}", exc_info=True)
            finally:
                jpeg_bytes = None

    def _process_frame(self, jpeg_bytes, cv2_mod, decode_detections) -> bool:
        """Decode, infer, extract objects, and publish a single frame.

        Isolating per-frame buffers inside a dedicated call frame (and clearing
        references as soon as each stage finishes) guarantees zero retention of
        decoded BGR images or JPEG bytes across queue idle waits and zero
        overlap between consecutive frames.
        """
        started = time.time()
        frame = cv2_mod.imdecode(
            np.frombuffer(jpeg_bytes, np.uint8), cv2_mod.IMREAD_COLOR
        )
        jpeg_bytes = None
        if frame is None:
            return False
        outputs, meta = self._model.infer(frame)
        boxes, scores, classes = decode_detections(
            outputs, meta, self._confidence
        )
        outputs = None
        meta = None
        objects = self._extract_objects(boxes, scores, classes, frame)
        frame = None
        boxes = None
        scores = None
        classes = None
        self._publish_objects(objects, started)
        return True

    def _class_name(self, cls_id: int) -> str:
        """Resolve a class id through the engine's frozen vocabulary.

        vocab.json is written by the exporter from the same list, in the same
        order, that was baked into the weights. An id outside it stays numeric
        rather than becoming a confidently wrong word.
        """
        if 0 <= cls_id < len(self._vocabulary):
            return self._vocabulary[cls_id]
        return str(cls_id)

    def _extract_objects(self, boxes, scores, classes, frame) -> list:
        # `frame` is the decoded BGR array; a bare shape tuple is still
        # accepted (older callers and tests) and just yields no colour.
        pixels = frame if hasattr(frame, "shape") else None
        H, W = (pixels.shape if pixels is not None else frame)[:2]
        half_w, half_h = W / 2.0, H / 2.0
        objects = []
        for (x1, y1, x2, y2), score, cls_id in zip(boxes, scores, classes):
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            obj = {
                "name": self._class_name(int(cls_id)),
                "position": [
                    round(float((cx - half_w) / half_w), 3),
                    round(float((cy - half_h) / half_h), 3),
                ],
                "confidence": round(float(score), 2),
            }
            if self._publish_bbox:
                # The pixel box, which this loop has had all along and used to
                # throw away after computing the colour from it. A consumer that
                # wants to sample another aligned map (a depth frame, say) over
                # the object can only do it properly with the box: a centre point
                # gives it one small patch and no idea how big the thing is.
                obj["bbox"] = [round(float(v), 1) for v in (x1, y1, x2, y2)]
            if pixels is not None:
                # Colour of the box, so "the red ball" is answerable without
                # the model ever seeing pixels. Level-dependent — see color_block.
                obj.update(color_block(pixels, (x1, y1, x2, y2), self._publish_color))
            objects.append(obj)
        return objects

    def publish_objects(self, objects: list, started: Optional[float] = None):
        """Publish a detection payload. Used by the stream worker and by
        the one-shot photo actions, so both emit the same thing."""
        self._publish_objects(objects, started)

    def _publish_objects(self, objects: list, started: Optional[float] = None):
        self._detect_count += 1
        # `count` and `latency_ms` follow plugins/face.py: a consumer should not
        # have to len() the list to know whether anything was seen, and latency
        # is the number an operator actually watches. `timestamp` keeps its name
        # rather than becoming face's `ts` — renaming it would break every
        # existing reader of {topic}/objects for no gain.
        payload = {
            "timestamp": time.time(),
            "count": len(objects),
            "objects": objects,
        }
        if started is not None:
            # Measured from the start of processing this frame, not from its
            # arrival: queue wait is a function of the fps cap, not of how long
            # detection takes, and mixing them makes the number unreadable.
            payload["latency_ms"] = int((time.time() - started) * 1000)
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._pub.publish(msg)


# ── Plugin class ──────────────────────────────────────────────────────────────

class VideoObjectPerceptionPlugin:
    PREFIX = "vop"

    def __init__(self, plugin_cfg: dict, namespace: str, executor):
        self._namespace = namespace
        self._executor = executor
        # Kept whole for the image-source helpers, which read image_roots and
        # max_image_bytes straight from it (see plugins/image_input.py).
        self._plugin_cfg = dict(plugin_cfg or {})
        self._confidence = float(plugin_cfg.get("confidence", 0.43))
        self._fps = int(plugin_cfg.get("fps", 5))
        self._publish_bbox = bool(plugin_cfg.get("publish_bbox", True))
        self._publish_color = _color_level(plugin_cfg.get("publish_color"))
        self._model_name = canonical_model_name(plugin_cfg.get("model", DEFAULT_MODEL))
        self._vocabulary: list[str] = []      # filled from the bundle's vocab.json
        self._model = None  # lazy load
        self._model_loading = False
        self._model_load_error = None
        # The downloader's progress line while the engine bundle is being
        # fetched; None once it is in. Read by the "loading" replies below, so a
        # cold start reports how far along it is instead of a fixed sentence.
        self._model_load_status = None
        self._model_lock = threading.Lock()
        self._start_gen = 0
        self._active_start_gen = 0
        self._active_cancel_event: Optional[threading.Event] = None
        self._direct_cancel_events: set[threading.Event] = set()
        self._pending_start_key: Optional[str] = None
        self._loader_id = (
            f"{os.getpid()}:{os.environ.get('MCP_PORT', '15720')}:{uuid.uuid4().hex[:12]}"
        )
        self._nodes: dict[str, _VOPNode] = {}
        self._instance_configs: dict[str, dict] = {}  # per-instance config overrides
        # What the camera feeding each instance said about its optics
        # (`motus.camera/1`, arrives as `camera_info` on `start`). vop's
        # `position` is a **normalised** lateral offset, so without a field of
        # view it is a dimensionless number to everyone downstream; passing the
        # declaration on is what makes it an angle. Guarded by `_nodes_lock`.
        self._upstream_camera: dict[str, dict] = {}
        # Guards _nodes and _instance_configs. Every dispatch() runs on its own
        # ThreadingHTTPServer thread, so an unguarded read-modify-write of
        # _nodes can leave a started node unreachable — see
        # perception/README.md § "Plugin Concurrency". Never held across
        # node.start()/stop() or a model load.
        self._nodes_lock = threading.RLock()
        # A configured `classes` list cannot be honoured any more (the engine's
        # vocabulary is frozen). Remember that it was asked for, so info() and
        # the next dispatch can say so instead of pretending it took effect.
        self._rejected_classes: list[str] = list(plugin_cfg.get("classes") or [])
        if self._rejected_classes:
            log.warning(
                "[vop] ignoring configured classes %s — this build runs a "
                "TensorRT engine with a frozen vocabulary; see info action",
                self._rejected_classes,
            )
        # The engine is loaded lazily on the first start, but the card has to be
        # able to say what this build can detect before anyone starts it —
        # otherwise a freshly deployed robot shows a vop card with no classes
        # and no way to find out what it would find. Fetching just vocab.json
        # (~2 KB, pinned) in the background gives an honest answer within
        # seconds without blocking dispatch or touching the GPU.
        threading.Thread(target=self._prefetch_vocabulary, daemon=True,
                         name="vop_vocab_prefetch").start()

    def _prefetch_vocabulary(self):
        """Populate _vocabulary from vocab.json alone, without loading the engine.

        Never fatal: a robot with no route to COS keeps a working vop (the
        engine download at start has its own error path) and simply reports an
        unknown vocabulary until then.
        """
        try:
            from utils.model_downloader import (
                VOP_MODEL_BUNDLES, ensure_verified_bundle, require_models_subpath,
                select_bundle_family,
            )

            model_dir = require_models_subpath(
                os.environ.get("VOP_MODEL_DIR", "/models/vop")
            )
            key = select_bundle_family(VOP_MODEL_BUNDLES)
            entry = VOP_MODEL_BUNDLES[key]
            vocab_only = {n: m for n, m in entry["files"].items() if n == "vocab.json"}
            if not vocab_only:
                return
            paths = self._call_ensure_verified_bundle(
                ensure_verified_bundle,
                f"vop/{key}/vocab",
                model_dir,
                entry["base_url"],
                vocab_only,
                max_attempts=1,
                lock_name=f"vop/{key}",
            )
            vocab = self._read_vocab(paths.get("vocab.json"))
            if vocab and not self._vocabulary:
                self._vocabulary = vocab
                log.info(f"[vop] vocabulary available before load: {len(vocab)} classes")
        except Exception as exc:
            log.warning(f"[vop] could not prefetch vocabulary ({exc}); "
                        "info will report it as unknown until the engine loads")

    def _frozen_vocab_error(self, requested) -> str:
        """The one explanation both rejection paths give."""
        if self._vocabulary:
            head = ", ".join(self._vocabulary[:12])
            more = f" (+{len(self._vocabulary) - 12} more)" if len(self._vocabulary) > 12 else ""
            covers = f"The engine detects {len(self._vocabulary)} classes: {head}{more}. "
        else:
            # Never say "0 classes" — it reads as "this detects nothing", which
            # is wrong and alarming. The list simply is not known yet.
            covers = ("The engine's class list is not loaded yet, so it cannot be "
                      "listed here; start the card, or check the vop card's info. ")
        return (
            f"This build runs a prebuilt TensorRT engine whose open-vocabulary "
            f"class list was frozen when the engine was exported, so classes "
            f"cannot be changed at runtime. Requested: {list(requested)}. "
            f"{covers}"
            f"To detect something outside that list, rebuild the engine with "
            f"tools/export_vision_engines.py and republish the bundle."
        )

    def _ensure_model(
        self,
        *,
        cancel_event: Optional[threading.Event] = None,
        start_gen: Optional[int] = None,
        node_key: Optional[str] = None,
        input_topic: Optional[str] = None,
    ) -> Optional[_VOPNode]:
        def _is_cancelled() -> bool:
            if cancel_event is not None and cancel_event.is_set():
                return True
            if start_gen is not None and self._active_start_gen != start_gen:
                return True
            return False

        def _create_registered_node_locked() -> Optional[_VOPNode]:
            if node_key is None:
                return None
            existing = self._nodes.get(node_key)
            if existing is not None:
                return existing
            icfg = self._instance_configs.get(node_key, {})
            confidence = float(icfg.get("confidence", self._confidence))
            fps = int(icfg.get("fps", self._fps))
            publish_bbox = bool(icfg.get("publish_bbox", self._publish_bbox))
            publish_color = (
                _color_level(icfg["publish_color"])
                if "publish_color" in icfg
                else self._publish_color
            )
            suffix = node_key.replace("/", "_").replace("-", "_").lstrip("_")
            input_for_node = input_topic or None
            node = _VOPNode(
                input_for_node,
                self._model,
                confidence,
                fps,
                node_suffix=suffix,
                vocabulary=self._vocabulary,
                publish_bbox=publish_bbox,
                publish_color=publish_color,
            )
            self._executor.add_node(node)
            self._nodes[node_key] = node
            return node

        with self._nodes_lock:
            if _is_cancelled():
                raise _StartupCancelled("startup cancelled before model load")
            if self._model is not None:
                node = _create_registered_node_locked()
                if start_gen is not None and self._active_start_gen == start_gen:
                    self._model_loading = False
                    self._model_load_status = None
                    self._pending_start_key = None
                    self._active_cancel_event = None
                    self._active_start_gen = 0
                return node

        with self._model_lock:
            with self._nodes_lock:
                if _is_cancelled():
                    raise _StartupCancelled("startup cancelled before model load")
                if self._model is not None:
                    node = _create_registered_node_locked()
                    if start_gen is not None and self._active_start_gen == start_gen:
                        self._model_loading = False
                        self._model_load_status = None
                        self._pending_start_key = None
                        self._active_cancel_event = None
                        self._active_start_gen = 0
                    return node

            # No YOLO_CONFIG_DIR / TORCH_HOME setup any more: ultralytics is not
            # in this path at all — the engine is run directly through
            # utils.tensorrt_runtime. Only the cv2 repair below still matters,
            # because the decode and letterbox use it.

            # Fix broken system cv2 on Jetson (circular import in mat_wrapper)
            # and patch missing imshow for headless environments
            try:
                import cv2
                # Test if cv2 is functional
                _ = cv2.IMREAD_COLOR
            except (ImportError, AttributeError):
                import importlib.util, sys as _sys
                import glob as _glob
                # Find the .so directly
                _so_candidates = _glob.glob("/usr/lib/python*/dist-packages/cv2/python-*/cv2.cpython-*.so")
                if _so_candidates:
                    _spec = importlib.util.spec_from_file_location("cv2", _so_candidates[0])
                    _mod = importlib.util.module_from_spec(_spec)
                    _spec.loader.exec_module(_mod)
                    _sys.modules["cv2"] = _mod
                    import cv2
                else:
                    import cv2  # let it fail naturally

            if not hasattr(cv2, 'imshow'):
                cv2.imshow = lambda *a, **k: None
                cv2.waitKey = lambda *a, **k: 0
                cv2.destroyAllWindows = lambda *a, **k: None
            _configure_cv2_threads(cv2)

            from plugins.vision_runtime import VisionEngineSession

            session, vocab, provenance = self._load_engine_session(
                VisionEngineSession, cancel_event=cancel_event
            )
            # Atomically check cancellation and publish model + node registration
            # under _nodes_lock (never holding _nodes_lock across slow I/O or
            # node.start()). If cancelled in the final window, close the session
            # immediately without publishing _model or registering a node.
            cancelled_at_publish = False
            created_node: Optional[_VOPNode] = None
            with self._nodes_lock:
                if _is_cancelled():
                    cancelled_at_publish = True
                else:
                    self._model = session
                    # The engine's own metadata wins over the bundled vocab.json: it was
                    # written by the export that baked the classes into the weights, so
                    # it cannot be stale or out of order. vocab.json only covers an
                    # engine built without names.
                    self._vocabulary = self._model.class_names() or vocab
                    created_node = _create_registered_node_locked()
                    if start_gen is not None and self._active_start_gen == start_gen:
                        self._model_loading = False
                        self._model_load_status = None
                        self._pending_start_key = None
                        self._active_cancel_event = None
                        self._active_start_gen = 0
            if cancelled_at_publish:
                try:
                    close_fn = getattr(session, "close", None)
                    if callable(close_fn):
                        close_fn()
                except Exception:
                    pass
                session = None
                raise _StartupCancelled("startup cancelled before publishing model")

            if not self._vocabulary:
                log.warning("[vop] engine carries no class names and no vocab.json "
                            "was readable — detections will be labelled by index")
            plan_bytes = getattr(self._model, "plan_bytes", None)
            if plan_bytes is None:
                plan_bytes = provenance.get("plan_bytes")
            device_memory_size = getattr(self._model, "device_memory_size", None)
            log.info(
                "[vop] engine loaded: model=%s input=%s onnx_sha256=%s "
                "policy=%s engine_path=%s engine_sha256=%s plan_bytes=%s "
                "device_memory_size=%s trt_opt=%s trt_ws=%s confidence=%.3f vocab_len=%d",
                self._model_name,
                self._model.input_size,
                provenance.get("onnx_sha256", "prebuilt"),
                provenance.get("policy_digest", "prebuilt"),
                provenance.get("engine_path", ""),
                provenance.get("engine_sha256", "unknown"),
                plan_bytes,
                device_memory_size,
                provenance.get("opt_level", "prebuilt"),
                provenance.get("workspace_mb", "prebuilt"),
                self._confidence,
                len(self._vocabulary),
            )
            return created_node

    @staticmethod
    def _is_dev_shm_path(path: str) -> bool:
        norm = os.path.normpath(os.path.abspath(path))
        if norm == "/dev/shm" or norm.startswith("/dev/shm/"):
            return True
        real = os.path.realpath(norm)
        return real == "/dev/shm" or real.startswith("/dev/shm/")

    @staticmethod
    def _shm_cleanup_after() -> int:
        raw = os.environ.get("VOP_TRT_SHM_CLEANUP_AFTER", "10").strip()
        if not raw:
            return 10
        try:
            return int(raw)
        except ValueError:
            return 10

    @staticmethod
    def _shm_loader_ttl_seconds() -> float:
        raw = os.environ.get("VOP_TRT_SHM_LOADER_TTL_S", "1800").strip()
        if not raw:
            return 1800.0
        try:
            return max(0.0, float(raw))
        except ValueError:
            return 1800.0

    @staticmethod
    def _shm_batch_id() -> str:
        return os.environ.get("VOP_TRT_BATCH_ID", "").strip()

    @staticmethod
    def _min_trt_cache_free_bytes(onnx_bytes: int = 0) -> int:
        raw_bytes = os.environ.get("VOP_TRT_CACHE_MIN_FREE_BYTES", "").strip()
        if raw_bytes:
            try:
                return max(0, int(raw_bytes))
            except ValueError:
                pass
        raw_mb = os.environ.get("VOP_TRT_CACHE_MIN_FREE_MB", "").strip()
        if raw_mb:
            try:
                return max(0, int(raw_mb) << 20)
            except ValueError:
                pass
        return max(256 << 20, 2 * max(0, int(onnx_bytes or 0)))

    @staticmethod
    def _pid_is_dead(pid: int) -> bool:
        """Return True only when a non-PID-1 process is confirmed gone."""
        if pid <= 1:
            return False
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True
        except PermissionError:
            # Process exists (owned by another user).
            return False
        except OSError:
            return False

    @staticmethod
    def _loaders_path_for(engine_path: str) -> str:
        return f"{engine_path}.loaders.json"

    @staticmethod
    def _unlink_quiet(path: str) -> bool:
        try:
            os.unlink(path)
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            log.warning("[vop] could not unlink %s: %s", path, exc)
            return False

    @staticmethod
    def _is_enospc_error(exc: BaseException) -> bool:
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            return True
        text = str(exc).lower()
        return "no space left on device" in text or "enospc" in text

    @staticmethod
    def _format_root_cause(exc: BaseException) -> str:
        """Format an exception with its deepest root cause without retaining frames."""
        outer = f"{type(exc).__name__}: {exc}"
        cur = exc
        seen = {id(cur)}
        while True:
            nxt = getattr(cur, "__cause__", None)
            if nxt is None and not getattr(cur, "__suppress_context__", False):
                nxt = getattr(cur, "__context__", None)
            if nxt is None or id(nxt) in seen:
                break
            seen.add(id(nxt))
            cur = nxt
        if cur is exc:
            return outer
        root_text = f"{type(cur).__name__}: {cur}"
        if str(cur) and str(cur) in str(exc):
            return outer
        return f"{outer} (caused by {root_text})"

    @staticmethod
    def _call_ensure_vop_model(
        ensure_fn,
        model_dir: str,
        *,
        family: Optional[str] = None,
        progress_cb=None,
        max_attempts: int = 1,
    ) -> dict[str, str]:
        """Call ensure_vop_model passing optional kwargs supported by the callable."""
        try:
            params = inspect.signature(ensure_fn).parameters
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            params = {}
            has_varkw = False
        kwargs = {}
        if family is not None and (has_varkw or "family" in params):
            kwargs["family"] = family
        if has_varkw or "progress_cb" in params:
            kwargs["progress_cb"] = progress_cb
        if has_varkw or "max_attempts" in params:
            kwargs["max_attempts"] = max_attempts
        return ensure_fn(model_dir, **kwargs)

    @staticmethod
    def _call_ensure_verified_bundle(
        ensure_fn,
        name: str,
        model_dir: str,
        base_url,
        files: dict,
        *,
        progress_cb=None,
        max_attempts: int = 1,
        lock_name: Optional[str] = None,
    ) -> dict[str, str]:
        """Call ensure_verified_bundle passing optional kwargs supported by the callable."""
        try:
            params = inspect.signature(ensure_fn).parameters
            has_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            params = {}
            has_varkw = False
        kwargs = {}
        if progress_cb is not None and (has_varkw or "progress_cb" in params):
            kwargs["progress_cb"] = progress_cb
        if has_varkw or "max_attempts" in params:
            kwargs["max_attempts"] = max_attempts
        if lock_name is not None and (has_varkw or "lock_name" in params):
            kwargs["lock_name"] = lock_name
        return ensure_fn(name, model_dir, base_url, files, **kwargs)

    @staticmethod
    def _startup_retry_config() -> tuple[int, float, float]:
        """Return bounded (max_attempts, base_backoff_s, cap_backoff_s) from env."""
        raw_max = os.environ.get("VOP_STARTUP_RETRY_MAX", "").strip()
        try:
            parsed_max = int(raw_max) if raw_max else _DEFAULT_STARTUP_RETRY_MAX
            max_attempts = min(_MAX_STARTUP_RETRY_MAX, max(1, parsed_max))
        except ValueError:
            max_attempts = _DEFAULT_STARTUP_RETRY_MAX

        raw_base = os.environ.get("VOP_STARTUP_RETRY_BASE_S", "").strip()
        try:
            parsed_base = float(raw_base) if raw_base else _DEFAULT_STARTUP_RETRY_BASE_S
            if not math.isfinite(parsed_base):
                base_s = _DEFAULT_STARTUP_RETRY_BASE_S
            else:
                base_s = min(_MAX_STARTUP_RETRY_BACKOFF_S, max(0.0, parsed_base))
        except ValueError:
            base_s = _DEFAULT_STARTUP_RETRY_BASE_S

        raw_cap = os.environ.get("VOP_STARTUP_RETRY_CAP_S", "").strip()
        try:
            parsed_cap = float(raw_cap) if raw_cap else _DEFAULT_STARTUP_RETRY_CAP_S
            if not math.isfinite(parsed_cap):
                cap_s = _DEFAULT_STARTUP_RETRY_CAP_S
            else:
                cap_s = min(_MAX_STARTUP_RETRY_BACKOFF_S, max(0.0, parsed_cap))
        except ValueError:
            cap_s = _DEFAULT_STARTUP_RETRY_CAP_S
        return max_attempts, base_s, cap_s

    @staticmethod
    def _startup_backoff_seconds(attempt: int, base_s: float, cap_s: float) -> float:
        """Compute exponential backoff with cap-first saturation (never overflows)."""
        if not isinstance(base_s, (int, float)) or not math.isfinite(base_s):
            base_s = _DEFAULT_STARTUP_RETRY_BASE_S
        if not isinstance(cap_s, (int, float)) or not math.isfinite(cap_s):
            cap_s = _DEFAULT_STARTUP_RETRY_CAP_S
        base_s = min(_MAX_STARTUP_RETRY_BACKOFF_S, max(0.0, float(base_s)))
        cap_s = min(_MAX_STARTUP_RETRY_BACKOFF_S, max(0.0, float(cap_s)))
        if base_s <= 0.0 or cap_s <= 0.0:
            return 0.0
        delay = min(cap_s, base_s)
        steps = max(0, int(attempt) - 1)
        for _ in range(min(steps, 64)):
            if delay >= cap_s:
                return cap_s
            delay = min(cap_s, delay * 2.0)
        return delay

    @staticmethod
    def _wait_retry_backoff(
        delay_s: float, cancel_event: Optional[threading.Event]
    ) -> None:
        """Wait for exponential backoff while remaining immediately cancellable by stop()."""
        if cancel_event is not None and cancel_event.is_set():
            raise _StartupCancelled("startup cancelled by stop()")
        if delay_s > 0.0:
            if cancel_event is not None:
                if cancel_event.wait(delay_s):
                    raise _StartupCancelled("startup cancelled during retry backoff")
            else:
                time.sleep(delay_s)
        elif cancel_event is not None and cancel_event.is_set():
            raise _StartupCancelled("startup cancelled by stop()")

    @staticmethod
    def _acquire_flock_interruptible(
        lock_file,
        cancel_event: Optional[threading.Event],
        label: str,
        poll_s: float = _FLOCK_POLL_S,
    ) -> None:
        """Acquire exclusive flock via LOCK_NB + interruptible wait so stop() never hangs."""
        if fcntl is None:
            return
        logged_wait = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise _StartupCancelled(f"startup cancelled while waiting on {label}")
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise
                if not logged_wait:
                    log.info("[vop] waiting for lock %s (held by peer)...", label)
                    logged_wait = True
                if cancel_event is not None:
                    if cancel_event.wait(poll_s):
                        raise _StartupCancelled(
                            f"startup cancelled while waiting on {label}"
                        )
                else:
                    time.sleep(poll_s)

    @staticmethod
    def _inspect_engine_cache(
        engine_path: str,
        expected_onnx_sha256: str,
        expected_trt_version: str,
        *,
        expected_policy_digest: str,
    ) -> tuple[str, Optional[dict]]:
        """Classify cached TRT engine as ('valid', meta), ('missing', None), or
        ('corrupt', None). Transient read OSError (e.g. EIO) is propagated so
        temporary filesystem errors never wipe healthy cache or .loaders.json."""
        from utils.trt_onnx_builder import meta_path_for, sha256_file

        meta_path = meta_path_for(engine_path)
        engine_stat = None
        meta_stat = None
        try:
            engine_stat = os.stat(engine_path)
        except FileNotFoundError:
            engine_stat = None
        try:
            meta_stat = os.stat(meta_path)
        except FileNotFoundError:
            meta_stat = None

        if engine_stat is None and meta_stat is None:
            return "missing", None
        if engine_stat is None or meta_stat is None:
            return "corrupt", None
        if not os.path.isfile(engine_path) or not os.path.isfile(meta_path):
            return "corrupt", None

        try:
            with open(meta_path, encoding="utf-8") as handle:
                meta = json.load(handle)
        except FileNotFoundError:
            return "missing", None
        except ValueError:
            return "corrupt", None

        if not isinstance(meta, dict):
            return "corrupt", None
        if meta.get("onnx_sha256") != expected_onnx_sha256:
            return "corrupt", None
        if meta.get("trt_version") != expected_trt_version:
            return "corrupt", None
        if meta.get("policy_digest") != expected_policy_digest:
            return "corrupt", None
        expected_bytes = meta.get("engine_bytes")
        expected_sha = meta.get("engine_sha256")
        if not isinstance(expected_bytes, int) or expected_bytes <= 0 or not expected_sha:
            return "corrupt", None
        if engine_stat.st_size != expected_bytes:
            return "corrupt", None

        try:
            _, actual_sha = sha256_file(engine_path)
        except FileNotFoundError:
            return "missing", None
        if actual_sha != expected_sha:
            return "corrupt", None
        return "valid", meta

    @classmethod
    def _cleanup_engine_cache_artifacts(
        cls, target_dir: str, target_engine: str
    ) -> None:
        """Purge corrupt/partial engine, metadata, loaders, and engine-owned
        temp files under build.lock.

        Never unlinks ``build.lock`` or unrelated / ``*.part`` files.
        """
        from utils.trt_onnx_builder import meta_path_for

        cls._unlink_quiet(target_engine)
        cls._unlink_quiet(meta_path_for(target_engine))
        cls._unlink_quiet(cls._loaders_path_for(target_engine))
        engine_base = os.path.basename(target_engine)
        prefixes = (engine_base, f".{engine_base}")
        if not target_dir or not os.path.isdir(target_dir):
            return
        try:
            entries = os.listdir(target_dir)
        except OSError:
            return
        for name in entries:
            if name.endswith(".lock") or ".tmp." not in name:
                continue
            if not any(name.startswith(p) for p in prefixes):
                continue
            path = os.path.join(target_dir, name)
            if os.path.isfile(path):
                cls._unlink_quiet(path)

    @classmethod
    def _unlink_corrupt_bundle_file_locked(
        cls,
        model_dir: str,
        lock_key: str,
        filename: str,
        metadata: dict,
        cancel_event: Optional[threading.Event] = None,
    ) -> bool:
        """Re-verify corruption under the unified bundle lock before unlinking.

        Never unlinks valid files and never unlinks on transient read OSError (EIO).
        """
        from utils.model_downloader import _inspect_pinned_file

        if not model_dir or not os.path.isdir(model_dir):
            return False
        lock_path = os.path.join(model_dir, f".{lock_key.replace('/', '_')}.lock")
        target = os.path.join(model_dir, filename)
        with open(lock_path, "a+b") as lock_file:
            cls._acquire_flock_interruptible(lock_file, cancel_event, lock_path)
            try:
                state = _inspect_pinned_file(target, metadata)
                if state == "corrupt":
                    return cls._unlink_quiet(target)
                return False
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _record_shm_loader_and_maybe_cleanup(
        self, shared_dir: str, shared_engine: str, engine_sha256: str
    ) -> bool:
        """Record a successful deserialization from /dev/shm cache and unlink
        the cached .engine + .meta.json once VOP_TRT_SHM_CLEANUP_AFTER live
        unique loaders in the same batch have finished. Must be called while
        holding build.lock.

        Guards against stale cross-job records by pruning dead PIDs (pid != 1
        with ProcessLookupError) and expired entries (> VOP_TRT_SHM_LOADER_TTL_S),
        scoping by VOP_TRT_BATCH_ID when set, and skipping auto-cleanup when
        running as pid == 1 without VOP_TRT_BATCH_ID (cannot prove cross-job
        liveness without --pid=host). Any bookkeeping/unlink I/O error is logged
        as a warning and never fails an already-deserialized session.
        """
        from utils.trt_onnx_builder import _atomic_write_json, meta_path_for

        cleanup_after = self._shm_cleanup_after()
        if cleanup_after <= 0 or not self._is_dev_shm_path(shared_dir):
            return False

        cur_pid = os.getpid()
        batch_id = self._shm_batch_id()
        if cur_pid == 1 and not batch_id:
            log.info(
                "[vop] skipping /dev/shm TRT auto-cleanup for %s "
                "(pid==1 without VOP_TRT_BATCH_ID cannot distinguish cross-job loaders)",
                shared_engine,
            )
            return False

        ttl_s = self._shm_loader_ttl_seconds()
        now = time.time()
        loaders_path = self._loaders_path_for(shared_engine)

        try:
            raw_entries: list[dict] = []
            if os.path.isfile(loaders_path):
                try:
                    with open(loaders_path, encoding="utf-8") as handle:
                        data = json.load(handle)
                    if (
                        isinstance(data, dict)
                        and data.get("engine_sha256") == engine_sha256
                        and isinstance(data.get("loaders"), list)
                    ):
                        raw_entries = [x for x in data["loaders"] if isinstance(x, dict)]
                except (OSError, ValueError) as exc:
                    log.warning("[vop] ignoring unreadable loaders file %s: %s", loaders_path, exc)
                    raw_entries = []

            kept_by_id: dict[str, dict] = {}
            for rec in raw_entries:
                rec_id = str(rec.get("loader_id") or "").strip()
                if not rec_id:
                    continue
                try:
                    rec_pid = int(rec.get("pid", 0))
                    rec_ts = float(rec.get("created_at", 0.0))
                except (TypeError, ValueError):
                    continue
                rec_batch = str(rec.get("batch_id") or "").strip()
                if ttl_s > 0.0 and (now - rec_ts) > ttl_s:
                    continue
                if self._pid_is_dead(rec_pid):
                    continue
                if batch_id:
                    if rec_batch != batch_id:
                        continue
                else:
                    if rec_batch or rec_pid <= 1:
                        continue
                kept_by_id[rec_id] = {
                    "loader_id": rec_id,
                    "pid": rec_pid,
                    "created_at": rec_ts,
                    "batch_id": rec_batch,
                }

            kept_by_id[self._loader_id] = {
                "loader_id": self._loader_id,
                "pid": cur_pid,
                "created_at": now,
                "batch_id": batch_id,
            }
            active_loaders = list(kept_by_id.values())

            if len(active_loaders) >= cleanup_after:
                removed_engine = self._unlink_quiet(shared_engine)
                removed_meta = self._unlink_quiet(meta_path_for(shared_engine))
                self._unlink_quiet(loaders_path)
                if removed_engine or removed_meta:
                    log.info(
                        "[vop] freed /dev/shm TRT cache after %d/%d loaders: %s",
                        len(active_loaders), cleanup_after, shared_engine,
                    )
                    return True
                log.warning(
                    "[vop] /dev/shm TRT cache cleanup triggered after %d/%d loaders "
                    "but neither engine nor meta was unlinked: %s",
                    len(active_loaders), cleanup_after, shared_engine,
                )
                return False

            _atomic_write_json(
                loaders_path,
                {"engine_sha256": engine_sha256, "loaders": active_loaders},
            )
            return False
        except Exception as exc:
            log.warning(
                "[vop] /dev/shm loader bookkeeping/cleanup failed for %s (%s); "
                "continuing with loaded session",
                shared_engine, exc,
            )
            return False

    @classmethod
    def _resolve_trt_cache_dir(
        cls,
        cache_key: str,
        model_dir: str,
        *,
        min_free_bytes: Optional[int] = None,
    ) -> str:
        """Select shared /dev/shm cache dir (for --ipc=host multi-container reuse),
        verifying writability AND available filesystem space via ``os.statvfs``,
        falling back to container-local ``model_dir`` if unavailable or too small."""
        explicit = os.environ.get("VOP_TRT_CACHE_DIR", "").strip()
        candidates = [explicit] if explicit else [f"/dev/shm/vop_trt_cache_{cache_key}"]
        required_bytes = (
            max(0, int(min_free_bytes))
            if min_free_bytes is not None
            else cls._min_trt_cache_free_bytes(0)
        )
        for candidate in candidates:
            if not candidate:
                continue
            try:
                os.makedirs(candidate, exist_ok=True)
                probe = os.path.join(
                    candidate, f".probe.{os.getpid()}.{threading.get_ident()}"
                )
                with open(probe, "wb") as handle:
                    handle.write(b"1")
                os.unlink(probe)
                st = os.statvfs(candidate)
                avail_bytes = int(st.f_bavail) * int(st.f_frsize)
                if avail_bytes < required_bytes:
                    log.warning(
                        "[vop] TRT cache dir %s has insufficient free space "
                        "(%.1f MiB < %.1f MiB required); falling back to %s",
                        candidate,
                        avail_bytes / (1024 * 1024),
                        required_bytes / (1024 * 1024),
                        model_dir,
                    )
                    continue
                return candidate
            except OSError as exc:
                log.warning(
                    "[vop] TRT cache dir %s unavailable (%s); falling back to %s",
                    candidate, exc, model_dir,
                )
        os.makedirs(model_dir, exist_ok=True)
        return model_dir

    @classmethod
    def _resolve_prebuilt_load_lock_path(cls, engine_path: str) -> str:
        """Pick a lockfile for serializing prebuilt .engine deserialization with
        strict ZERO /dev/shm dependency under ALL env overrides:

        1. ``VOP_TRT_LOAD_LOCK_DIR`` (explicit writable disk lock dir, rejected if under /dev/shm)
        2. Engine's own directory (``model_dir``) when writable and not under /dev/shm
        3. ``TMPDIR`` env var (filtered directly without calling ``tempfile.gettempdir()``,
           which would probe ``/dev/shm`` via ``os.open`` before filtering)
        4. ``/tmp`` / ``/var/tmp`` non-/dev/shm fallbacks
        """
        def _iter_candidates():
            explicit_lock_dir = os.environ.get("VOP_TRT_LOAD_LOCK_DIR", "").strip()
            if explicit_lock_dir:
                yield os.path.join(explicit_lock_dir, "vop_trt_prebuilt_load.lock")
            yield os.path.join(os.path.dirname(os.path.abspath(engine_path)), "load.lock")
            tmpdir_env = os.environ.get("TMPDIR", "").strip()
            if tmpdir_env:
                yield os.path.join(tmpdir_env, "vop_trt_prebuilt_load.lock")
            yield os.path.join("/tmp", "vop_trt_prebuilt_load.lock")
            yield os.path.join("/var/tmp", "vop_trt_prebuilt_load.lock")

        seen: set[str] = set()
        for candidate in _iter_candidates():
            norm = os.path.normpath(os.path.abspath(candidate))
            if norm in seen:
                continue
            seen.add(norm)
            if cls._is_dev_shm_path(norm):
                log.warning(
                    "[vop] ignoring /dev/shm prebuilt lock candidate %s "
                    "(prebuilt path forbids /dev/shm)",
                    candidate,
                )
                continue
            try:
                parent = os.path.dirname(norm)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(norm, "a+b"):
                    pass
                return norm
            except OSError:
                continue
        raise OSError(f"no writable non-/dev/shm lock path available for prebuilt engine {engine_path}")

    def _deserialize_serialized(
        self,
        session_cls,
        engine_path: str,
        *,
        verify_meta: Optional[dict] = None,
        bundle_lock_dir: Optional[str] = None,
        bundle_lock_key: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ):
        """Deserialize a prebuilt/explicit .engine under a cross-container lock
        so multi-container startups never hit concurrent CUDA load spikes.

        Uses interruptible LOCK_NB waiting so stop() cancels promptly. If
        deserialization fails and ``verify_meta`` is supplied, re-verifies
        the engine file's size & SHA-256: confirmed corrupt files are unlinked
        under the unified bundle lock while verified healthy files (or
        transient read OSError/EIO) are kept intact. Never unlinks ``load.lock``.
        """
        lock_path = self._resolve_prebuilt_load_lock_path(engine_path)
        with open(lock_path, "a+b") as lock_file:
            log.info(f"[vop] acquiring TRT prebuilt load lock: {lock_path}")
            self._acquire_flock_interruptible(lock_file, cancel_event, lock_path)
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise _StartupCancelled("startup cancelled before prebuilt deserialize")
                log.info(f"[vop] deserializing prebuilt engine (serialized): {engine_path}")
                session = None
                try:
                    session = session_cls(engine_path)
                except Exception as deser_exc:
                    if session is not None:
                        try:
                            close_fn = getattr(session, "close", None)
                            if callable(close_fn):
                                close_fn()
                        except Exception:
                            pass
                        session = None
                    if verify_meta is not None:
                        from utils.model_downloader import _inspect_pinned_file

                        try:
                            state = _inspect_pinned_file(engine_path, verify_meta)
                        except OSError as io_exc:
                            log.warning(
                                "[vop] transient I/O error re-verifying prebuilt engine %s "
                                "after deserialize error (%s); preserving engine",
                                engine_path, str(io_exc),
                            )
                            state = "io_error"
                        if state == "corrupt":
                            log.warning(
                                "[vop] prebuilt engine %s failed integrity check after "
                                "deserialize error (%s); unlinking corrupt engine for retry",
                                engine_path, self._format_root_cause(deser_exc),
                            )
                            if bundle_lock_dir and bundle_lock_key:
                                self._unlink_corrupt_bundle_file_locked(
                                    bundle_lock_dir,
                                    bundle_lock_key,
                                    os.path.basename(engine_path),
                                    verify_meta,
                                    cancel_event=cancel_event,
                                )
                            else:
                                self._unlink_quiet(engine_path)
                        elif state == "valid":
                            log.warning(
                                "[vop] prebuilt deserialize failed on verified healthy "
                                "engine %s (%s); keeping shared engine intact",
                                engine_path, self._format_root_cause(deser_exc),
                            )
                    raise
                if cancel_event is not None and cancel_event.is_set():
                    try:
                        close_fn = getattr(session, "close", None)
                        if callable(close_fn):
                            close_fn()
                    except Exception:
                        pass
                    session = None
                    raise _StartupCancelled("startup cancelled after prebuilt deserialize")
                return session
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _copy_file_atomic(src: str, dst: str, expected_sha256: Optional[str] = None) -> None:
        from utils.trt_onnx_builder import sha256_file

        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f"{dst}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
        try:
            with open(src, "rb") as fin, open(tmp, "wb") as fout:
                shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                fout.flush()
                os.fsync(fout.fileno())
            if expected_sha256 is not None:
                _, actual_sha = sha256_file(tmp)
                if actual_sha != expected_sha256:
                    raise ValueError(
                        f"copied file SHA256 mismatch for {dst}: "
                        f"expected {expected_sha256}, got {actual_sha}"
                    )
            os.chmod(tmp, 0o644)
            os.replace(tmp, dst)
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise

    @staticmethod
    def _run_trt_onnx_builder(onnx_path: str, engine_path: str, onnx_sha256: str) -> None:
        """Build TensorRT engine in an isolated subprocess so builder RAM is freed on exit."""
        from utils.trt_onnx_builder import resolve_build_policy

        policy = resolve_build_policy(fp16=True)
        perception_root = str(Path(__file__).resolve().parents[1])
        cmd = [
            sys.executable,
            "-m",
            "utils.trt_onnx_builder",
            "--onnx",
            str(onnx_path),
            "--engine",
            str(engine_path),
            "--onnx-sha256",
            str(onnx_sha256),
            "--fp16" if policy["fp16"] else "--no-fp16",
            "--tf32" if policy["tf32"] else "--no-tf32",
            "--workspace-mb",
            str(policy["workspace_mb"]),
            "--opt-level",
            str(policy["opt_level"]),
            "--fp32-policy",
            str(policy["fp32_policy_version"]),
        ]
        log.info("[vop] spawning isolated TRT builder subprocess: %s", " ".join(cmd))
        proc = subprocess.run(
            cmd,
            cwd=perception_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if proc.stdout:
            for line in proc.stdout.splitlines():
                log.info("[vop][trt_builder] %s", line)
        if proc.returncode != 0:
            tail = "\n".join((proc.stdout or "").splitlines()[-20:])
            if (
                proc.returncode == errno.ENOSPC
                or "no space left on device" in tail.lower()
                or "enospc" in tail.lower()
            ):
                raise OSError(
                    errno.ENOSPC,
                    f"TRT ONNX builder ran out of space writing {engine_path}: {tail}",
                )
            raise RuntimeError(
                f"TRT ONNX builder subprocess failed (exit={proc.returncode}): {tail}"
            )

    def _ensure_local_vocab(
        self, key: str, entry: dict, model_dir: str, shared_vocab: str
    ) -> Optional[str]:
        """Ensure vocab.json is in model_dir without downloading detector.onnx."""
        from utils.model_downloader import _file_matches, ensure_verified_bundle

        vocab_meta = entry["files"].get("vocab.json")
        if not vocab_meta:
            return None
        local_vocab = os.path.join(model_dir, "vocab.json")
        if _file_matches(local_vocab, vocab_meta):
            return local_vocab
        if (
            os.path.abspath(shared_vocab) != os.path.abspath(local_vocab)
            and _file_matches(shared_vocab, vocab_meta)
        ):
            self._copy_file_atomic(shared_vocab, local_vocab, vocab_meta["sha256"])
            return local_vocab
        paths = self._call_ensure_verified_bundle(
            ensure_verified_bundle,
            f"vop/{key}/vocab",
            model_dir,
            entry["base_url"],
            {"vocab.json": vocab_meta},
            max_attempts=1,
            lock_name=f"vop/{key}",
        )
        return paths.get("vocab.json")

    def _load_engine_session(
        self, session_cls, *, cancel_event: Optional[threading.Event] = None
    ):
        """Resolve (or serially build from ONNX) and deserialize VisionEngineSession.

        Every container independently deserializes its own TensorRT engine and
        CUDA context via ``session_cls`` (no cross-container inference proxy or
        shared CUDA context). For ONNX-backed bundles (e.g. JP6.1 461c),
        acquires a shared lock across leader build / follower cache reuse AND
        direct deserialization from the verified cache path (zero local
        overlayfs copy), then releases ephemeral ``/dev/shm`` cache files once
        all expected loaders finish. Prebuilt ``.engine`` bundles also serialize
        deserialization and require no ``/dev/shm`` engine storage.

        Transient startup errors (init I/O, download, SHA-256 verification, TRT
        build, or deserialize) are retried with bounded exponential backoff,
        releasing cross-container locks before sleeping so healthy peers can
        relay the build/cache cleanly.
        """
        own_event = cancel_event is None
        effective_cancel = cancel_event if cancel_event is not None else threading.Event()
        if own_event:
            with self._nodes_lock:
                self._direct_cancel_events.add(effective_cancel)
        try:
            return self._load_engine_session_with_retries(
                session_cls, cancel_event=effective_cancel
            )
        finally:
            if own_event:
                with self._nodes_lock:
                    self._direct_cancel_events.discard(effective_cancel)

    def _load_engine_session_with_retries(
        self, session_cls, *, cancel_event: threading.Event
    ):
        max_attempts, base_s, cap_s = self._startup_retry_config()
        started_at = time.monotonic()

        configured = (self._model_name or "").strip()
        if configured.endswith(".engine") and os.path.isfile(configured):
            last_summary = ""
            for attempt in range(1, max_attempts + 1):
                if cancel_event.is_set():
                    raise _StartupCancelled("startup cancelled before configured engine load")
                failed_summary = ""
                try:
                    vocab = self._read_vocab(
                        os.path.join(os.path.dirname(configured), "vocab.json")
                    )
                    log.info(f"[vop] loading configured engine: {configured}")
                    session = self._deserialize_serialized(
                        session_cls, configured, cancel_event=cancel_event
                    )
                    return session, vocab, {"engine_path": configured}
                except _StartupCancelled:
                    raise
                except Exception as exc:
                    failed_summary = self._format_root_cause(exc)
                    if exc.__traceback__ is not None:
                        traceback.clear_frames(exc.__traceback__)
                # Exception object is now out of scope; drop failed frames before retry.
                gc.collect()
                last_summary = failed_summary
                elapsed = time.monotonic() - started_at
                if attempt >= max_attempts:
                    log.error(
                        "[vop] startup failed after %d/%d attempts in %.2fs "
                        "(stage=deserialize, path=%s): %s",
                        attempt, max_attempts, elapsed, configured, failed_summary,
                    )
                    raise RuntimeError(
                        f"VOP startup failed after {attempt}/{max_attempts} attempts "
                        f"in {elapsed:.1f}s (stage=deserialize): {failed_summary}"
                    )
                delay = self._startup_backoff_seconds(attempt, base_s, cap_s)
                self._model_load_status = (
                    f"正在重试加载引擎 ({attempt + 1}/{max_attempts}) …"
                )
                log.warning(
                    "[vop] configured engine deserialize failed on attempt %d/%d "
                    "in %.2fs (%s); retrying in %.2fs",
                    attempt, max_attempts, elapsed, failed_summary, delay,
                )
                self._wait_retry_backoff(delay, cancel_event)
            raise RuntimeError(f"VOP startup failed: {last_summary}")

        from utils.model_downloader import (
            VOP_MODEL_BUNDLES,
            _inspect_pinned_file,
            ensure_vop_model,
            require_models_subpath,
            select_bundle_family,
        )
        from utils.model_progress import fetch_status

        # Deterministic validation & bundle lookup stay outside the retry loop
        # (fail fast, never clean up a rejected VOP_MODEL_DIR).
        key = select_bundle_family(VOP_MODEL_BUNDLES)
        entry = VOP_MODEL_BUNDLES[key]
        files = entry["files"]
        model_dir = require_models_subpath(
            os.environ.get("VOP_MODEL_DIR", "/models/vop")
        )

        # Prebuilt `.engine` bundle (e.g. JP5.11 or future prebuilt JP6.1):
        # zero /dev/shm usage; bounded retries + unified lock corruption purge +
        # serialized interruptible deserialization across containers.
        if any(name.endswith(".engine") for name in files):
            last_summary = ""
            last_stage = "download"
            for attempt in range(1, max_attempts + 1):
                if cancel_event.is_set():
                    raise _StartupCancelled("startup cancelled before prebuilt bundle load")
                stage = "download"
                failed_summary = ""
                try:
                    engine_path, vocab = self._resolve_engine(
                        model_dir=model_dir, max_attempts=1
                    )
                    if cancel_event.is_set():
                        raise _StartupCancelled("startup cancelled after prebuilt download")
                    engine_meta = files.get(os.path.basename(engine_path))
                    stage = "deserialize"
                    log.info(f"[vop] loading prebuilt engine: {engine_path}")
                    session = self._deserialize_serialized(
                        session_cls,
                        engine_path,
                        verify_meta=engine_meta,
                        bundle_lock_dir=model_dir,
                        bundle_lock_key=f"vop/{key}",
                        cancel_event=cancel_event,
                    )
                    return session, vocab, {"engine_path": engine_path}
                except _StartupCancelled:
                    raise
                except Exception as exc:
                    failed_summary = self._format_root_cause(exc)
                    if exc.__traceback__ is not None:
                        traceback.clear_frames(exc.__traceback__)
                gc.collect()
                last_summary = failed_summary
                last_stage = stage
                elapsed = time.monotonic() - started_at
                if attempt >= max_attempts:
                    log.error(
                        "[vop] prebuilt startup failed after %d/%d attempts in %.2fs "
                        "(stage=%s): %s",
                        attempt, max_attempts, elapsed, stage, failed_summary,
                    )
                    raise RuntimeError(
                        f"VOP startup failed after {attempt}/{max_attempts} attempts "
                        f"in {elapsed:.1f}s (stage={stage}): {failed_summary}"
                    )
                delay = self._startup_backoff_seconds(attempt, base_s, cap_s)
                self._model_load_status = (
                    f"正在重试启动 ({stage}, {attempt + 1}/{max_attempts}) …"
                )
                log.warning(
                    "[vop] prebuilt startup failed on attempt %d/%d in %.2fs "
                    "(stage=%s, error=%s); retrying in %.2fs",
                    attempt, max_attempts, elapsed, stage, failed_summary, delay,
                )
                self._wait_retry_backoff(delay, cancel_event)
            raise RuntimeError(
                f"VOP startup failed (stage={last_stage}): {last_summary}"
            )

        onnx_items = [(n, m) for n, m in files.items() if n.endswith(".onnx")]
        if not onnx_items:
            raise RuntimeError(
                f"VOP_MODEL_BUNDLES[{key!r}] contains neither .engine nor .onnx: "
                f"{sorted(files)}"
            )

        onnx_name, onnx_meta = onnx_items[0]
        onnx_sha256 = onnx_meta["sha256"]
        onnx_sha12 = onnx_sha256[:12]
        vocab_meta = files.get("vocab.json")

        from utils.tensorrt_runtime import tensorrt_version
        from utils.trt_onnx_builder import (
            compute_build_policy_digest,
            resolve_build_policy,
        )

        trt_ver = tensorrt_version()
        trt_tag = re.sub(r"[^0-9A-Za-z._-]+", "_", trt_ver).strip("_") or "unknown"
        policy = resolve_build_policy(fp16=True)
        policy_digest = compute_build_policy_digest(
            onnx_sha256,
            trt_ver,
            fp16=policy["fp16"],
            tf32=policy["tf32"],
            opt_level=policy["opt_level"],
            workspace_mb=policy["workspace_mb"],
            fp32_policy_version=policy["fp32_policy_version"],
        )
        cache_key = f"{onnx_sha12}_{policy_digest}"
        engine_filename = f"detector_{onnx_sha12}_trt{trt_tag}_p{policy_digest}.engine"
        min_free_bytes = self._min_trt_cache_free_bytes(onnx_meta.get("size", 0))
        onnx_use_lock_path = os.path.join(model_dir, f".{onnx_name}.use.lock")

        progress_cb, _ = fetch_status(
            lambda text: setattr(self, "_model_load_status", text), "vop-461c"
        )

        def _try_unlink_unused_onnx(onnx_path: str) -> None:
            """Unlink temporary ONNX only when no concurrent builder holds LOCK_SH."""
            if not os.path.isfile(onnx_path):
                return
            try:
                with open(onnx_use_lock_path, "a+b") as use_lock:
                    if fcntl is not None:
                        try:
                            fcntl.flock(use_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except OSError as exc:
                            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                                log.info(
                                    "[vop] deferring temporary ONNX cleanup for %s "
                                    "(in use by concurrent builder)",
                                    onnx_path,
                                )
                                return
                            raise
                    try:
                        if os.path.isfile(onnx_path):
                            os.unlink(onnx_path)
                            log.info(
                                f"[vop] removed temporary ONNX after verified build: {onnx_path}"
                            )
                    finally:
                        if fcntl is not None:
                            fcntl.flock(use_lock.fileno(), fcntl.LOCK_UN)
            except OSError as exc:
                log.warning(f"[vop] could not remove temporary ONNX {onnx_path}: {exc}")

        def _single_attempt_in_dir(target_dir: str, stage_ref: list[str]):
            stage_ref[0] = "init"
            os.makedirs(target_dir, exist_ok=True)
            target_engine = os.path.join(target_dir, engine_filename)
            target_vocab = os.path.join(target_dir, "vocab.json")
            lock_path = os.path.join(target_dir, "build.lock")
            shm_cleaned = False

            # Never unlink build.lock so waiting containers stay on the same inode.
            with open(lock_path, "a+b") as lock_file:
                log.info(f"[vop] acquiring TRT build/load lock: {lock_path}")
                self._acquire_flock_interruptible(lock_file, cancel_event, lock_path)
                try:
                    if cancel_event.is_set():
                        raise _StartupCancelled("startup cancelled while waiting on build.lock")

                    stage_ref[0] = "verify"
                    cache_state, meta = self._inspect_engine_cache(
                        target_engine,
                        onnx_sha256,
                        trt_ver,
                        expected_policy_digest=policy_digest,
                    )
                    if cache_state != "valid":
                        # Purge ONLY on confirmed corruption (never on transient read EIO,
                        # which propagated out of _inspect_engine_cache above).
                        if cache_state == "corrupt":
                            self._cleanup_engine_cache_artifacts(target_dir, target_engine)
                        log.info(
                            "[vop] TRT cache %s in %s (onnx=%s, trt=%s, policy=%s); "
                            "leader downloading ONNX and building engine",
                            cache_state, target_dir, onnx_sha12, trt_ver, policy_digest,
                        )
                        stage_ref[0] = "download"
                        paths = self._call_ensure_vop_model(
                            ensure_vop_model,
                            model_dir,
                            family=key,
                            progress_cb=progress_cb,
                            max_attempts=1,
                        )
                        if cancel_event.is_set():
                            raise _StartupCancelled("startup cancelled after ONNX download")

                        stage_ref[0] = "verify"
                        onnx_path = paths[onnx_name]
                        vocab_path = paths.get("vocab.json")
                        onnx_state = _inspect_pinned_file(onnx_path, onnx_meta)
                        if onnx_state != "valid":
                            if onnx_state == "corrupt":
                                self._unlink_corrupt_bundle_file_locked(
                                    model_dir,
                                    f"vop/{key}",
                                    onnx_name,
                                    onnx_meta,
                                    cancel_event=cancel_event,
                                )
                            raise ValueError(
                                f"downloaded ONNX failed size/SHA256 verification "
                                f"(state={onnx_state}): {onnx_path}"
                            )
                        if vocab_meta and vocab_path:
                            vocab_state = _inspect_pinned_file(vocab_path, vocab_meta)
                            if vocab_state != "valid":
                                if vocab_state == "corrupt":
                                    self._unlink_corrupt_bundle_file_locked(
                                        model_dir,
                                        f"vop/{key}",
                                        "vocab.json",
                                        vocab_meta,
                                        cancel_event=cancel_event,
                                    )
                                raise ValueError(
                                    f"downloaded vocab failed size/SHA256 verification "
                                    f"(state={vocab_state}): {vocab_path}"
                                )

                        if (
                            vocab_path
                            and os.path.isfile(vocab_path)
                            and os.path.abspath(vocab_path) != os.path.abspath(target_vocab)
                        ):
                            self._copy_file_atomic(
                                vocab_path,
                                target_vocab,
                                vocab_meta.get("sha256") if vocab_meta else None,
                            )

                        if cancel_event.is_set():
                            raise _StartupCancelled("startup cancelled before TRT build")

                        self._unlink_quiet(self._loaders_path_for(target_engine))
                        stage_ref[0] = "build"
                        self._model_load_status = "正在构建 TensorRT 引擎 …"
                        # Hold shared reader lock on detector.onnx while TRT builder reads it
                        # so no concurrent container can unlink shared ONNX mid-build.
                        with open(onnx_use_lock_path, "a+b") as use_lock:
                            if fcntl is not None:
                                fcntl.flock(use_lock.fileno(), fcntl.LOCK_SH)
                            try:
                                self._run_trt_onnx_builder(onnx_path, target_engine, onnx_sha256)
                            except Exception:
                                # Clean ALL partial/dirty engine artifacts before releasing
                                # build.lock so the next container can relay cleanly.
                                self._cleanup_engine_cache_artifacts(target_dir, target_engine)
                                raise
                            finally:
                                if fcntl is not None:
                                    fcntl.flock(use_lock.fileno(), fcntl.LOCK_UN)

                        stage_ref[0] = "verify"
                        post_state, meta = self._inspect_engine_cache(
                            target_engine,
                            onnx_sha256,
                            trt_ver,
                            expected_policy_digest=policy_digest,
                        )
                        if post_state != "valid" or meta is None:
                            self._cleanup_engine_cache_artifacts(target_dir, target_engine)
                            raise RuntimeError(
                                f"built TRT engine failed cache validation "
                                f"(state={post_state}): {target_engine}"
                            )
                        # Free temporary ONNX (~112 MB) only if no other builder is reading it.
                        _try_unlink_unused_onnx(onnx_path)
                    else:
                        log.info(
                            "[vop] follower reusing verified TRT engine cache %s "
                            "(sha256=%s, policy=%s, skipping ONNX download & build)",
                            target_engine, meta["engine_sha256"][:12], policy_digest,
                        )
                        stage_ref[0] = "download"
                        vocab_path = self._ensure_local_vocab(
                            key, entry, model_dir, target_vocab
                        )
                        if vocab_meta and vocab_path:
                            vocab_state = _inspect_pinned_file(vocab_path, vocab_meta)
                            if vocab_state != "valid":
                                if vocab_state == "corrupt":
                                    self._unlink_corrupt_bundle_file_locked(
                                        model_dir,
                                        f"vop/{key}",
                                        "vocab.json",
                                        vocab_meta,
                                        cancel_event=cancel_event,
                                    )
                                raise ValueError(
                                    f"vocab.json failed size/SHA256 verification "
                                    f"(state={vocab_state}): {vocab_path}"
                                )

                    if cancel_event.is_set():
                        raise _StartupCancelled("startup cancelled before TRT deserialize")

                    # Deserialize directly from the verified cache path inside the
                    # lock (no redundant per-container copy to model_dir, and no
                    # simultaneous multi-container CUDA load spikes).
                    stage_ref[0] = "deserialize"
                    log.info(f"[vop] deserializing engine directly (serialized): {target_engine}")
                    session = None
                    try:
                        session = session_cls(target_engine)
                    except Exception as deser_exc:
                        if session is not None:
                            try:
                                close_fn = getattr(session, "close", None)
                                if callable(close_fn):
                                    close_fn()
                            except Exception:
                                pass
                            session = None
                        try:
                            recheck_state, _ = self._inspect_engine_cache(
                                target_engine,
                                onnx_sha256,
                                trt_ver,
                                expected_policy_digest=policy_digest,
                            )
                        except OSError as io_exc:
                            log.warning(
                                "[vop] transient I/O error re-verifying cached TRT engine %s "
                                "after deserialize error (%s); preserving cache + loaders",
                                target_engine, str(io_exc),
                            )
                            recheck_state = "io_error"
                        if recheck_state in ("corrupt", "missing"):
                            log.warning(
                                "[vop] cached TRT engine %s failed integrity check "
                                "(state=%s) after deserialize error (%s); purging corrupt cache + loaders",
                                target_engine, recheck_state, self._format_root_cause(deser_exc),
                            )
                            self._cleanup_engine_cache_artifacts(target_dir, target_engine)
                        elif recheck_state == "valid":
                            log.warning(
                                "[vop] deserialize failed on verified healthy engine %s "
                                "(%s); keeping shared engine intact for peers",
                                target_engine, self._format_root_cause(deser_exc),
                            )
                        raise

                    if cancel_event.is_set():
                        try:
                            close_fn = getattr(session, "close", None)
                            if callable(close_fn):
                                close_fn()
                        except Exception:
                            pass
                        session = None
                        raise _StartupCancelled(
                            "startup cancelled after deserialize before loader registration"
                        )

                    shm_cleaned = self._record_shm_loader_and_maybe_cleanup(
                        target_dir, target_engine, meta["engine_sha256"]
                    )
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

            vocab = self._read_vocab(vocab_path)
            provenance = {
                "onnx_sha256": onnx_sha256,
                "engine_path": target_engine,
                "engine_sha256": meta["engine_sha256"],
                "plan_bytes": meta.get("engine_bytes"),
                "trt_version": trt_ver,
                "opt_level": meta.get("opt_level", policy["opt_level"]),
                "workspace_mb": meta.get("workspace_mb", policy["workspace_mb"]),
                "policy_digest": policy_digest,
                "shm_cleaned": shm_cleaned,
            }
            return session, vocab, provenance

        active_dir: Optional[str] = None
        last_summary = ""
        last_stage = "init"
        attempt = 0
        while attempt < max_attempts:
            if cancel_event.is_set():
                raise _StartupCancelled("startup cancelled before retry attempt")
            stage_ref = ["init"]
            failed_summary = ""
            is_enospc = False
            try:
                os.makedirs(model_dir, exist_ok=True)
                if active_dir is None:
                    active_dir = self._resolve_trt_cache_dir(
                        cache_key, model_dir, min_free_bytes=min_free_bytes
                    )
                return _single_attempt_in_dir(active_dir, stage_ref)
            except _StartupCancelled:
                raise
            except Exception as exc:
                is_enospc = self._is_enospc_error(exc)
                failed_summary = self._format_root_cause(exc)
                if exc.__traceback__ is not None:
                    traceback.clear_frames(exc.__traceback__)
            # Exception object is now out of scope; drop failed frames before retry.
            gc.collect()

            if (
                is_enospc
                and active_dir is not None
                and os.path.abspath(active_dir) != os.path.abspath(model_dir)
            ):
                log.warning(
                    "[vop] ENOSPC in TRT cache dir %s (%s); falling back to "
                    "container-local model_dir %s",
                    active_dir, failed_summary, model_dir,
                )
                active_dir = model_dir
                continue

            attempt += 1
            last_summary = failed_summary
            last_stage = stage_ref[0]
            elapsed = time.monotonic() - started_at
            if attempt >= max_attempts:
                log.error(
                    "[vop] startup failed after %d/%d attempts in %.2fs "
                    "(stage=%s, cache_dir=%s): %s",
                    attempt, max_attempts, elapsed, last_stage, active_dir, failed_summary,
                )
                raise RuntimeError(
                    f"VOP startup failed after {attempt}/{max_attempts} attempts "
                    f"in {elapsed:.1f}s (stage={last_stage}): {failed_summary}"
                )

            delay = self._startup_backoff_seconds(attempt, base_s, cap_s)
            self._model_load_status = (
                f"正在重试启动 ({last_stage}, {attempt + 1}/{max_attempts}) …"
            )
            log.warning(
                "[vop] startup attempt %d/%d failed in %.2fs "
                "(stage=%s, cache_dir=%s, error=%s); lock released, retrying in %.2fs",
                attempt, max_attempts, elapsed, last_stage, active_dir, failed_summary, delay,
            )
            # Lock is ALREADY released before sleeping so waiting peers can relay.
            self._wait_retry_backoff(delay, cancel_event)

        raise RuntimeError(
            f"VOP startup failed after {max_attempts}/{max_attempts} attempts "
            f"(stage={last_stage}): {last_summary}"
        )

    def _resolve_engine(
        self, *, model_dir: Optional[str] = None, max_attempts: int = 1
    ) -> tuple[str, list[str]]:
        """Return (engine path, frozen vocabulary) for the configured model.

        A path given in config wins, so a dev box can point at a locally built
        engine; otherwise the pinned bundle for this machine's TensorRT is
        fetched. There is no `.pt` fallback: silently dropping back to PyTorch
        would cost 8x per frame and look like nothing was wrong.
        """
        configured = (self._model_name or "").strip()
        if configured.endswith(".engine") and os.path.isfile(configured):
            return configured, self._read_vocab(
                os.path.join(os.path.dirname(configured), "vocab.json")
            )

        from utils.model_downloader import ensure_vop_model, require_models_subpath
        from utils.model_progress import fetch_status

        resolved_dir = (
            model_dir
            if model_dir is not None
            else require_models_subpath(os.environ.get("VOP_MODEL_DIR", "/models/vop"))
        )
        progress_cb, _ = fetch_status(
            lambda text: setattr(self, "_model_load_status", text), "yoloe-26s-seg")
        paths = self._call_ensure_vop_model(
            ensure_vop_model,
            resolved_dir,
            progress_cb=progress_cb,
            max_attempts=max_attempts,
        )
        engine = next(p for name, p in paths.items() if name.endswith(".engine"))
        return engine, self._read_vocab(paths.get("vocab.json"))

    @staticmethod
    def _read_vocab(path: Optional[str]) -> list[str]:
        """Read the class list the engine was exported with.

        Missing or unreadable is not fatal: the engine still detects exactly
        what it was built for, and the only thing lost is this plugin's ability
        to name those classes in info() and in rejection messages. Detection
        results carry their own names from the engine metadata.
        """
        if not path or not os.path.isfile(path):
            log.warning("[vop] no vocab.json beside the engine; class list unknown")
            return []
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, ValueError) as exc:
            log.warning(f"[vop] unreadable vocab.json ({exc}); class list unknown")
            return []
        names = data.get("classes") if isinstance(data, dict) else data
        return [str(n) for n in names] if isinstance(names, list) else []

    # ── one-shot recognition ─────────────────────────────────────────────

    def _require_engine(self):
        """Return a loaded engine, loading it on demand.

        A photo question is useful without any instance running — an operator
        asks "what is in this picture" before pointing a camera anywhere — so
        it triggers the same single-flight load a `start` would and waits for
        it, rather than reporting `loading` and making the caller poll. Each
        tools/call already has its own thread (ThreadingHTTPServer), so
        blocking here blocks nothing else. Same rule as plugins/face.py.
        """
        self._ensure_model()
        return self._model

    def _recognize_image(self, args: dict, url_action: str) -> dict:
        """Decode one image and run the detector over it once."""
        cfg = dict(self._plugin_cfg)
        try:
            data, source = load_image_bytes(args, cfg, url_action=url_action)
        except BadInput as error:
            return error.as_result()

        import cv2

        _configure_cv2_threads(cv2)
        started = time.time()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        data = None
        if frame is None:
            return BadInput(
                "could not decode that file as an image — check it is a real "
                "picture and not, say, HTML returned by a redirect", source,
            ).as_result()

        try:
            model = self._require_engine()
        except Exception as error:  # noqa: BLE001 — surfaced to the caller
            log.error(f"[vop] engine load failed during recognize: {error}", exc_info=True)
            return {"ok": False, "reason": "engine_unavailable", "detail": str(error)}

        confidence = args.get("confidence")
        confidence = float(confidence) if confidence not in (None, "") else self._confidence

        from plugins.vision_runtime import decode_detections

        outputs, meta = model.infer(frame)
        boxes, scores, classes = decode_detections(outputs, meta, confidence)
        outputs = None
        meta = None

        # Same shape the stream publishes, so a consumer written against
        # {topic}/objects needs no second parser — plus the pixel box, which a
        # caller who cannot see the frame has no other way to recover.
        height, width = frame.shape[:2]
        half_w, half_h = width / 2.0, height / 2.0
        objects = []
        for (x1, y1, x2, y2), score, cls_id in zip(boxes, scores, classes):
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            objects.append({
                "name": self._class_name_from_vocab(int(cls_id)),
                "position": [
                    round(float((cx - half_w) / half_w), 3),
                    round(float((cy - half_h) / half_h), 3),
                ],
                "confidence": round(float(score), 2),
                "bbox": [round(float(v), 1) for v in (x1, y1, x2, y2)],
                "color": color_stats(frame, (x1, y1, x2, y2)),
            })
        frame_color = color_stats(frame)
        frame = None

        # Echo onto the card's output topic when one is running, so a topic-less
        # card wired into the canvas actually shows data flowing — which is the
        # only reason it is startable without a camera. Purely additive: the
        # answer goes back through MCP regardless, and a card that was never
        # started publishes nothing.
        #
        # Deliberately not reported back. Which topic the echo went out on is
        # not something the caller asked about, and every field in this reply is
        # re-read by the model on every turn. Same call as visual_depth's.
        self._publish_one_shot(args.get("instance_id", ""), objects, started)

        result = {
            "ok": True,
            "source": source,
            "image_size": [width, height],
            "confidence_threshold": confidence,
            "count": len(objects),
            # Same field the stream publishes, so the MCP reply and
            # {topic}/objects cannot disagree about how long this took.
            "latency_ms": int((time.time() - started) * 1000),
            "objects": objects,
            # Whole-frame statistics: an empty room has no boxes, but a
            # lights-on check still needs a brightness number to read.
            "frame_color": frame_color,
        }
        return result

    def _publish_one_shot(self, instance_id: str, objects: list,
                          started: Optional[float] = None) -> Optional[str]:
        """Publish a one-shot result on the named instance, or the default one."""
        with self._nodes_lock:
            node = self._nodes.get(instance_id) if instance_id else None
            if node is None:
                node = self._nodes.get(_DEFAULT_INSTANCE)
            if node is None and len(self._nodes) == 1:
                node = next(iter(self._nodes.values()))
        if node is None:
            return None
        try:
            node.publish_objects(objects, started)
            return node._output_topic
        except Exception as error:  # noqa: BLE001 — never fail the answer on this
            log.warning(f"[vop] could not echo one-shot result: {error}")
            return None

    def _class_name_from_vocab(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self._vocabulary):
            return self._vocabulary[cls_id]
        return str(cls_id)

    def _start_node(self, node_key: str, input_topic: str):
        """Create and start a VOPNode for the given topic.

        Registers the node before starting it so a concurrent stop can always
        find and cancel it; the lock covers only the registration, never the
        start itself, so a stop is not queued behind a start it is trying to
        abort (perception/README.md § "Plugin Concurrency").
        """
        with self._nodes_lock:
            if node_key in self._nodes:
                return
            icfg = self._instance_configs.get(node_key, {})
            confidence = float(icfg.get("confidence", self._confidence))
            fps = int(icfg.get("fps", self._fps))
            publish_bbox = bool(icfg.get("publish_bbox", self._publish_bbox))
            publish_color = (_color_level(icfg["publish_color"])
                             if "publish_color" in icfg else self._publish_color)
            suffix = node_key.replace("/", "_").replace("-", "_").lstrip("_")
            input_for_node = input_topic or None
            node = _VOPNode(input_for_node, self._model, confidence, fps,
                            node_suffix=suffix, vocabulary=self._vocabulary,
                            publish_bbox=publish_bbox, publish_color=publish_color)
            self._executor.add_node(node)
            self._nodes[node_key] = node
        node.start()
        log.info(f"[vop] node started (background): {input_topic}")

    def _loading_camera_info(self, args: dict, instance_id: str) -> dict:
        """`{"camera_info": [...]}` for an `info()` answered while loading.

        Recorded at `start`, which happens before the engine begins loading, so
        it is available here — the only reason it was ever missing is that this
        reply returned early.
        """
        from plugins.camera_info import inherit

        topic = args.get("input_topic") or ""
        if not topic:
            topics = args.get("input_topics") or []
            topic = topics[0] if topics else ""
        key = instance_id or topic or _DEFAULT_INSTANCE
        with self._nodes_lock:
            upstream = self._upstream_camera.get(key) or {}
        declared = inherit(upstream, topic=output_topic_for(topic),
                           fmt="data/json", stage="perception/vop")
        return {"camera_info": declared} if declared else {}

    def _retire_node(self, node_key: str) -> Optional[dict]:
        """Stop, unregister and destroy one node. Returns its stop() result."""
        with self._nodes_lock:
            node = self._nodes.pop(node_key, None)
            # Goes with the node: a re-wired card answering info() with the
            # optics of a camera it is no longer fed by is worse than answering
            # with nothing, because downstream cannot tell the difference.
            self._upstream_camera.pop(node_key, None)
        if node is None:
            return None
        node.request_stop()
        result = node.stop()
        # remove-then-destroy, via the shared helper: the node has to leave the
        # executor before any of its handles are destroyed, or the spin thread
        # dies on InvalidHandle. It must also be destroyed and not merely
        # removed, or the publisher and the ROS node name leak and the next
        # start on the same topic trips "Publisher already registered".
        dispose_node(self._executor, node, label=f"vop/{node_key}")
        return result

    def get_tools(self) -> list:
        """TOOLS, with the frozen vocabulary folded into the description.

        The dashboard renders a tool's `description` but ignores the rest of an
        info payload — `canvas.js` keeps `topic_out` and drops everything else.
        So `info`'s `classes` list, however complete, is invisible to an
        operator, and removing the `classes` config field took away the last
        place the UI showed anything about what vop can detect. The description
        is the one channel that reaches the card, so the summary goes there.

        Built per call rather than baked into TOOLS because the vocabulary
        arrives from the background prefetch after import; the registration
        heartbeat re-reads tools, so the card picks it up shortly after start.
        """
        if not self._vocabulary:
            return TOOLS
        sample = ", ".join(self._vocabulary[:8])
        tools = [dict(t) for t in TOOLS]
        tools[0]["description"] = (
            f"Video Object Perception — detects a FIXED set of "
            f"{len(self._vocabulary)} classes ({sample}, ...). The class list is "
            f"frozen into the TensorRT engine and cannot be changed at runtime; "
            f"call info for the full list."
        )
        return tools

    def dispatch(self, name: str, args: dict) -> dict | None:
        action = args.get("action", name)
        instance_id = args.get("instance_id", "")

        if action == "info":
            # Report loading/error state
            if self._model_loading:
                return {
                    "name": "VideoObjectPerception", "manufacture": "Embodied", "model": self._model_name,
                    "state": "loading",
                    "desc": self._model_load_status or "Loading YOLO model...",
                    # **The declaration does not wait for the engine.**
                    #
                    # This reply used to drop it, and agent-core records
                    # whatever `info()` returns — so a consumer that started
                    # while this card was still loading got no camera
                    # declaration at all, and nothing said so. On r1_sz that
                    # cost navi its box path and the corridor's real geometry,
                    # and it only ever reproduced on a *cold* container, because
                    # a warm one starts immediately and never passes through
                    # here.
                    **self._loading_camera_info(args, instance_id),
                }
            if self._model_load_error:
                return {
                    "name": "VideoObjectPerception", "manufacture": "Embodied", "model": self._model_name,
                    "state": "error",
                    "desc": f"Model load failed: {self._model_load_error}",
                }
            with self._nodes_lock:
                nodes = dict(self._nodes)
            instances = {}
            for key, node in nodes.items():
                instances[key] = {
                    "input": node._input_topic,
                    "output": node._output_topic,
                    "confidence": node._confidence,
                    "fps": node._fps,
                    "publish_bbox": node._publish_bbox,
                    "publish_color": node._publish_color,
                    "detect_count": node._detect_count,
                }
            # Determine topic info: from running instance, args, or empty
            input_topic = args.get("input_topic", "")
            if not input_topic:
                topics_list = args.get("input_topics") or []
                if topics_list:
                    input_topic = topics_list[0]
            # If instance_id specified and running, use its topics
            if instance_id and instance_id in nodes:
                input_topic = nodes[instance_id]._input_topic
            # If no explicit topic but there are running instances, use first one
            elif not input_topic and nodes:
                input_topic = next(iter(nodes.values()))._input_topic
            topics_in = [{"topic": input_topic, "format": "image/jpeg"}] if input_topic else []
            topics_out = ([{"topic": output_topic_for(input_topic), "format": "data/json"}]
                          if (input_topic or nodes) else [])
            state = "running" if instances else "idle"
            info = {
                "name": "VideoObjectPerception", "manufacture": "Embodied", "model": self._model_name,
                "state": state,
                "vocabulary_frozen": True,
                # `None` rather than 0 while the list is still unknown: a card
                # that says "0 classes" reads as "detects nothing", which is
                # both wrong and the first thing an operator would report as a
                # bug. The list is fetched in the background at startup.
                "total_classes": len(self._vocabulary) if self._vocabulary else None,
                "classes": self._vocabulary,
                "classes_loaded": bool(self._vocabulary),
                "instances": instances,
                "topic_in": topics_in,
                "topic_out": topics_out,
                "desc": "YOLOE-26 open-vocabulary object detection (TensorRT, fixed class list)",
            }
            # Surface a `classes` that yaml asked for and this build cannot
            # honour. Without this the card looks perfectly healthy while
            # silently detecting a different set than its config states.
            if self._rejected_classes:
                info["ignored_config_classes"] = self._rejected_classes
                info["warning"] = self._frozen_vocab_error(self._rejected_classes)

            # Pass the camera's optics on. Nothing about the picture's geometry
            # changes here — vop reads the frame and publishes text — so the
            # declaration goes through with only `pipeline` extended, and in
            # particular `width`/`height` and `K` are left exactly as they came.
            #
            # It matters twice downstream. navi needs a field of view to turn
            # `position` into an angle at all; and it compares the `id` on this
            # port against the one on its depth input, which is the only thing
            # that catches camera A's detections being paired with camera B's
            # distances — wirable today, and wrong in a way nothing logs.
            if topics_out:
                from plugins.camera_info import inherit
                # Same key derivation `start` uses, so info() looks up the entry
                # that start recorded.
                key = instance_id if instance_id in nodes else (
                    next(iter(nodes), None) if nodes
                    else (instance_id or input_topic or _DEFAULT_INSTANCE))
                with self._nodes_lock:
                    upstream = self._upstream_camera.get(key) or {}
                declared = inherit(upstream, topic=topics_out[0]["topic"],
                                   fmt="data/json", stage="perception/vop")
                if declared:
                    info["camera_info"] = declared
                elif input_topic:
                    info["camera_info_note"] = (
                        "上游相机没有声明 camera_info —— 本卡片报的 position 是归一化"
                        "横向偏移，下游拿不到视场角就没法换算成角度，而导航的避障走廊"
                        "宽度正是按这个角度算的。相机卡片补上声明即可，见 "
                        "phanthymotus-driver/README_dev.md 的 Camera Parameters")
            return info

        elif action == "start":
            input_topic = args.get("input_topic")
            if not input_topic:
                topics_list = args.get("input_topics") or []
                if topics_list:
                    input_topic = topics_list[0]
            # No topic is a supported mode, as in plugins/tts.py: the card comes
            # up on-demand, loads the engine and owns a publisher, and answers
            # recognize_by_photo / recognize_by_url. It just has nothing to
            # subscribe to, so it consumes no frames.
            node_key = instance_id or input_topic or _DEFAULT_INSTANCE
            # Recorded before the node starts, and recorded even when empty, so a
            # restart that no longer carries a declaration replaces the old entry
            # rather than leaving one that claims a camera no longer wired.
            if input_topic:
                from plugins.camera_info import for_topic as _camera_for_topic
                with self._nodes_lock:
                    self._upstream_camera[node_key] = _camera_for_topic(
                        args.get("camera_info"), input_topic)
            with self._nodes_lock:
                running = self._nodes.get(node_key)
                should_spawn_bg = False
                bg_gen = 0
                bg_cancel: Optional[threading.Event] = None
                if running is None and self._model is None:
                    if self._model_loading:
                        return {"state": "loading",
                                "message": (self._model_load_status
                                            or "Model is still loading, please wait...")}
                    # Explicit fresh start resets any stale _model_load_error and
                    # gets a new generation token + fresh per-start cancel event.
                    self._start_gen += 1
                    bg_gen = self._start_gen
                    bg_cancel = threading.Event()
                    self._active_start_gen = bg_gen
                    self._active_cancel_event = bg_cancel
                    self._model_loading = True
                    self._model_load_error = None
                    self._model_load_status = None
                    self._pending_start_key = node_key
                    should_spawn_bg = True
            if should_spawn_bg:
                # Model not loaded yet — start loading in background
                def _bg_start(gen=bg_gen, cancel_ev=bg_cancel):
                    try:
                        node = self._ensure_model(
                            cancel_event=cancel_ev,
                            start_gen=gen,
                            node_key=node_key,
                            input_topic=input_topic,
                        )
                        if node is not None:
                            with self._nodes_lock:
                                still_live = self._nodes.get(node_key) is node
                            if still_live:
                                node.start()
                                log.info(f"[vop] node started (background): {input_topic}")
                    except _StartupCancelled as exc:
                        with self._nodes_lock:
                            if self._active_start_gen == gen:
                                self._model_loading = False
                                self._model_load_status = None
                                self._pending_start_key = None
                                self._active_cancel_event = None
                                self._active_start_gen = 0
                        log.info("[vop] background startup cancelled: %s", exc)
                    except Exception as e:
                        err_text = self._format_root_cause(e)
                        latched = False
                        with self._nodes_lock:
                            # Always check cancellation/generation BEFORE latching error.
                            if not cancel_ev.is_set() and self._active_start_gen == gen:
                                self._model_loading = False
                                self._model_load_status = None
                                self._pending_start_key = None
                                self._active_cancel_event = None
                                self._active_start_gen = 0
                                self._model_load_error = err_text
                                latched = True
                        if latched:
                            log.error(f"[vop] model load failed: {err_text}", exc_info=True)
                        else:
                            log.info(
                                "[vop] ignoring background load error after cancel/supersede: %s",
                                err_text,
                            )
                thread = threading.Thread(
                    target=_bg_start, daemon=True, name="vop_model_load"
                )
                try:
                    thread.start()
                except Exception:
                    with self._nodes_lock:
                        if self._active_start_gen == bg_gen:
                            self._model_loading = False
                            self._model_load_status = None
                            self._pending_start_key = None
                            self._active_cancel_event = None
                            self._active_start_gen = 0
                    raise
                return {"state": "loading", "input": input_topic or "",
                        "output": output_topic_for(input_topic),
                        "message": "Model loading in background, will start automatically"}
            if running is None:
                self._start_node(node_key, input_topic)
                with self._nodes_lock:
                    running = self._nodes.get(node_key)
                if running is None:
                    # A concurrent stop retired it between start and lookup.
                    return {"state": "idle", "input": input_topic}
            return running.start()

        elif action == "stop":
            with self._nodes_lock:
                if not instance_id:
                    if self._active_cancel_event is not None:
                        self._active_cancel_event.set()
                    self._model_loading = False
                    self._model_load_status = None
                    self._pending_start_key = None
                    self._active_cancel_event = None
                    self._active_start_gen = 0
                    for direct_ev in list(self._direct_cancel_events):
                        direct_ev.set()
                elif instance_id == self._pending_start_key:
                    if self._active_cancel_event is not None:
                        self._active_cancel_event.set()
                    self._model_loading = False
                    self._model_load_status = None
                    self._pending_start_key = None
                    self._active_cancel_event = None
                    self._active_start_gen = 0
            if instance_id:
                result = self._retire_node(instance_id)
                return result if result is not None else {"state": "idle"}
            with self._nodes_lock:
                keys = list(self._nodes.keys())
            results = [key for key in keys if self._retire_node(key) is not None]
            return {"state": "idle", "stopped_instances": results} if results else {"state": "idle"}

        elif action == "recognize_by_photo":
            return self._recognize_image(args, url_action="recognize_by_url")

        elif action == "recognize_by_url":
            return self._recognize_image(args, url_action="recognize_by_url")

        elif action == "list_recognizable_objects":
            # Answers "can I ask about X" without loading the engine: the
            # vocabulary is prefetched at startup from vocab.json alone.
            if not self._vocabulary:
                return {
                    "ok": False,
                    "reason": "vocabulary_unavailable",
                    "detail": "the class list has not been fetched yet — it is "
                              "loaded in the background at startup, and comes "
                              "with the engine bundle. Retry shortly, or start "
                              "the card to force the download.",
                }
            return {
                "ok": True,
                "model": self._model_name,
                "frozen": True,
                "count": len(self._vocabulary),
                "objects": list(self._vocabulary),
                "note": "This list is baked into the TensorRT engine at export "
                        "time and cannot be changed at runtime. Anything not "
                        "listed here will never be detected, however it is "
                        "phrased.",
            }

        elif action == "set_classes":
            # Kept reachable although it is no longer advertised in the tool
            # schema: deployed cards and in-flight conversations can still send
            # it, and an explicit refusal is worth far more than "unknown
            # action" or a success that changes nothing.
            raise ValueError(self._frozen_vocab_error(args.get("classes") or []))

        elif action == "config":
            cfg = {k: v for k, v in args.items() if k not in ('action', 'instance_id') and v is not None and v != ''}
            # An old card still carrying `classes` reaches here. Refuse the
            # whole config call rather than applying confidence/fps and
            # dropping classes on the floor: a half-applied config is the
            # failure mode this is meant to prevent.
            if cfg.get("classes"):
                self._rejected_classes = list(cfg["classes"])
                raise ValueError(self._frozen_vocab_error(cfg["classes"]))
            if instance_id:
                with self._nodes_lock:
                    self._instance_configs[instance_id] = cfg
                    running = instance_id in self._nodes
                # If instance is running, retire it; the next start picks up
                # the new config.
                if running:
                    self._retire_node(instance_id)
                return {"status": "configured", "instance_id": instance_id, "config": cfg}
            else:
                # Update global defaults
                if "confidence" in cfg:
                    self._confidence = float(cfg["confidence"])
                if "fps" in cfg:
                    self._fps = int(cfg["fps"])
                if "publish_bbox" in cfg:
                    self._publish_bbox = bool(cfg["publish_bbox"])
                if "publish_color" in cfg:
                    self._publish_color = _color_level(cfg["publish_color"])
                return {"status": "configured", "config": cfg}

        return None
