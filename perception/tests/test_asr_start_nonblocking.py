"""Regression tests for non-blocking ASR MCP start without first-chunk deadlock."""

from vision_stubs import PERCEPTION_ROOT  # noqa: F401

import json
import queue
import sys
import threading
import time
import types
from types import SimpleNamespace

from plugins import asr


class _FakeQueue:
    def __init__(self, maxsize=0):
        self.maxsize = maxsize
        self._q = queue.Queue(maxsize=maxsize)
        self.closed = False

    def put(self, item, timeout=None):
        self._q.put(item, timeout=timeout)

    def put_nowait(self, item):
        self._q.put_nowait(item)

    def get(self, timeout=None):
        return self._q.get(timeout=timeout)

    def get_nowait(self):
        return self._q.get_nowait()

    def cancel_join_thread(self):
        pass

    def close(self):
        self.closed = True


class _FakeProcess:
    def __init__(self, target=None, args=(), daemon=True, name=None):
        self.target = target
        self.args = args
        self.daemon = daemon
        self.name = name
        self.pid = 424242
        self._alive = False
        self.exitcode = None
        self.started = False

    def start(self):
        self.started = True
        self._alive = True

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        self._alive = False
        self.exitcode = 0

    def terminate(self):
        self._alive = False
        self.exitcode = -15

    def kill(self):
        self._alive = False
        self.exitcode = -9

    def close(self):
        pass


class _FakeSpawnContext:
    def Queue(self, maxsize=0):
        return _FakeQueue(maxsize=maxsize)

    def Event(self):
        return threading.Event()

    def Process(self, *args, **kwargs):
        return _FakeProcess(*args, **kwargs)


class _DummyAdapter:
    def __init__(self, text="bonjour le monde"):
        self.text = text
        self.calls = []

    def transcribe_rich(self, wav_bytes, language, emit_emotion=False):
        self.calls.append((len(wav_bytes), language))
        return self.text, {"lang": "fr"}


def _audio_msg(pcm_bytes, sec=1700000000, nanosec=0, fmt="audio/pcm-16k"):
    return SimpleNamespace(
        format=fmt,
        data=pcm_bytes,
        header=SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
    )


def _patch_runtime(monkeypatch):
    audio_mod = types.ModuleType("audio_msgs.msg")
    audio_mod.AudioChunk = object
    monkeypatch.setitem(sys.modules, "audio_msgs.msg", audio_mod)
    monkeypatch.setattr(asr.multiprocessing, "get_context", lambda method="spawn": _FakeSpawnContext())


def test_start_returns_without_waiting_for_first_audio_chunk_and_buffers_first_frame(monkeypatch):
    _patch_runtime(monkeypatch)
    adapter = _DummyAdapter("bonjour le monde")
    node = asr._ASRNode(
        "/benchmark/mic/audio/test_nonblock",
        adapter,
        "fr-FR",
        kws_cfg={"trigger_mode": "vad"},
    )
    published = []
    monkeypatch.setattr(node._pub, "publish", lambda msg: published.append(json.loads(msg.data)))

    t0 = time.monotonic()
    result = node.start()
    elapsed = time.monotonic() - t0
    try:
        assert elapsed < 0.5, f"node.start() blocked for {elapsed:.2f}s waiting on first audio chunk"
        assert result["state"] == "running"
        assert node.state == "running"
        assert node._sub is not None
        assert node._pcm_queue is not None and node._pcm_queue.maxsize == 1000
        assert node._vad_proc is not None and node._vad_proc.started
        assert node._worker_ready.is_set()
        assert not node._first_chunk_event.is_set()

        # First PCM16 frame pushed immediately after start() must be buffered intact.
        first_pcm = b"\x01\x02" * 512
        node._audio_cb(_audio_msg(first_pcm, sec=1700000001))
        assert node._first_chunk_event.is_set()
        queued_chunk, queued_ts, queued_trusted = node._pcm_queue.get_nowait()
        assert queued_chunk == first_pcm
        assert queued_ts == 1700000001.0
        assert queued_trusted is True

        # Simulated VAD utterance must be transcribed and published by the live worker thread.
        node._utterance_queue.put((first_pcm, 1700000001.0, 1700000001.032, 0, True))
        deadline = time.monotonic() + 2.0
        while not published and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(published) == 1
        assert published[0]["text"] == "bonjour le monde"
        assert adapter.calls and adapter.calls[0][1] == "fr-FR"
    finally:
        stop_result = node.stop()
    assert stop_result["state"] == "idle"
    assert node.state == "idle"


def test_start_subscribes_after_queue_ready_so_immediate_chunk_is_preserved(monkeypatch):
    _patch_runtime(monkeypatch)
    node = asr._ASRNode(
        "/benchmark/mic/audio/test_immediate",
        _DummyAdapter(),
        "fr-FR",
        kws_cfg={"trigger_mode": "vad"},
    )
    immediate_pcm = b"\x10\x20" * 512
    orig_create_sub = node.create_subscription

    def create_sub_with_immediate_chunk(msg_type, topic, callback, qos):
        sub = orig_create_sub(msg_type, topic, callback, qos)
        if topic == node._input_topic:
            callback(_audio_msg(immediate_pcm, sec=1700000002))
        return sub

    monkeypatch.setattr(node, "create_subscription", create_sub_with_immediate_chunk)
    result = node.start()
    try:
        assert result["state"] == "running"
        assert node._first_chunk_event.is_set()
        queued_chunk, _, _ = node._pcm_queue.get_nowait()
        assert queued_chunk == immediate_pcm
    finally:
        node.stop()


def test_request_stop_during_worker_init_cancels_start_cleanly(monkeypatch):
    _patch_runtime(monkeypatch)
    node = asr._ASRNode(
        "/benchmark/mic/audio/test_cancel",
        _DummyAdapter(),
        "fr-FR",
        kws_cfg={"trigger_mode": "vad"},
    )
    worker_entered = threading.Event()
    release_worker = threading.Event()

    def slow_worker():
        worker_entered.set()
        release_worker.wait(timeout=2.0)

    monkeypatch.setattr(node, "_worker", slow_worker)
    out = {}
    starter = threading.Thread(target=lambda: out.setdefault("res", node.start()))
    starter.start()
    assert worker_entered.wait(timeout=1.0)
    node.request_stop()
    release_worker.set()
    starter.join(timeout=2.0)
    try:
        assert out.get("res") == {"state": "idle"}
        assert node.state == "idle"
    finally:
        node.stop()
