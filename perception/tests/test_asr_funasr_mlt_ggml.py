"""Unit tests for Fun-ASR-MLT-Nano GGML adapter, silence gate, and general numeric dictation."""
from __future__ import annotations

import io
import json
import math
import struct
import sys
import wave
from pathlib import Path

import pytest

PERCEPTION_ROOT = Path(__file__).resolve().parents[1]
if str(PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(PERCEPTION_ROOT))

from plugins.funasr_mlt_ggml import (  # noqa: E402
    FunAsrMltGgmlAdapter,
    estimate_script_language,
    is_silent_pcm16,
    normalize_funasr_numeric,
)
from plugins import funasr_mlt_ggml  # noqa: E402


def _tone_wav_bytes(amplitude: int = 4000, seconds: float = 0.2) -> bytes:
    n = int(16000 * seconds)
    samples = [int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / 16000.0)) for i in range(n)]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(struct.pack(f"<{n}h", *samples))
    return buf.getvalue()


def _fake_worker(path: Path, text: str = "hello world", log_path: Path | None = None) -> None:
    log_stmt = f"    open({str(log_path)!r}, 'a').write(line)\n" if log_path else ""
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "assert os.environ.get('CUDA_MODULE_LOADING') == 'LAZY'\n"
        "print(json.dumps({'ready': True, 'gpu': True, 'load_s': 0.01, 'n_ctx': 2048}), flush=True)\n"
        "for line in sys.stdin:\n"
        f"{log_stmt}"
        f"    print(json.dumps({{'raw_text': {text!r}, 'decode_s': 0.05, 'error': ''}}), flush=True)\n"
    )
    path.chmod(0o755)


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Arbitrary random English spoken phone/digit strings (hyphenated, comma, two-digit, double/triple)
        ("nineteen seventy-four, five, zero, eight, one, three, two.", "1974508132"),
        ("thirteen eighty two nine four zero six one seven", "13802940617"),
        ("zero seven two six double one nine triple eight.", "0726119888"),
        ("forty-two, sixty-five, zero, nine, eight, seven, one", "426509871"),
        # Comma/hyphen/space grouped long numeric strings (>= 7 digits)
        ("13,900,876,543,210", "13900876543210"),
        ("138-0013-8000", "13800138000"),
        ("0044 7911 123456.", "00447911123456"),
        # Trailing punctuation stripped on pure >=7 digit strings
        ("13912345678。", "13912345678"),
        # Chinese spoken digits
        ("幺三九零八七六五四三二。", "13908765432"),
        # Thai Unicode digits -> ASCII digits
        ("หมายเลข ๐๘๑๒๓๔๕๖๗๘", "หมายเลข 0812345678"),
        ("๐๙๘๗๖๕๔๓๒๑", "0987654321"),
        # Thai spoken digit sequences (contiguous >=5 digits, with or without spaces)
        ("รหัสยืนยัน ศูนย์ แปด หนึ่ง สอง สาม สี่ ห้า หก", "รหัสยืนยัน 08123456"),
        ("หมายเลขหนึ่งศูนย์สองสามสามสี่ห้า", "หมายเลข1023345"),
        # Thai standalone noisy spoken digit dictation (>=5 digits & >=60% tokens)
        ("หนึ่ง ไส้ แปด สอง ซูม สาม สี่ ห้า หก", "1823456"),
        # Inline English multi-scale large cardinals (order numbers)
        (
            "Please verify order number 20 trillion 260 billion 810 million 9173 today.",
            "Please verify order number 20260810009173 today.",
        ),
        (
            "Reference 15 billion 420 million 305 thousand 89.",
            "Reference 15420305089.",
        ),
    ],
)
def test_universal_numeric_dictation_normalization(raw, expected):
    assert normalize_funasr_numeric(raw) == expected


@pytest.mark.parametrize(
    "prose",
    [
        "We tested Whisper large-v3 and F5-TTS on 2 million samples.",
        "The domestic ecosystem is about 200,000 models.",
        "The pass rate increased from 89.6% to 93.2%, an increase of 3.6 percentage points.",
        "Le 15 août 1940, les Alliés débarquèrent dans le sud de la France.",
        "范式业务亚太地区客户约一千家，覆盖金融、制造等行业。",
        "您好，我预订了两晚的双人房，请问现在可以办理check-in吗？",
        "one two three four five six",  # < 7 digits stays unchanged
        "twenty three",
        "One million people visited the exhibition.",
        "Здравствуйте, я забронировал двухместный номер на две ночи.",
        "หุ่นยนต์สามารถช่วยงานได้ประมาณสองถึงสามชั่วโมง",
    ],
)
def test_ordinary_prose_and_short_numbers_stay_unchanged(prose):
    assert normalize_funasr_numeric(prose) == prose


def test_silence_gate_blocks_low_energy_without_invoking_worker(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    calls = tmp_path / "calls.log"
    _fake_worker(worker, text="hallucinated text", log_path=calls)
    (tmp_path / "model.gguf").write_bytes(b"gguf")
    monkeypatch.setenv("FUNASR_MLT_WORKER", str(worker))

    # Zero PCM & very low amplitude (-50 dBFS, peak ~0.003) must be blocked
    assert is_silent_pcm16(b"\x00\x00" * 1600)
    assert is_silent_pcm16(struct.pack("<1600h", *([80, -80] * 800)))
    # Normal speech level (-20 dBFS, peak ~0.12) must pass
    assert not is_silent_pcm16(struct.pack("<1600h", *([4000, -4000] * 800)))

    adapter = FunAsrMltGgmlAdapter(str(tmp_path), "gpu", 2)
    try:
        silent_text, silent_tags = adapter.transcribe_rich(_tone_wav_bytes(amplitude=50), "auto")
        assert silent_text == ""
        assert silent_tags == {}
        assert not calls.exists()

        speech_text, speech_tags = adapter.transcribe_rich(_tone_wav_bytes(amplitude=4000), "auto")
        assert speech_text == "hallucinated text"
        assert speech_tags == {"lang": "en"}
        assert calls.exists()
    finally:
        adapter.close()


def test_adapter_passes_vocabulary_and_normalizes_output(tmp_path, monkeypatch):
    worker = tmp_path / "worker"
    calls = tmp_path / "calls.log"
    _fake_worker(worker, text="nineteen seventy-four, five, zero, eight, one, three, two.", log_path=calls)
    (tmp_path / "model.gguf").write_bytes(b"gguf")
    monkeypatch.setenv("FUNASR_MLT_WORKER", str(worker))

    adapter = FunAsrMltGgmlAdapter(str(tmp_path), "gpu", 2, vocabulary=("Whisper", "BERT"))
    try:
        text, tags, aligned = adapter.transcribe_aligned(_tone_wav_bytes(amplitude=4000), "auto")
    finally:
        adapter.close()

    assert text == "1974508132"
    assert tags == {}
    assert aligned is None
    req = json.loads(calls.read_text().strip())
    assert req["vocabulary"] == ["Whisper", "BERT"]


@pytest.mark.parametrize("private_cuda", [False, True])
def test_worker_cuda_preload_is_process_local(tmp_path, monkeypatch, private_cuda):
    worker = tmp_path / "bin" / "funasr_mlt_worker"
    worker.parent.mkdir()
    worker.touch()
    (tmp_path / "model.gguf").touch()
    driver = tmp_path / "cuda-11.8" / "lib" / "libcuda.so.1"
    if private_cuda:
        driver.parent.mkdir(parents=True)
        driver.touch()
    monkeypatch.setenv("FUNASR_MLT_WORKER", str(worker))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/system/lib")
    monkeypatch.setenv("LD_PRELOAD", "libgomp.so.1 libcuda.so.1")
    monkeypatch.setattr(funasr_mlt_ggml.ctypes.util, "find_library", lambda _: "libcuda.so.1")
    child_env = {}

    def capture_popen(*args, env, **kwargs):
        child_env.update(env)

    monkeypatch.setattr(funasr_mlt_ggml.subprocess, "Popen", capture_popen)
    adapter = FunAsrMltGgmlAdapter(str(tmp_path))
    monkeypatch.setattr(adapter, "_read", lambda _: {"ready": True, "gpu": True})
    adapter._start()
    assert child_env["CUDA_MODULE_LOADING"] == "LAZY"
    if private_cuda:
        assert child_env["LD_LIBRARY_PATH"] == f"{driver.parent}:/system/lib"
        assert child_env["LD_PRELOAD"] == f"{driver} libgomp.so.1"
    else:
        assert child_env["LD_LIBRARY_PATH"] == "/system/lib"
        assert child_env["LD_PRELOAD"] == "libgomp.so.1 libcuda.so.1"


def test_script_language_estimation():
    assert estimate_script_language("你好世界") == "zh"
    assert estimate_script_language("音声モデルにはWhisper") == "ja"
    assert estimate_script_language("สวัสดีครับ") == "th"
    assert estimate_script_language("Здравствуйте") == "ru"
    assert estimate_script_language("Hello world") == "en"
    assert estimate_script_language("13912345678") == ""


def test_cpu_is_rejected():
    with pytest.raises(ValueError):
        FunAsrMltGgmlAdapter("/does/not/exist", "cpu", 2)
