"""Fun-ASR-MLT-Nano-2512 GGML CUDA adapter for the ASR plugin.

One persistent transcribe.cpp CUDA worker holds the single GGUF model with
CUDA_MODULE_LOADING=LAZY; the plugin applies a pre-inference silence energy
gate (blocking silence/ambient-hum hallucinations) and universal multilingual
numeric dictation normalization without external FST dependencies.
"""
from __future__ import annotations

import atexit
import ctypes.util
import io
import json
import logging
import math
import os
import re
import select
import struct
import subprocess
import tempfile
import threading
import time
import unicodedata
import wave
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_WORKER = "/opt/funasr-mlt/bin/funasr_mlt_worker"
DEFAULT_N_CTX = 2048
CALL_TIMEOUT_S = 130.0
LOAD_TIMEOUT_S = 60.0

# Pre-inference silence gate calibrated against real mic speech, known238 VAD
# packets (min -39.70 dBFS), and true non-speech silence/ambient hum samples
# (max -42.48 dBFS, peak <= 0.0433).
SILENCE_RMS_DBFS = -42.0
SILENCE_PEAK = 0.05

_EN_ONES = {
    "zero": "0", "oh": "0", "o": "0",
    "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_EN_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_TH_DIGITS = {
    "ศูนย์": "0", "หนึ่ง": "1", "เอ็ด": "1", "สอง": "2", "ยี่": "2",
    "สาม": "3", "สี่": "4", "ห้า": "5", "หก": "6", "เจ็ด": "7", "แปด": "8", "เก้า": "9",
}
_ZH_DIGITS = dict(zip("零〇○一二三四五六七八九幺", "0001234567891"))

_TH_ATOM = "(?:" + "|".join(sorted(_TH_DIGITS.keys(), key=len, reverse=True)) + ")"
_TH_DIGIT_RUN_RE = re.compile(r"(" + _TH_ATOM + r"(?:[\s,]*" + _TH_ATOM + r"){4,})")
_EN_LARGE_SCALE_RE = re.compile(
    r"\b((?:\d{1,3}(?:,\d{3})*|\d+)\s+(?:trillion|billion|million|thousand)"
    r"(?:[\s,]+(?:\d{1,3}(?:,\d{3})*|\d+)\s+(?:trillion|billion|million|thousand))+"
    r"(?:[\s,]+(?:and\s+)?(?:\d{1,3}(?:,\d{3})*|\d+))?)\b",
    re.I,
)
_EN_SCALES = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}


def pcm16_energy(pcm: bytes) -> tuple[float, float]:
    """Return (rms_dbfs, peak) for 16-bit signed little-endian PCM bytes."""
    n_samples = len(pcm) // 2
    if n_samples <= 0:
        return -180.0, 0.0
    samples = struct.unpack(f"<{n_samples}h", pcm[: n_samples * 2])
    sum_sq = 0.0
    max_abs = 0
    for sample in samples:
        a = -sample if sample < 0 else sample
        if a > max_abs:
            max_abs = a
        sum_sq += sample * sample
    rms = math.sqrt(sum_sq / n_samples) / 32768.0
    peak = max_abs / 32768.0
    dbfs = 20.0 * math.log10(max(rms, 1e-9))
    return dbfs, peak


def is_silent_pcm16(
    pcm: bytes,
    rms_dbfs_thresh: float = SILENCE_RMS_DBFS,
    peak_thresh: float = SILENCE_PEAK,
) -> bool:
    """Return True when audio is below both RMS and peak energy thresholds."""
    if not pcm:
        return True
    dbfs, peak = pcm16_energy(pcm)
    return dbfs < rms_dbfs_thresh and peak < peak_thresh


def _parse_en_spoken_digit_stream(core: str) -> str | None:
    raw_tokens = [t for t in re.split(r"[\s,;]+", core) if t]
    if not raw_tokens:
        return None
    out: list[str] = []
    i = 0
    n = len(raw_tokens)
    while i < n:
        tok = raw_tokens[i]
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            if (
                len(parts) == 2
                and parts[0] in _EN_TENS
                and parts[1] in _EN_ONES
                and parts[1] not in ("zero", "oh", "o")
            ):
                out.append(str(_EN_TENS[parts[0]] + int(_EN_ONES[parts[1]])))
                i += 1
                continue
            sub = _parse_en_spoken_digit_stream(" ".join(parts))
            if sub is None:
                return None
            out.append(sub)
            i += 1
            continue
        if tok in ("double", "triple"):
            mult = 2 if tok == "double" else 3
            if i + 1 < n and raw_tokens[i + 1] in _EN_ONES:
                out.append(_EN_ONES[raw_tokens[i + 1]] * mult)
                i += 2
                continue
            return None
        if tok in _EN_TENS:
            out.append(str(_EN_TENS[tok]))
            i += 1
            continue
        if tok in _EN_TEENS:
            out.append(str(_EN_TEENS[tok]))
            i += 1
            continue
        if tok in _EN_ONES:
            out.append(_EN_ONES[tok])
            i += 1
            continue
        if tok.isdigit():
            out.append(tok)
            i += 1
            continue
        return None
    return "".join(out)


def _normalize_en_multi_scale_cardinal(text: str) -> str:
    """Convert inline multi-scale English cardinals (e.g. '20 trillion 260 billion 810 million 9173')."""
    def repl(match: re.Match) -> str:
        tokens = re.findall(r"\d+(?:,\d{3})*|trillion|billion|million|thousand", match.group(1), re.I)
        total = 0
        prev_scale = float("inf")
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx].lower()
            if tok in _EN_SCALES:
                return match.group(0)
            val = int(tok.replace(",", ""))
            if idx + 1 < len(tokens) and tokens[idx + 1].lower() in _EN_SCALES:
                sc = _EN_SCALES[tokens[idx + 1].lower()]
                if sc >= prev_scale:
                    return match.group(0)
                total += val * sc
                prev_scale = sc
                idx += 2
            else:
                if idx != len(tokens) - 1:
                    return match.group(0)
                total += val
                idx += 1
        return str(total)

    return _EN_LARGE_SCALE_RE.sub(repl, text)


def normalize_funasr_numeric(text: str) -> str:
    """General multilingual numeric dictation and numeral normalization.

    Rewrites only unambiguous numeric dictation / long digit strings and
    Unicode decimal numerals while leaving ordinary prose, short answers,
    dates, percentages, and alphanumeric model names untouched.
    """
    if not text:
        return text
    s = text.strip()
    # 1. Normalize non-ASCII Unicode decimal digits (e.g. Thai ๐-๙, fullwidth ０-９) -> ASCII 0-9.
    s = "".join(
        str(unicodedata.decimal(ch)) if (ch.isdecimal() and not ("0" <= ch <= "9")) else ch
        for ch in s
    )
    core = s.rstrip(".!?。！？").strip()

    # 2. Standalone comma/space/hyphen-grouped long digit strings (>= 7 digits).
    if re.fullmatch(r"\d+(?:[\s,\-–—]+\d+)+", core):
        compact = re.sub(r"[\s,\-–—]+", "", core)
        if len(compact) >= 7:
            return compact

    # 3. Standalone English spoken digit / two-digit dictation (>= 7 digits).
    core_lo = core.lower()
    if re.fullmatch(r"[a-z0-9\s,;:\-]+", core_lo) and re.search(r"[a-z]", core_lo):
        parsed = _parse_en_spoken_digit_stream(core_lo.replace(":", " "))
        if parsed and parsed.isdigit() and len(parsed) >= 7:
            return parsed

    # 4. Standalone Chinese spoken digit dictation (>= 7 digits).
    zh_seq = re.sub(r"[\s,，、\-–—]", "", core)
    if zh_seq and any(c in _ZH_DIGITS for c in zh_seq) and all(c in _ZH_DIGITS or "0" <= c <= "9" for c in zh_seq):
        val = "".join(_ZH_DIGITS.get(c, c) for c in zh_seq)
        if len(val) >= 7:
            return val

    # 5. Thai spoken digit dictation:
    #    (a) Contiguous run of >= 5 space/comma-separated Thai digit words.
    before_5a = s
    s = _TH_DIGIT_RUN_RE.sub(
        lambda m: "".join(_TH_DIGITS[t] for t in re.findall(_TH_ATOM, m.group(1))),
        s,
    )
    #    (b) Standalone short space-separated Thai digit dictation starting with a
    #        Thai digit (>= 5 digits, >= 60% digit tokens) when 5(a) did not apply.
    if s == before_5a:
        toks = [t.strip(",.!?") for t in core.split() if t.strip(",.!?")]
        if 5 <= len(toks) <= 20 and (toks[0] in _TH_DIGITS or toks[0].isdigit()):
            n_th_dig = sum(1 for t in toks if t in _TH_DIGITS or t.isdigit())
            if n_th_dig >= 5 and (n_th_dig / len(toks)) >= 0.60:
                converted = "".join(
                    _TH_DIGITS[t] if t in _TH_DIGITS else (t if t.isdigit() else "")
                    for t in toks
                )
                if len(converted) >= 5:
                    return converted

    # 6. Inline English multi-scale large cardinals (e.g. order numbers read as trillion/billion/million).
    s = _normalize_en_multi_scale_cardinal(s)

    # 7. Strip trailing sentence punctuation from pure standalone >= 7-digit strings.
    stripped = s.strip().rstrip(".!?。！？").strip()
    if stripped.isdigit() and len(stripped) >= 7:
        s = stripped

    return s


def estimate_script_language(text: str) -> str:
    """Lightweight Unicode script heuristic for downstream lang tags (0.1 ms)."""
    if not text:
        return ""
    if any("\u3040" <= c <= "\u30ff" for c in text):
        return "ja"
    if any("\u0e00" <= c <= "\u0e7f" for c in text):
        return "th"
    if any("\u0400" <= c <= "\u04ff" for c in text):
        return "ru"
    if any("\u4e00" <= c <= "\u9fff" for c in text):
        return "zh"
    if any("a" <= c.lower() <= "z" for c in text):
        return "en"
    return ""


class FunAsrMltGgmlAdapter:
    """Offline multilingual ASR using Fun-ASR-MLT-Nano-2512 GGML CUDA worker."""

    def __init__(
        self,
        model_dir: str,
        device: str = "gpu",
        num_threads: int = 2,
        n_ctx: int = DEFAULT_N_CTX,
        vocabulary: tuple[str, ...] | list[str] = (),
        silence_rms_dbfs: float = SILENCE_RMS_DBFS,
        silence_peak: float = SILENCE_PEAK,
    ):
        if device != "gpu":
            raise ValueError("Fun-ASR-MLT-Nano GGML requires the CUDA worker")
        self._root = Path(model_dir)
        self._model = self._resolve_model(self._root)
        self._worker = Path(os.environ.get("FUNASR_MLT_WORKER", DEFAULT_WORKER))
        self._num_threads = int(num_threads)
        self._n_ctx = int(os.environ.get("FUNASR_N_CTX", str(n_ctx)))
        self._vocabulary = [str(v).strip() for v in vocabulary if str(v).strip()]
        self._silence_rms_dbfs = float(silence_rms_dbfs)
        self._silence_peak = float(silence_peak)
        self._lock = threading.RLock()
        self._process: subprocess.Popen | None = None
        self.last_language: str | None = None
        self.last_language_probability: float | None = None
        atexit.register(self.close)

    @staticmethod
    def _resolve_model(root: Path) -> Path:
        if root.is_file():
            return root
        for candidate in (
            root / "model.gguf",
            root / "Fun-ASR-MLT-Nano-2512-Q8_0.gguf",
            root / "Fun-ASR-MLT-Nano-2512-Q4_K_M.gguf",
        ):
            if candidate.is_file():
                return candidate
        return root / "model.gguf"

    def _start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        if not self._worker.is_file():
            raise FileNotFoundError("Fun-ASR MLT GGML worker not found: %s" % self._worker)
        if not self._model.is_file():
            raise FileNotFoundError("Fun-ASR MLT GGML model not found: %s" % self._model)
        env = dict(os.environ)
        env["CUDA_MODULE_LOADING"] = "LAZY"
        preload = [item for item in env.get("LD_PRELOAD", "").split() if item]
        cuda_lib_dir = self._worker.resolve().parent.parent / "cuda-11.8" / "lib"
        bundled_driver = cuda_lib_dir / "libcuda.so.1"
        if bundled_driver.is_file():
            inherited_lib_path = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(cuda_lib_dir), inherited_lib_path)))
            preload = [str(bundled_driver)] + [item for item in preload if not Path(item).name.startswith("libcuda.so")]
        else:
            libcuda = ctypes.util.find_library("cuda")
            if libcuda and libcuda not in preload:
                preload.append(libcuda)
        if preload:
            env["LD_PRELOAD"] = " ".join(preload)
        cmd = [
            str(self._worker),
            str(self._model),
            "--n-ctx", str(self._n_ctx),
            "--threads", str(self._num_threads),
            "--backend", "cuda",
        ]
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self._read(LOAD_TIMEOUT_S)
        if not ready.get("ready") or not ready.get("gpu"):
            self.close()
            raise RuntimeError("Fun-ASR MLT GGML worker did not open on CUDA: %r" % ready)
        log.info(
            "[asr] funasr-mlt-nano-ggml worker ready: load=%.2fs n_ctx=%s model=%s",
            ready.get("load_s", 0.0),
            ready.get("n_ctx", self._n_ctx),
            self._model,
        )

    def _read(self, timeout: float) -> dict:
        assert self._process is not None and self._process.stdout is not None
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("funasr-mlt-nano-ggml worker response timeout")
            ready, _, _ = select.select([self._process.stdout], [], [], remaining)
            if not ready:
                raise TimeoutError("funasr-mlt-nano-ggml worker response timeout")
            line = self._process.stdout.readline()
            if not line:
                raise RuntimeError("funasr-mlt-nano-ggml worker exited")
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                log.warning("[asr] funasr-mlt-nano-ggml ignored non-JSON line: %r", line[:200])

    def _transcribe(self, wav_bytes: bytes, language: str) -> tuple[str, str]:
        with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("ASR expects mono 16kHz PCM16 WAV audio")
            pcm = audio.readframes(audio.getnframes())
        if not pcm or is_silent_pcm16(pcm, self._silence_rms_dbfs, self._silence_peak):
            self.last_language = None
            self.last_language_probability = None
            return "", ""

        with self._lock:
            self._start()
            assert self._process is not None and self._process.stdin is not None
            handle, path = tempfile.mkstemp(prefix="funasr-mlt-", suffix=".wav")
            os.close(handle)
            try:
                with wave.open(path, "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(16000)
                    out.writeframes(pcm)
                req: dict = {"audio": path}
                if self._vocabulary:
                    req["vocabulary"] = self._vocabulary
                self._process.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                self._process.stdin.flush()
                reply = self._read(CALL_TIMEOUT_S)
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass

        if reply.get("error"):
            raise RuntimeError("funasr-mlt-nano-ggml worker error: " + str(reply["error"]))
        raw_text = str(reply.get("raw_text") or "").strip()
        rendered = normalize_funasr_numeric(raw_text)
        detected = estimate_script_language(rendered)
        self.last_language = detected or None
        self.last_language_probability = None
        return rendered, detected

    def transcribe(self, wav_bytes: bytes, language: str = "auto") -> str:
        return self._transcribe(wav_bytes, language)[0]

    def transcribe_rich(
        self,
        wav_bytes: bytes,
        language: str = "auto",
        include_emotion: bool = False,
    ) -> tuple[str, dict]:
        text, detected = self._transcribe(wav_bytes, language)
        return text, ({"lang": detected} if detected else {})

    def transcribe_aligned(
        self,
        wav_bytes: bytes,
        language: str = "auto",
        include_emotion: bool = False,
    ):
        text, detected = self._transcribe(wav_bytes, language)
        tags = {"lang": detected} if detected else {}
        return text, tags, None

    def close(self) -> None:
        with self._lock:
            process, self._process = self._process, None
        if process is None:
            return
        try:
            if process.stdin:
                process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def __del__(self) -> None:
        if hasattr(self, "_lock"):
            self.close()
