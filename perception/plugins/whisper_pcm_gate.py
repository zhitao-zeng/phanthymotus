"""Bounded acoustic rejection for Whisper's low-level stationary noise."""

from __future__ import annotations

from array import array
import sys


_WINDOW = 512  # 32 ms at 16 kHz
_MIN_WINDOWS = 8
_MAX_SAMPLES = 5 * 16000
_LOW_PEAK = 32768 // 16  # approximately -24 dBFS
_ENERGY_FLOOR = 16 ** 2
_MAX_ENERGY_RATIO = 4.0  # 6 dB
_MAX_PITCH_CORRELATION = 0.4


def is_stationary_noise(pcm: bytes) -> bool:
    """Reject only sufficiently long, quiet, flat and aperiodic PCM.

    A clipped utterance, modulated signal or plausible pitch is sent to
    Whisper. Leading and trailing near-digital silence do not count as noise
    evidence. An interior quiet window still counts as temporal structure.
    """
    sample_count = len(pcm) // 2
    if len(pcm) % 2 or not _WINDOW * _MIN_WINDOWS <= sample_count <= _MAX_SAMPLES:
        return False

    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    if max(samples) > _LOW_PEAK or min(samples) < -_LOW_PEAK:
        return False

    # NumPy is already in the perception image. Defer it until a quiet
    # packet reaches this branch so the native worker's startup is unchanged.
    import numpy as np

    count = sample_count // _WINDOW
    frames = np.asarray(samples[: count * _WINDOW], dtype=np.float64).reshape(-1, _WINDOW)
    if sample_count % _WINDOW:
        frames = np.vstack((frames, np.asarray(samples[-_WINDOW:], dtype=np.float64)))
    energy = np.mean(frames * frames, axis=1)
    active = np.flatnonzero(energy >= _ENERGY_FLOOR)
    if active.size < _MIN_WINDOWS:
        return False
    first, last = active[0], active[-1] + 1
    # One partially active transition window can straddle the end of the noise.
    # Measure the envelope on the interior, where silence or bursts disqualify it.
    interior = energy[first + 1:last - 1]
    if interior.min() * _MAX_ENERGY_RATIO < interior.max():
        return False

    centered = frames[first:last] - frames[first:last].mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centered, n=2 * _WINDOW, axis=1)
    correlation = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)
    # Examine pitch periods from 2.5 through 15 ms (400 through 67 Hz).
    return bool(np.all(correlation[:, 40:241].max(axis=1)
                       <= correlation[:, 0] * _MAX_PITCH_CORRELATION))
