"""The last steps between an engine's audio and the file a listener gets, the same in every room: the level is set with
room left for the mark, the mark goes on, and the result is measured. The mark is the last change made to the samples:
what `finish` returns is what the file holds, and nothing may alter it afterwards.

Loudness is ITU-R BS.1770-4: K-weighting, 400 ms blocks at 75 % overlap, gates at -70 LUFS and 10 LU under the mean;
true peak is a 4x band-limited oversample. Only numpy is needed to measure."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("khaos_attribution.finishing")

TARGET_LUFS = -14.0
TRUE_PEAK_CEILING_DBTP = -1.0
# The mark adds to the peaks too, so the level stops this far under the ceiling; a piece it still lifts over is reported.
MARK_HEADROOM_DB = 0.5
# How far a piece's loudness may sit from its target and still be on it (EBU R 128's tolerance).
LUFS_TOLERANCE = 0.5

ABSOLUTE_GATE_LUFS = -70.0
RELATIVE_GATE_LU = -10.0
BLOCK_SEC = 0.400
HOP_SEC = 0.100
# The RLB pole sits at r = 0.995, so a response this long leaves a residual below 1e-17.
_IR_TAPS = 8192
_OVERSAMPLE = 4
# Channel weights, BS.1770-4 Table 3: L, R, C at 1.0; Ls, Rs at 1.41.
_CHANNEL_GAINS = (1.0, 1.0, 1.0, 1.41, 1.41)


@dataclass(frozen=True)
class Finished:
    """A piece as its file holds it: 16-bit samples shaped (frames, channels), to be written as they are; the mark's
    strength, None where no mark was asked; the loudness report, None where no level was asked or it could not be set;
    the drop of the quieter copy the mark was worked out on (Watermarker.QUIET_COPY_DB), None where it was not."""
    samples: np.ndarray
    strength: float | None
    loudness: dict | None
    mark_copy_db: float | None = None


def finish(audio, sample_rate: int, watermark_id: int | None, *, target_lufs: float | None = TARGET_LUFS,
           true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP, marker=None) -> Finished:
    """Float audio (frames, channels) levelled, marked and measured, in that order. A level that cannot be set leaves
    the audio as rendered; a mark that cannot be embedded raises. ``target_lufs`` None sets no level."""
    from khaos_attribution.watermark import Watermarker, pcm16  # noqa: PLC0415
    host, report = np.asarray(audio, dtype=np.float32), None
    if target_lufs is not None:
        try:
            host, report = level(host, sample_rate, target_lufs, true_peak_ceiling_dbtp,
                                 headroom_db=MARK_HEADROOM_DB if watermark_id is not None else 0.0)
        except Exception:  # noqa: BLE001 — a level is a serving aid: a piece is made without it, never without its mark
            log.exception("The level could not be set: the audio is marked as it was rendered")
    strength = copy_db = None
    if watermark_id is not None:
        mark = (marker or Watermarker).embed_verified(host, sample_rate, watermark_id, as_pcm16=True)
        (host, strength), copy_db = mark, getattr(mark, "copy_db", None)
    samples = pcm16(host)
    if report is not None:
        report = _checked(report, samples, sample_rate)
    return Finished(samples, strength, report, copy_db)


def level(audio: np.ndarray, sample_rate: int, target_lufs: float = TARGET_LUFS,
          true_peak_ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP, *, headroom_db: float = 0.0) -> tuple[np.ndarray, dict]:
    """(float32 audio, report): one gain to the target, less where the true peak would pass the ceiling less the
    headroom; never a limiter. Silence, or audio too short to measure, is left as it is."""
    audio = np.asarray(audio, dtype=np.float32)
    input_lufs, input_tp = integrated_lufs(audio, sample_rate), true_peak_dbtp(audio)
    report = {"standard": "ITU-R BS.1770-4", "target_lufs": target_lufs, "true_peak_ceiling_dbtp": true_peak_ceiling_dbtp,
              "mark_headroom_db": headroom_db, "input_lufs": _num(input_lufs), "input_true_peak_dbtp": _num(input_tp)}
    if not math.isfinite(input_lufs) or not math.isfinite(input_tp):
        return audio, {**report, "gain_db": 0.0, "peak_limited": False,
                       "note": "silent or too short to measure: left as rendered"}
    gain_db = target_lufs - input_lufs
    room = true_peak_ceiling_dbtp - headroom_db - input_tp
    return ((audio * 10 ** (min(gain_db, room) / 20)).astype(np.float32),
            {**report, "gain_db": _num(min(gain_db, room)), "peak_limited": room < gain_db})


def _checked(report: dict, samples: np.ndarray, sample_rate: int) -> dict:
    """The report with what the finished samples measure against their targets; a miss is reported, never corrected."""
    audio = samples / 32768.0
    lufs, peak = integrated_lufs(audio, sample_rate), true_peak_dbtp(audio)
    # To the hundredth: rounding to 16 bits alone can lift a piece held at the ceiling by less than that.
    under = not math.isfinite(peak) or round(peak, 2) <= report["true_peak_ceiling_dbtp"]
    if not under:
        log.warning("A finished piece peaks at %.2f dBTP, over its ceiling of %.2f: reported, not changed", peak,
                    report["true_peak_ceiling_dbtp"])
    return {**report, "output_lufs": _num(lufs), "output_true_peak_dbtp": _num(peak),
            "on_target": abs(lufs - report["target_lufs"]) <= LUFS_TOLERANCE, "under_ceiling": under}


def _num(value: float) -> float | None:
    return round(float(value), 3) if math.isfinite(value) else None


# ---- BS.1770-4 ----

def k_weighting_biquads(fs: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The two K-weighting stages as (b, a) at any sample rate, from their analogue prototypes; at 48 kHz they are the
    Recommendation's own tables."""
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10 ** (gain_db / 20)
    vb = vh ** 0.499666774155
    a0 = 1 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / fs)
    a0 = 1 + k / q + k * k
    # The Recommendation leaves this stage's numerator un-normalised.
    b2 = np.array([1.0, -2.0, 1.0])
    a2 = np.array([1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return [(b1, a1), (b2, a2)]


def _impulse_response(fs: float) -> np.ndarray:
    x = np.zeros(_IR_TAPS)
    x[0] = 1.0
    for b, a in k_weighting_biquads(fs):
        y = np.zeros(_IR_TAPS)
        for n in range(_IR_TAPS):
            y[n] = (b[0] * x[n] + (b[1] * x[n - 1] - a[1] * y[n - 1] if n >= 1 else 0.0)
                    + (b[2] * x[n - 2] - a[2] * y[n - 2] if n >= 2 else 0.0))
        x = y
    return x


def _framed(audio) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    return audio[:, None] if audio.ndim == 1 else audio


def _k_weighted(audio: np.ndarray, fs: float) -> np.ndarray:
    # Convolved through the FFT: a sample loop over a minute of audio would take longer than the render.
    response = _impulse_response(fs)
    n = audio.shape[0]
    size = 1 << (n + len(response) - 1).bit_length()
    spectrum = np.fft.rfft(response, size)
    return np.stack([np.fft.irfft(np.fft.rfft(audio[:, ch], size) * spectrum, size)[:n] for ch in range(audio.shape[1])], axis=1)


def integrated_lufs(audio, sample_rate: int) -> float:
    """Gated integrated loudness of float audio (frames, channels); -inf for silence or under one block."""
    audio = _framed(audio)
    block, hop = int(round(BLOCK_SEC * sample_rate)), int(round(HOP_SEC * sample_rate))
    if audio.shape[0] < block:
        return -math.inf
    weighted = _k_weighted(audio, sample_rate)
    gains = np.zeros(audio.shape[1])      # a sixth channel (LFE) and beyond weigh nothing
    gains[:len(_CHANNEL_GAINS)] = _CHANNEL_GAINS[:audio.shape[1]]
    power = np.array([np.mean(weighted[s:s + block] ** 2, axis=0)
                      for s in range(0, audio.shape[0] - block + 1, hop)]) @ gains
    loudness = -0.691 + 10 * np.log10(np.maximum(power, 1e-30))
    heard = loudness > ABSOLUTE_GATE_LUFS
    if not heard.any():
        return -math.inf
    heard &= loudness > -0.691 + 10 * math.log10(power[heard].mean()) + RELATIVE_GATE_LU
    return float(-0.691 + 10 * math.log10(power[heard].mean()))


def true_peak_dbtp(audio) -> float:
    """The highest peak between samples over every channel, in dBTP; -inf for digital silence."""
    audio = _framed(audio)
    n = audio.shape[0]
    if n == 0:
        return -math.inf
    peak = float(np.abs(audio).max())
    # The points between the samples, as whole-signal shifts: no array here is longer than the piece.
    turn = 2j * np.pi * np.arange(n // 2 + 1) / (n * _OVERSAMPLE)
    for ch in range(audio.shape[1]):
        spectrum = np.fft.rfft(audio[:, ch])
        for step in range(1, _OVERSAMPLE):
            peak = max(peak, float(np.abs(np.fft.irfft(spectrum * np.exp(turn * step), n)).max()))
    return 20 * math.log10(peak) if peak > 0 else -math.inf
