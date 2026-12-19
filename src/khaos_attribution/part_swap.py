"""Swap one part of a piece: the piece less its own part, plus that part from a re-render of the piece, as loud as the
piece was. Both rooms separate the stems their own way and hand them in; the splice, the level and the two checks that
can refuse a swap are here. The room then finishes the result as it finishes any piece, so the mark goes on last."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from khaos_attribution import finishing as F
from khaos_attribution.parts import STEMS, SWAPPABLE, label

# A part under this, in RMS, did not come back. Heard parts were -25 dB or louder, the missing ones -65.
SILENT_DB = -50.0
# How far the re-render may sit from the piece. Heard swaps reached 29 ms; one step of the reading is 3 ms.
DRIFT_MS = 35.0
# Under this correlation a lag means nothing. No swap measured between 0.27 and 0.49.
READABLE = 0.4
# How far the new part's level may be moved to sit as it sat in its own render.
BALANCE_DB = 6.0
TRIES = 2
# How much shorter than its piece a render may come back, and be filled with silence at the end.
SHORT_BY = 0.02
# The peaks a swap is held to before the finish step, which allows for the mark's own.
PEAK_DBTP = F.TRUE_PEAK_CEILING_DBTP - F.MARK_HEADROOM_DB - 0.2
HOLD_SECONDS = 0.005
# The most of a piece its new part may be turned down for; past it the piece comes out quieter instead. Heard: 3.4 %.
HELD_SHARE = 0.05
TIMING_UNREAD = "The timing could not be checked. Listen before you keep it."
_HOP, _FFT, _MELS, _REACH_SECONDS, _WINDOW_SECONDS = 128, 2048, 128, 0.2, 10.0


class PartSwapFailed(RuntimeError):
    """No swap was made and the original is as it was; the sentence is the person's. `reason` is missing or drifted."""

    def __init__(self, reason: str, part: str, facts: dict | None = None, *, recording: bool = False):
        name, whose = label(part), "recording" if recording else "piece"
        said = {"missing": f"No new {name} came back, after two tries.",
                "drifted": f"The new {name} did not keep time with your {whose}, after two tries."}[reason]
        super().__init__(f"{said} Your {whose} is as it was.")
        self.reason, self.part, self.facts = reason, part, facts or {}


@dataclass(frozen=True)
class Attempt:
    """One re-render to ask the engine for: how closely it follows, and whether it may reuse the piece's own seed."""
    number: int
    cover_strength: float
    own_seed: bool


@dataclass(frozen=True)
class Swapped:
    """The swapped piece as float audio, not yet finished; the loudness to finish it to; what was done and measured."""
    audio: np.ndarray
    target_lufs: float | None
    facts: dict


def attempt(table: dict, number: int, after: str | None = None) -> Attempt:
    """Try *number* (1 or 2) from an engine's `part_swap` block; the second follows less only when no part came back."""
    if number == 1:
        return Attempt(1, float(table["cover_strength"]), bool(table["own_seed"]))
    follow = table["second_cover_strength"] if after == "missing" else table["cover_strength"]
    return Attempt(number, float(follow), False)


def timing_note(table: dict, facts: dict) -> str | None:
    """What a person is told of a delivered swap whose timing could not be read, on an engine that says it."""
    return None if facts["timing"]["read"] or not table["says_timing"] else TIMING_UNREAD


# ---- rates and levels ----

def _quick(n: int) -> int:
    """The next length with no prime factor over five: a transform of any other can take a hundred times as long."""
    while True:
        m = n
        for f in (2, 3, 5):
            while m % f == 0:
                m //= f
        if m == 1:
            return n
        n += 1


def at_rate(audio, rate: int, to: int, frames: int | None = None) -> np.ndarray:
    """Float audio (frames, channels) at another rate, band-limited, cut or padded to *frames*."""
    audio = np.asarray(audio, dtype=np.float32)
    audio = audio[:, None] if audio.ndim == 1 else audio
    if rate != to and len(audio):
        n, seconds = int(round(len(audio) * to / rate)), _quick(math.ceil(len(audio) / rate) + 1)
        size, made = seconds * rate, seconds * to
        spectrum = np.fft.rfft(audio, size, axis=0)
        keep = np.zeros((made // 2 + 1, audio.shape[1]), dtype=spectrum.dtype)
        shared = min(len(keep), len(spectrum))
        keep[:shared] = spectrum[:shared]
        audio = (np.fft.irfft(keep, made, axis=0)[:n] * (to / rate)).astype(np.float32)
    if frames is None or len(audio) == frames:
        return audio
    return audio[:frames] if len(audio) > frames else np.pad(audio, ((0, frames - len(audio)), (0, 0)))


def level_db(audio) -> float:
    """RMS in dBFS; -180 for silence."""
    return 20 * math.log10(max(float(np.sqrt(np.mean(np.square(np.asarray(audio, dtype=np.float64))))) if np.size(audio) else 0.0,
                               1e-9))


def missing(part_audio) -> bool:
    """Whether a separated part is as good as silent."""
    return level_db(part_audio) < SILENT_DB


def _whole(audio, frames: int | None, what: str) -> np.ndarray:
    """Float audio shaped (frames, channels), every sample a number, at *frames* long; a render this far short of its
    piece is a fault to say, never a piece to cut."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 2 or not 1 <= audio.shape[1] <= 8 or not len(audio):
        raise ValueError(f"{what} is shaped {audio.shape}, not (frames, channels)")
    if not np.isfinite(audio).all():
        raise ValueError(f"{what} holds samples that are not numbers")
    if frames is None or len(audio) == frames:
        return audio
    if len(audio) < frames * (1 - SHORT_BY):
        raise ValueError(f"{what} is {len(audio)} samples long against the piece's {frames}")
    return audio[:frames] if len(audio) > frames else np.pad(audio, ((0, frames - len(audio)), (0, 0)))


# ---- timing ----

def _mel(rate: int) -> np.ndarray:
    """Slaney's mel bank, as librosa builds it: the limits above were read through it."""
    step, log_step = 200.0 / 3, math.log(6.4) / 27
    top = rate / 2
    to_mel = (lambda f: f / step if f < 1000 else 15 + math.log(f / 1000) / log_step)
    mels = np.linspace(0, to_mel(top), _MELS + 2)
    points = np.where(mels < 15, mels * step, 1000 * np.exp((mels - 15) * log_step))
    freqs = np.fft.rfftfreq(_FFT, 1 / rate)
    rising = (freqs - points[:-2, None]) / np.diff(points)[:-1, None]
    falling = (points[2:, None] - freqs) / np.diff(points)[1:, None]
    return np.maximum(0, np.minimum(rising, falling)) * (2 / (points[2:] - points[:-2]))[:, None]


def onsets(audio, rate: int) -> np.ndarray:
    """Onset strength every 128 samples: the mean rise of the log-mel spectrum, as librosa reads it."""
    y = np.pad(np.asarray(audio, dtype=np.float64).mean(axis=1), _FFT // 2)
    count = 1 + (len(y) - _FFT) // _HOP
    if count < 2:
        return np.zeros(max(count, 0))
    frames = np.lib.stride_tricks.sliding_window_view(y, _FFT)[::_HOP][:count]
    window, bank = np.hanning(_FFT + 1)[:-1], _mel(rate).T
    power = np.concatenate([(np.abs(np.fft.rfft(frames[i:i + 512] * window, axis=1)) ** 2) @ bank
                            for i in range(0, count, 512)])
    db = 10 * np.log10(np.maximum(power, 1e-10))
    rise = np.maximum(0, np.diff(np.maximum(db, db.max() - 80), axis=0)).mean(axis=1)
    return np.pad(rise, (1 + _FFT // (2 * _HOP), 0))[:count]


def _lag(a: np.ndarray, b: np.ndarray, rate: int) -> tuple[float, float]:
    n, reach = min(len(a), len(b)), int(_REACH_SECONDS * rate / _HOP)
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    scale = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    scores = [float(a[max(0, -k):n - max(0, k)] @ b[max(0, k):n - max(0, -k)]) / scale for k in range(-reach, reach + 1)]
    best = int(np.argmax(scores))
    return (best - reach) * _HOP / rate * 1000, scores[best]


def timing(original_drums, render_drums, rate: int) -> dict:
    """How far the re-render's drums sit from the original's, in ms, and how sure the reading is; ``read`` is False when
    it means nothing. The worst ten seconds are kept for the record and decide nothing."""
    blank = {"read": False, "lag_ms": None, "correlation": None, "worst_10s_ms": None}
    if missing(original_drums) or missing(render_drums):
        return blank
    a, b = onsets(original_drums, rate), onsets(render_drums, rate)
    if min(len(a), len(b)) <= 2 * int(_REACH_SECONDS * rate / _HOP):
        return blank
    lag, sure = _lag(a, b, rate)
    size = int(_WINDOW_SECONDS * rate / _HOP)
    windows = [(a[i:i + size], b[i:i + size]) for i in range(0, max(1, min(len(a), len(b)) - size // 2), size)]
    worst = [_lag(x, y, rate)[0] for x, y in windows if np.ptp(x) > 0 and np.ptp(y) > 0] or [lag]
    return {"read": sure >= READABLE, "lag_ms": round(lag, 1), "correlation": round(sure, 2),
            "worst_10s_ms": round(max(worst, key=abs), 1)}


# ---- the level match ----

def _lowest_within(x: np.ndarray, reach: int) -> np.ndarray:
    """The least value within *reach* samples either side, in one pass whatever the reach."""
    size = 2 * reach + 1
    padded = np.pad(x, (reach, reach + (-(len(x) + 2 * reach)) % size), constant_values=1.0)
    blocks = padded.reshape(-1, size)
    ahead = np.minimum.accumulate(blocks, axis=1).ravel()
    behind = np.minimum.accumulate(blocks[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.minimum(behind[:len(x)], ahead[size - 1:size - 1 + len(x)])


def _smoothed(x: np.ndarray, size: int) -> np.ndarray:
    half = size // 2
    total = np.cumsum(np.pad(x, (half + 1, half), mode="edge"))
    return (total[2 * half + 1:] - total[:-(2 * half + 1)]) / (2 * half + 1)


def _hold_peaks(kept: np.ndarray, part: np.ndarray, ceiling: float, rate: int) -> np.ndarray:
    """The gain, one value a sample, that keeps kept + part under *ceiling* on and between the samples by turning down
    the part alone; where the kept parts pass it by themselves the part is silent there."""
    reach, gain = max(2, int(HOLD_SECONDS * rate)), np.ones(len(kept))
    n = len(kept)
    size = _quick(n + 1)
    turn = 2j * np.pi * np.arange(size // 2 + 1) / (size * 4)
    for _ in range(4):
        new = part * gain[:, None]
        need = np.ones(n)
        for ch in range(kept.shape[1]):
            whole, alone = np.fft.rfft(kept[:, ch] + new[:, ch], size), np.fft.rfft(new[:, ch], size)
            for step in range(4):
                shift = np.exp(turn * step)
                mix, own = np.fft.irfft(whole * shift, size)[:n], np.fft.irfft(alone * shift, size)[:n]
                over = np.abs(mix) > ceiling
                if over.any():
                    pull = np.maximum(np.sign(mix[over]) * own[over], 1e-6)
                    need[over] = np.minimum(need[over], np.clip(1 - (np.abs(mix[over]) - ceiling) / pull, 0, 1))
        if (need >= 1).all():
            break
        # Lowest over the whole reach, then eased over it: never above what is needed at the peak itself.
        eased = _smoothed(_smoothed(_lowest_within(need, 2 * (reach // 2)), reach), reach)
        gain = gain * np.minimum(eased, 1.0)
    return gain


def _matched(kept: np.ndarray, part: np.ndarray, rate: int, target: float) -> tuple[np.ndarray, dict]:
    """kept + part at *target* LUFS: one gain for both, and the part alone turned down where the sum would peak. A
    target that would hold the part down for more than HELD_SHARE of the piece is not reached."""
    loud = F.integrated_lufs(kept + part, rate)
    if not math.isfinite(loud) or not math.isfinite(target):
        return kept + part, {"gain_db": 0.0, "part_held_share": 0.0, "part_held_db": 0.0}
    ceiling, gain_db = 10 ** (PEAK_DBTP / 20), target - loud

    def at(db: float):
        g = 10 ** (db / 20)
        hold = _hold_peaks(kept * g, part * g, ceiling, rate)
        return kept * g + part * g * hold[:, None], hold, float(np.mean(hold < 0.98))
    for _ in range(5):
        mix, hold, share = at(gain_db)
        short = target - F.integrated_lufs(mix, rate)
        if abs(short) < 0.1 or share > HELD_SHARE:
            break
        gain_db += short
    if share > HELD_SHARE:
        # Between the gain at which nothing is held and the one that holds too much.
        low, high = min(gain_db, PEAK_DBTP - F.true_peak_dbtp(kept + part)), gain_db
        for _ in range(4):
            half = (low + high) / 2
            low, high = (half, high) if at(half)[2] <= HELD_SHARE else (low, half)
        gain_db, (mix, hold, share) = low, at(low)
    return mix, {"gain_db": round(gain_db, 2), "part_held_share": round(share, 4),
                 "part_held_db": round(20 * math.log10(max(float(hold.min()), 1e-3)), 1)}


def target_of(original, rate: int, *, recording: bool, room_lufs: float | None = F.TARGET_LUFS,
              ceiling_dbtp: float = F.TRUE_PEAK_CEILING_DBTP) -> float | None:
    """The loudness a swap is finished to: the piece's own, or what the room would give a recording by itself, since a
    loud master cannot be matched under the ceiling. None for audio too quiet or short to measure."""
    if recording and room_lufs is not None:
        original, _ = F.level(original, rate, room_lufs, ceiling_dbtp, headroom_db=F.MARK_HEADROOM_DB)
    loud = F.integrated_lufs(original, rate)
    return loud if math.isfinite(loud) else None


# ---- the swap ----

def splice(original, original_parts: dict, render_parts: dict, part: str, rate: int, *, recording: bool = False,
           room_lufs: float | None = F.TARGET_LUFS, ceiling_dbtp: float = F.TRUE_PEAK_CEILING_DBTP) -> Swapped:
    """The piece less its own *part*, plus the re-render's, at the piece's loudness. Raises PartSwapFailed when the part
    did not come back or the re-render drifted. The parts are float stems at *rate*."""
    if part not in SWAPPABLE:
        raise ValueError(f"{part!r} is not a part that can be swapped")
    original = _whole(original, None, "the piece")
    old = {k: _whole(original_parts[k], len(original), f"the piece's {label(k)}") for k in STEMS}
    new = {k: _whole(render_parts[k], len(original), f"the render's {label(k)}") for k in STEMS}
    if len({audio.shape[1] for audio in (original, *old.values(), *new.values())}) != 1:
        raise ValueError("the piece and its parts differ in channels")
    facts = {"part": part, "part_level_db": round(level_db(new[part]), 1), "had_part": not missing(old[part])}
    if missing(new[part]):
        raise PartSwapFailed("missing", part, facts, recording=recording)
    facts["timing"] = read = timing(old["drums"], new["drums"], rate)
    if read["read"] and abs(read["lag_ms"]) > DRIFT_MS:
        raise PartSwapFailed("drifted", part, facts, recording=recording)
    rest = [k for k in STEMS if k != part]
    balance = level_db(sum(old[k] for k in rest)) - level_db(sum(new[k] for k in rest))
    balance = min(max(balance, -BALANCE_DB), BALANCE_DB)
    kept, put_in = original - old[part], new[part] * 10 ** (balance / 20)
    target = target_of(original, rate, recording=recording, room_lufs=room_lufs, ceiling_dbtp=ceiling_dbtp)
    audio, matched = _matched(kept.astype(np.float64), put_in.astype(np.float64), rate, target if target is not None else math.nan)
    facts.update(balance_db=round(balance, 1), target_lufs=None if target is None else round(target, 2), **matched)
    return Swapped(audio.astype(np.float32), target, facts)


def swap(table: dict, render: Callable[[Attempt], dict], original, original_parts: dict, part: str, rate: int, *,
         start: int = 1, **how) -> tuple[Swapped, Attempt]:
    """Up to two tries: ``render(attempt)`` re-renders the piece and returns that render's stems at *rate*. The last
    try's refusal is the answer. ``start`` is 2 when a room has already spent the first."""
    if not 1 <= start <= TRIES:
        raise ValueError(f"a swap has {TRIES} tries; asked to start at {start}")
    after = None
    for number in range(start, TRIES + 1):
        asked = attempt(table, number, after)
        try:
            return splice(original, original_parts, render(asked), part, rate, **how), asked
        except PartSwapFailed as exc:
            after = exc.reason
            if number == TRIES:
                raise
    raise AssertionError("the last try answers or raises")


__all__ = ["Attempt", "DRIFT_MS", "PartSwapFailed", "READABLE", "SILENT_DB", "Swapped", "TIMING_UNREAD", "TRIES", "at_rate",
           "attempt", "level_db", "missing", "onsets", "splice", "swap", "target_of", "timing",
           "timing_note"]
