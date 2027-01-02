"""The measured tempo a separated stem carries: in its file name, its ID3 tags and its "acid" loop chunk, and in
the record beside it. One reading and one rule for both rooms, so the same piece gets the same label in either.

`measure` hears the piece and writes nothing; `settle` turns its reading into labels or says why there are none; `write`
puts the labels on a set of stems. Labels go in after the watermark and before the signature, which seals them.
Measuring needs beat-this and soundfile, which the room's own environment brings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

from khaos_attribution import weights
from khaos_attribution.musical import beats_per_bar

log = logging.getLogger("khaos_attribution.stem_labels")

# Beat This! 1.1.0's `final0`, fetched by an installer and never while a piece is measured.
BEAT_MODEL_URL = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt"
BEAT_MODEL_FILE = "beat_this-final0.ckpt"
BEAT_MODEL_SIZE = 81_058_141
BEAT_MODEL_SHA256 = "8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331"

# The tempo rule: each half of the piece reads within this share of the whole.
HALVES_AGREE = 0.02
# A reading this close to half or double the requested tempo is taken at the requested one's octave; a fast one this
# close to the request itself is believed.
OCTAVE_NEAR = 0.04
# How tightly the beats hold one tempo from start to end (1 is exactly) before the piece is said to have one.
STEADY = 0.9
BPM_BOUND = (30.0, 300.0)
# Heard faster than this, a tempo is one only when it was requested: in music with no beat the tracker can hear about 242.
FASTEST_HEARD = 200.0
MIN_BEATS = 8

NOT_MEASURED = "not measured"
NOT_SURE = "not sure"
MEASURED_FROM = "full mix"
# The labels a set of stems was written with, kept beside it.
LABELS_FILE = ".labels.json"
# A reading is a few numbers.
MAX_READING_BYTES = 4096


# ── The beat model's file ──

def beat_model_path() -> Path:
    import torch  # noqa: PLC0415
    return Path(torch.hub.get_dir()) / "checkpoints" / BEAT_MODEL_FILE


def beat_model_ready() -> bool:
    """Whether the pinned file is here, whole. No network."""
    path = beat_model_path()
    if not path.is_file() or path.stat().st_size != BEAT_MODEL_SIZE:
        return False
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest() == BEAT_MODEL_SHA256


def fetch_beat_model(progress=None) -> None:
    """The pinned file from its publisher, else Khaos's mirror; for an installer."""
    weights.fetch_address(BEAT_MODEL_URL, beat_model_path(), BEAT_MODEL_SIZE, BEAT_MODEL_SHA256, progress)


# ── Hearing the piece ──

def _grid(beats) -> tuple[float | None, float | None]:
    """The one tempo that best lines the beats up, and how tightly they hold it; (None, None) with too few beats."""
    import numpy as np  # noqa: PLC0415
    beats = np.asarray(beats, dtype=float)
    if len(beats) < MIN_BEATS:
        return None, None
    near = 60 / float(np.median(np.diff(beats)))
    bpms = np.arange(near * 0.92, near * 1.08, 0.02)
    fit = np.abs(np.exp(2j * np.pi * np.outer(bpms / 60, beats)).mean(axis=1))
    best = int(fit.argmax())
    return float(bpms[best]), float(fit[best])


def _read_tempo(mono, sr: int) -> dict:
    if not beat_model_ready():
        raise RuntimeError(f"{BEAT_MODEL_FILE} is missing or not as pinned")
    from beat_this.inference import Audio2Beats  # noqa: PLC0415

    from khaos_attribution import model_loading  # noqa: PLC0415
    with model_loading.building("the beat tracker"):
        # The CPU, so a graphics card cannot change a label.
        tracker = Audio2Beats(checkpoint_path=str(beat_model_path()), device="cpu", dbn=False)
    beats, _downbeats = tracker(mono, sr)
    half = len(beats) // 2
    whole, fit = _grid(beats)
    return {"whole": whole, "fit": fit, "first": _grid(beats[:half])[0], "second": _grid(beats[half:])[0]}


def measure(audio_path: Path | str) -> dict:
    """What the piece plays, as plain numbers: {"tempo": {...} | None}. Never raises: what could not be heard is None, and
    the log says why. Heavy; for a process that ends."""
    try:
        import soundfile as sf  # noqa: PLC0415
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        return {"tempo": _read_tempo(audio.mean(axis=1), sr)}
    except Exception as exc:  # noqa: BLE001 — a label is never worth an export
        log.warning("The piece's tempo could not be measured: %s", exc)
        return {"tempo": None}


# ── The rule ──

@dataclass(frozen=True)
class Labels:
    """A set of stems' labels: the tempo, or why there is none. `loop_bpm` is the same tempo, finer, for the loop chunk."""
    bpm: float | None = None
    loop_bpm: float | None = None
    metre: int = 4
    bpm_note: str | None = NOT_MEASURED


def _number(value, lo: float, hi: float) -> float | None:
    # The range turns away NaN, the infinities and an integer too long for a float.
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and lo <= value <= hi
    return float(value) if ok else None


def _settle_tempo(tempo, asked) -> tuple[float | None, float | None, str | None]:
    """(bpm, loop bpm, note) from a tempo reading and the requested tempo."""
    if not isinstance(tempo, dict):
        return None, None, NOT_MEASURED
    whole, first, second = (_number(tempo.get(k), 1, 1000) for k in ("whole", "first", "second"))
    if not (whole and first and second) or max(abs(first / whole - 1), abs(second / whole - 1)) >= HALVES_AGREE:
        return None, None, NOT_SURE
    if (_number(tempo.get("fit"), 0, 1) or 0) < STEADY:
        return None, None, NOT_SURE
    note = None
    asked = _number(asked, *BPM_BOUND)
    if whole > FASTEST_HEARD and not (asked and abs(whole / asked - 1) < OCTAVE_NEAR):
        return None, None, NOT_SURE
    if asked:
        for factor, word in ((0.5, "halved"), (2.0, "doubled")):
            if abs(whole * factor / asked - 1) < OCTAVE_NEAR:
                whole, note = whole * factor, f"{word} to match the requested tempo"
                break
    bpm = _number(round(whole, 1), *BPM_BOUND)
    if bpm is None:
        return None, None, NOT_SURE
    return bpm, round(whole, 2), note


def settle(reading, asked_bpm=None, asked_metre=None) -> Labels:
    """The labels a reading earns. The reading may come from a process the caller does not trust: a value that is not a
    number in range is never a label."""
    reading = reading if isinstance(reading, dict) else {}
    bpm, loop_bpm, bpm_note = _settle_tempo(reading.get("tempo"), asked_bpm)
    return Labels(bpm=bpm, loop_bpm=loop_bpm, metre=min(beats_per_bar(asked_metre), 16), bpm_note=bpm_note)


# ── Where the labels go ──

def file_name(stem: str, labels: Labels) -> str:
    """A stem's name in an export: drums_92bpm.wav, the tempo only where there is one."""
    return f"{stem}.wav" if labels.bpm is None else f"{stem}_{round(labels.bpm)}bpm.wav"


def record(labels: Labels) -> dict:
    """The `musical` part of the record beside the stems: the tempo, or the word for why there is none."""
    out = {"bpm": labels.bpm, "measured_from": MEASURED_FROM}
    return {**out, "bpm_note": labels.bpm_note} if labels.bpm_note else out


def _chunk(name: bytes, body: bytes) -> bytes:
    return name + struct.pack("<I", len(body)) + body + (b"\0" if len(body) % 2 else b"")


def _id3(labels: Labels) -> bytes:
    """An ID3v2.4 tag holding TBPM."""
    def sized(n: int) -> bytes:
        return bytes((n >> shift) & 127 for shift in (21, 14, 7, 0))
    body = b"\x03" + str(round(labels.bpm)).encode("ascii")
    frame = b"TBPM" + sized(len(body)) + b"\0\0" + body
    return _chunk(b"id3 ", b"ID3\x04\0\0" + sized(len(frame)) + frame)


def _acid(labels: Labels, seconds: float) -> bytes:
    """The loop chunk: the tempo and its whole number of beats, never a root note, which a program may transpose by."""
    stretches, no_root = 4, 0
    return _chunk(b"acid", struct.pack("<IHHfIHHf", stretches, no_root, 0x8000, 0.0,
                                       round(seconds * labels.loop_bpm / 60), 8 if labels.metre == 6 else 4,
                                       labels.metre, labels.loop_bpm))


def _seconds(path: Path) -> float:
    """A plain PCM WAV's length. Refuses a file that already carries labels or a signature: neither is written over."""
    size, rate, length = path.stat().st_size, 0, 0
    with path.open("rb") as fh:
        head = fh.read(12)
        if head[:4] != b"RIFF" or head[8:] != b"WAVE":
            raise ValueError(f"{path.name} is not a WAV file")
        while fh.tell() + 8 <= size:
            name, n = struct.unpack("<4sI", fh.read(8))
            if name in (b"id3 ", b"acid", b"C2PA"):
                raise ValueError(f"{path.name} already carries a {name.decode().strip()} chunk")
            if name == b"fmt ":
                body = fh.read(n)
                rate = struct.unpack("<I", body[8:12])[0]
                fh.seek(n % 2, os.SEEK_CUR)
                continue
            length = n if name == b"data" else length
            fh.seek(n + n % 2, os.SEEK_CUR)
    if not rate or not length:
        raise ValueError(f"{path.name} holds no audio")
    return length / rate


def write(stems: list[Path], labels: Labels) -> None:
    """Put the labels on a set of stems and keep them beside it, the audio untouched. Raises when it cannot; the stems are
    then exported as never measured."""
    folder, fresh = stems[0].parent, []
    (folder / LABELS_FILE).unlink(missing_ok=True)
    try:
        for path in stems:
            seconds = _seconds(path)
            if labels.bpm is None:
                continue
            chunks = _acid(labels, seconds) + _id3(labels)
            copy = path.with_name(f".{path.stem}.labelled.wav")
            fresh.append((copy, path))
            shutil.copy(path, copy)
            with copy.open("r+b") as fh:
                fh.seek(0, os.SEEK_END)
                fh.write((b"\0" if fh.tell() % 2 else b"") + chunks)
                size = fh.tell()
                fh.seek(4)
                fh.write(struct.pack("<I", size - 8))
        for copy, path in fresh:
            os.replace(copy, path)
    finally:
        for copy, _path in fresh:
            copy.unlink(missing_ok=True)
    kept = folder / f"{LABELS_FILE}.tmp"
    kept.write_text(json.dumps(asdict(labels)), encoding="utf-8")
    os.replace(kept, folder / LABELS_FILE)


def read(folder: Path | str) -> Labels:
    """The labels a set of stems was written with; a set with none kept was never measured."""
    try:
        kept = json.loads((Path(folder) / LABELS_FILE).read_text(encoding="utf-8"))
        return Labels(**kept)
    except (OSError, ValueError, TypeError):
        return Labels()
