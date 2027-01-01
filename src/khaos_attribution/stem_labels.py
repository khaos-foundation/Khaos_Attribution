"""The measured tempo and key a separated stem carries: in its file name, its ID3 tags and its "acid" loop chunk, and in
the record beside it. One reading and one rule for both rooms, so the same piece gets the same label in either.

`measure` hears the piece and writes nothing; `settle` turns its reading into labels or says why there are none; `write`
puts the labels on a set of stems. Labels go in after the watermark and before the signature, which seals them.
Measuring needs beat-this, librosa and soundfile, which the room's own environment brings.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import struct
import warnings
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
# How tightly the beats hold one tempo from start to end (1 is exactly) before a loop may be made of it.
STEADY = 0.9
BPM_BOUND = (30.0, 300.0)
# Heard faster than this, a tempo is one only when it was requested: in music with no beat the tracker can hear about 242.
FASTEST_HEARD = 200.0
MIN_BEATS = 8

KEY_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
KEYS = frozenset(f"{name} {mode}" for name in KEY_NAMES for mode in ("major", "minor"))
KEY_SR = 22050
# Krumhansl-Kessler probe-tone ratings, tonic first: the Workshop's key reader, copied (its metadata stage keeps its own).
_KEY_PROFILES = {
    "major": (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88),
    "minor": (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17),
}

NOT_MEASURED = "not measured"
NOT_SURE = "not sure"
MEASURED_FROM = "full mix"
# The labels a set of stems was written with, kept beside it.
LABELS_FILE = ".labels.json"
# A reading is a few numbers and nine key names.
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


def key_of(pitch_classes) -> str | None:
    """The key whose profile best matches twelve pitch-class weights; None when they have no shape."""
    import numpy as np  # noqa: PLC0415
    pitches = np.asarray(pitch_classes, dtype=np.float64)
    if pitches.shape != (12,) or not np.all(np.isfinite(pitches)) or float(np.std(pitches)) < 1e-9:
        return None
    fits = [(float(np.corrcoef(pitches, np.roll(profile, tonic))[0, 1]), f"{KEY_NAMES[tonic]} {mode}")
            for mode, profile in _KEY_PROFILES.items() for tonic in range(12)]
    return max(fits, key=lambda fit: fit[0])[1]


def key_views(mono) -> list[str | None]:
    """The key each of three chroma views hears in audio at KEY_SR."""
    import librosa  # noqa: PLC0415
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        views = (librosa.feature.chroma_cens(y=mono, sr=KEY_SR), librosa.feature.chroma_cqt(y=mono, sr=KEY_SR),
                 librosa.feature.chroma_stft(y=mono, sr=KEY_SR, n_fft=4096, hop_length=2048))
    return [key_of(view.mean(axis=1)) for view in views]


def _read_keys(mono, sr: int) -> list:
    import librosa  # noqa: PLC0415
    audio = librosa.resample(mono, orig_sr=sr, target_sr=KEY_SR)
    half = len(audio) // 2
    return [key_views(part) for part in (audio, audio[:half], audio[half:])]


def measure(audio_path: Path | str) -> dict:
    """What the piece plays, as plain numbers and names: {"tempo": {...} | None, "keys": [[...] * 3] | None}. Never raises:
    what could not be heard is None, and the log says why. Heavy; for a process that ends."""
    reading: dict = {"tempo": None, "keys": None}
    try:
        import soundfile as sf  # noqa: PLC0415
        audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
    except Exception as exc:  # noqa: BLE001 — a label is never worth an export
        log.warning("The piece could not be read to be measured: %s", exc)
        return reading
    for name, read in (("tempo", _read_tempo), ("keys", _read_keys)):
        try:
            reading[name] = read(mono, sr)
        except Exception as exc:  # noqa: BLE001 — as above
            log.warning("The piece's %s could not be measured: %s", name, exc)
    return reading


# ── The rule ──

@dataclass(frozen=True)
class Labels:
    """A set of stems' labels: what each value is, or why there is none. `loop_bpm` is the tempo when it holds steady."""
    bpm: float | None = None
    key: str | None = None
    loop_bpm: float | None = None
    metre: int = 4
    bpm_note: str | None = NOT_MEASURED
    key_note: str | None = NOT_MEASURED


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
    return bpm, (round(whole, 2) if (_number(tempo.get("fit"), 0, 1) or 0) >= STEADY else None), note


def _settle_key(keys) -> tuple[str | None, str | None]:
    """(key, note): the key when all three views hear it in the whole piece and in both halves."""
    if not isinstance(keys, list) or len(keys) != 3 or any(not isinstance(v, list) or len(v) != 3 for v in keys):
        return None, NOT_MEASURED
    heard = [name for views in keys for name in views]
    first = heard[0]
    if isinstance(first, str) and first in KEYS and all(name == first for name in heard):
        return first, None
    return None, NOT_SURE


def settle(reading, asked_bpm=None, asked_metre=None) -> Labels:
    """The labels a reading earns. The reading may come from a process the caller does not trust: a value that is not a
    number in range or a key in KEYS is never a label."""
    reading = reading if isinstance(reading, dict) else {}
    bpm, loop_bpm, bpm_note = _settle_tempo(reading.get("tempo"), asked_bpm)
    key, key_note = _settle_key(reading.get("keys"))
    return Labels(bpm=bpm, key=key, loop_bpm=loop_bpm, metre=min(beats_per_bar(asked_metre), 16),
                  bpm_note=bpm_note, key_note=key_note)


# ── Where the labels go ──

def _short_key(key: str) -> str:
    """A key as ID3's TKEY writes it: "Am", "F#", "Bbm"."""
    name, mode = key.split()
    return name + ("m" if mode == "minor" else "")


def file_name(stem: str, labels: Labels) -> str:
    """A stem's name in an export: drums_92bpm_Amin.wav, each part only where it was measured."""
    parts = [stem]
    if labels.bpm is not None:
        parts.append(f"{round(labels.bpm)}bpm")
    if labels.key is not None:
        name, mode = labels.key.split()
        parts.append(name + mode[:3])
    return "_".join(parts) + ".wav"


def record(labels: Labels) -> dict:
    """The `musical` part of the record beside the stems: every value, or the word for why there is none."""
    out = {"bpm": labels.bpm, "key": labels.key, "measured_from": MEASURED_FROM}
    return {**out, **{k: v for k, v in (("bpm_note", labels.bpm_note), ("key_note", labels.key_note)) if v}}


def _chunk(name: bytes, body: bytes) -> bytes:
    return name + struct.pack("<I", len(body)) + body + (b"\0" if len(body) % 2 else b"")


def _id3(labels: Labels) -> bytes:
    """An ID3v2.4 tag with TBPM and TKEY, whichever were measured; empty when neither was."""
    def sized(n: int) -> bytes:
        return bytes((n >> shift) & 127 for shift in (21, 14, 7, 0))
    frames = b""
    for name, text in ((b"TBPM", labels.bpm and str(round(labels.bpm))), (b"TKEY", labels.key and _short_key(labels.key))):
        if text:
            body = b"\x03" + text.encode("ascii")
            frames += name + sized(len(body)) + b"\0\0" + body
    return _chunk(b"id3 ", b"ID3\x04\0\0" + sized(len(frames)) + frames) if frames else b""


def _acid(labels: Labels, seconds: float, *, pitched: bool) -> bytes:
    """The loop chunk of a steady piece: its tempo, its whole number of beats and, on a pitched stem, its root note."""
    if labels.loop_bpm is None:
        return b""
    stretches, has_root = 4, 2
    root = 48 + KEY_NAMES.index(labels.key.split()[0]) if pitched and labels.key else 0
    return _chunk(b"acid", struct.pack("<IHHfIHHf", stretches | (has_root if root else 0), root, 0x8000, 0.0,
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
            chunks = _acid(labels, _seconds(path), pitched=path.stem != "drums") + _id3(labels)
            if not chunks:
                continue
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
