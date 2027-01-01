"""The labels on a separated stem: what earns one, where each goes, and that the audio and the rest stay as they were."""

import importlib.util
import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from khaos_attribution import stem_labels as L

KEY = "A minor"


def reading(whole=92.1, first=92.0, second=92.2, fit=0.97, key=KEY):
    return {"tempo": {"whole": whole, "first": first, "second": second, "fit": fit}, "keys": [[key] * 3] * 3}


def wav(path, seconds=2.0, rate=48000):
    body = b"\x01\x02\x03\x04" * int(seconds * rate)
    fmt = struct.pack("<HHIIHH", 1, 2, rate, rate * 4, 4, 16)
    path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt
                     + b"data" + struct.pack("<I", len(body)) + body)
    return path


def chunks(path):
    data, pos, out = path.read_bytes(), 12, {}
    assert struct.unpack("<I", data[4:8])[0] == len(data) - 8
    while pos < len(data):
        n = struct.unpack("<I", data[pos + 4:pos + 8])[0]
        out[data[pos:pos + 4]] = data[pos + 8:pos + 8 + n]
        pos += 8 + n + n % 2
    return out


# ── The rule ──

def test_a_reading_that_agrees_with_itself_earns_both_labels():
    got = L.settle(reading())
    assert (got.bpm, got.key, got.loop_bpm, got.bpm_note, got.key_note) == (92.1, KEY, 92.1, None, None)


@pytest.mark.parametrize("tempo", [{"first": 88.0}, {"second": 96.0}, {"whole": None}, {"first": None}])
def test_halves_that_disagree_or_too_few_beats_leave_the_tempo_out_and_the_key_in(tempo):
    got = L.settle(reading(**tempo))
    assert (got.bpm, got.loop_bpm, got.bpm_note, got.key) == (None, None, L.NOT_SURE, KEY)


@pytest.mark.parametrize("asked, bpm, note", [
    (46, 46.0, "halved to match the requested tempo"), (184, 184.2, "doubled to match the requested tempo"),
    (92, 92.1, None), (113, 92.1, None), (None, 92.1, None), (True, 92.1, None)])
def test_only_a_reading_an_octave_from_the_requested_tempo_is_moved_to_it(asked, bpm, note):
    got = L.settle(reading(), asked)
    assert (got.bpm, got.bpm_note) == (bpm, note)
    assert got.loop_bpm == pytest.approx(bpm, abs=0.06)


@pytest.mark.parametrize("heard, asked, bpm", [
    (241.92, None, None), (241.92, 121, None), (241.92, 90, None), (241.92, 240, 241.9), (199.0, None, 199.0), (199.0, 100, 99.5)])
def test_a_tempo_heard_faster_than_music_goes_is_one_only_when_it_was_requested(heard, asked, bpm):
    """241.92 is what the tracker heard in a drone with no beat, steadily from start to end."""
    got = L.settle(reading(whole=heard, first=heard, second=heard, fit=0.95), asked)
    assert got.bpm == bpm and (got.loop_bpm is None) == (bpm is None)
    assert got.key == KEY and (bpm or got.bpm_note == L.NOT_SURE)


def test_a_tempo_that_does_not_hold_steady_is_named_and_never_looped():
    got = L.settle(reading(fit=0.89))
    assert got.bpm == 92.1 and got.loop_bpm is None


def test_one_view_that_hears_another_key_leaves_the_key_out():
    heard = reading()
    heard["keys"] = [[KEY] * 3, [KEY] * 3, [KEY, KEY, "A major"]]
    got = L.settle(heard)
    assert got.key is None and got.key_note == L.NOT_SURE and got.bpm == 92.1


@pytest.mark.parametrize("bad", [
    None, [], "x", {}, {"tempo": [1], "keys": "A minor"}, reading(whole=float("nan")), reading(whole="92", first="92", second="92"),
    reading(whole=True, first=True, second=True), reading(whole=900, first=900, second=900), reading(whole=10 ** 400, first=10 ** 400, second=10 ** 400), reading(whole=5, first=5, second=5)])
def test_a_reading_that_is_not_numbers_in_range_is_never_a_tempo(bad):
    got = L.settle(bad)
    assert got.bpm is None and got.loop_bpm is None and got.bpm_note


@pytest.mark.parametrize("key", ["../../etc/passwd", "a minor", "H major", "A minor\n", None, 7])
def test_a_key_not_on_the_list_is_never_a_label(key):
    assert L.settle(reading(key=key)).key is None


# ── Where the labels go ──

@pytest.mark.parametrize("labels, name", [
    (L.Labels(bpm=92.1, key="A minor"), "drums_92bpm_Amin.wav"), (L.Labels(bpm=92.1), "drums_92bpm.wav"),
    (L.Labels(key="F# major"), "drums_F#maj.wav"), (L.Labels(), "drums.wav")])
def test_a_name_says_only_what_was_measured(labels, name):
    assert L.file_name("drums", labels) == name


def test_the_record_always_answers_and_says_why_a_value_is_missing():
    assert L.record(L.settle(reading())) == {"bpm": 92.1, "key": KEY, "measured_from": "full mix"}
    assert L.record(L.Labels()) == {"bpm": None, "key": None, "measured_from": "full mix",
                                    "bpm_note": "not measured", "key_note": "not measured"}


def test_the_four_stems_are_labelled_and_their_audio_is_untouched(tmp_path):
    stems = [wav(tmp_path / f"{s}.wav") for s in ("vocals", "drums", "bass", "other")]
    before = {p.stem: chunks(p)[b"data"] for p in stems}
    L.write(stems, L.settle(reading(), 92, "3/4"))
    for path in stems:
        got = chunks(path)
        assert got[b"data"] == before[path.stem]
        assert b"TBPM\0\0\0\x03\0\0\x0392" in got[b"id3 "] and b"TKEY\0\0\0\x03\0\0\x03Am" in got[b"id3 "]
        flags, root, _, _, beats, denominator, numerator, bpm = struct.unpack("<IHHfIHHf", got[b"acid"])
        # Drums have no note to follow a project's key by.
        assert (flags, root) == ((4, 0) if path.stem == "drums" else (6, 57))
        assert (beats, numerator, denominator, round(bpm, 1)) == (3, 3, 4, 92.1)
    assert L.read(tmp_path) == L.settle(reading(), 92, "3/4")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([L.LABELS_FILE, *(p.name for p in stems)])


def test_a_piece_with_no_steady_tempo_gets_tags_and_no_loop(tmp_path):
    L.write([wav(tmp_path / "bass.wav")], L.settle(reading(fit=0.5)))
    assert set(chunks(tmp_path / "bass.wav")) == {b"fmt ", b"data", b"id3 "}


def test_a_piece_with_no_labels_leaves_its_stems_byte_for_byte_and_says_why(tmp_path):
    path = wav(tmp_path / "bass.wav")
    before = path.read_bytes()
    L.write([path], L.settle(reading(first=70, key="x")))
    assert path.read_bytes() == before
    assert L.record(L.read(tmp_path))["bpm_note"] == "not sure"


@pytest.mark.parametrize("name", [b"C2PA", b"id3 ", b"acid"])
def test_a_signed_or_labelled_stem_is_refused_and_no_stem_of_the_set_changes(tmp_path, name):
    first, second = wav(tmp_path / "bass.wav"), wav(tmp_path / "other.wav")
    data = second.read_bytes() + name + struct.pack("<I", 2) + b"xx"
    second.write_bytes(data[:4] + struct.pack("<I", len(data) - 8) + data[8:])
    before = {p: p.read_bytes() for p in (first, second)}
    (tmp_path / L.LABELS_FILE).write_text('{"bpm": 200.0}')
    with pytest.raises(ValueError, match="already carries"):
        L.write([first, second], L.settle(reading()))
    assert {p: p.read_bytes() for p in (first, second)} == before
    # Labels an earlier set left never describe this one.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["bass.wav", "other.wav"]


def test_stems_that_were_never_measured_read_as_not_measured(tmp_path):
    assert L.read(tmp_path) == L.Labels()
    (tmp_path / L.LABELS_FILE).write_text("[1]")
    assert L.read(tmp_path) == L.Labels()


def test_other_readers_find_the_tags_and_the_loop_and_a_signature_seals_them(tmp_path):
    C = pytest.importorskip("khaos_attribution.credentials")
    sf = pytest.importorskip("soundfile")
    if not C.available():
        pytest.skip("c2pa is not installed")
    path = wav(tmp_path / "bass.wav")
    L.write([path], L.settle(reading()))
    identity = C.load_identity(tmp_path / "id", product="test", organisation="test")
    facts = {"artist_id": "a", "adapter_hash": "0" * 64, "generation_id": "g", "watermark_id": 1,
             "timestamp": "2027-01-01T00:00:00Z", "base_model": "b"}
    C.sign_file(path, facts, identity, product="test", version="0")
    assert C.condition(path) == "intact"
    info = sf.info(str(path), verbose=True).extra_info
    assert "Meter     : 4/4" in info and "Tempo     : 92.09999" in info
    data = path.read_bytes()
    path.write_bytes(data.replace(b"TBPM\0\0\0\x03\0\0\x0392", b"TBPM\0\0\0\x03\0\0\x0393"))
    assert C.condition(path) == "broken"


# ── The model's file ──

@pytest.fixture
def publisher(monkeypatch, tmp_path):
    """A publisher and a mirror on one local port; `served` names what each path answers."""
    served, asked = {}, []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            body = served.get(self.path)
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Length", str(len(body or b"")))
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *args):
            pass
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("KHAOS_WEIGHTS_URL", f"{base}/mirror")
    monkeypatch.setattr(L, "BEAT_MODEL_URL", f"{base}/model.ckpt")
    monkeypatch.setattr(L, "BEAT_MODEL_SIZE", 5)
    monkeypatch.setattr(L, "BEAT_MODEL_SHA256", L.hashlib.sha256(b"model").hexdigest())
    monkeypatch.setattr(L, "beat_model_path", lambda: tmp_path / "hub" / L.BEAT_MODEL_FILE)
    yield served, asked, f"/mirror/urls/127.0.0.1:{server.server_port}/model.ckpt"
    server.shutdown()


def test_the_model_comes_from_its_publisher_then_the_mirror_and_only_as_pinned(publisher):
    from khaos_attribution.weights import MirrorError
    served, asked, mirror = publisher
    served["/model.ckpt"] = b"wrong"
    with pytest.raises(MirrorError):
        L.fetch_beat_model()
    assert not L.beat_model_ready() and asked == ["/model.ckpt", mirror]
    served[mirror] = b"model"
    L.fetch_beat_model()
    assert L.beat_model_ready()
    asked.clear()
    L.fetch_beat_model()
    assert asked == []


def test_a_missing_model_costs_the_tempo_alone_and_is_never_fetched(publisher, tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    _served, asked, _mirror = publisher
    monkeypatch.setattr(L, "_read_keys", lambda mono, sr: [[KEY] * 3] * 3)
    assert L.measure(wav(tmp_path / "x.wav")) == {"tempo": None, "keys": [[KEY] * 3] * 3}
    assert asked == []


def test_a_file_that_cannot_be_heard_is_a_reading_of_nothing(tmp_path):
    (tmp_path / "x.wav").write_bytes(b"not audio")
    assert L.measure(tmp_path / "x.wav") == {"tempo": None, "keys": None}


# ── Hearing ──

needs_tracker = pytest.mark.skipif(
    not all(importlib.util.find_spec(m) for m in ("torch", "beat_this", "librosa", "soundfile"))
    or not L.beat_model_ready(), reason="the beat tracker or its model is not installed")


@needs_tracker
def test_a_click_track_in_a_key_gets_its_tempo_and_key_and_a_tone_gets_no_tempo(tmp_path):
    import numpy as np
    import soundfile as sf
    rate, seconds, bpm = 44100, 30, 104
    t = np.arange(rate * seconds) / rate
    out = np.zeros(len(t))
    chords = [(57, 60, 64), (62, 65, 69), (64, 68, 71), (57, 60, 64)]   # A minor: i iv V i
    for n in range(int(seconds * bpm / 60)):
        at = int(n * 60 / bpm * rate)
        length = min(int(rate * 60 / bpm), len(t) - at)
        s = np.arange(length) / rate
        out[at:at + length] += 0.5 * np.exp(-s * 60) * np.sin(2 * np.pi * 110 * s * np.exp(-s * 20))
        out[at:at + int(0.02 * rate)][:length] += 0.2 * np.random.default_rng(n).standard_normal(min(int(0.02 * rate), length))
        for note in chords[n // 4 % 4]:
            out[at:at + length] += 0.08 * np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * s) * np.exp(-s * 2)
    sf.write(tmp_path / "clicks.wav", (out / np.abs(out).max() * 0.8).astype("float32"), rate)
    got = L.settle(json.loads(json.dumps(L.measure(tmp_path / "clicks.wav"))), bpm)
    assert got.bpm == pytest.approx(bpm, abs=0.3) and got.loop_bpm and got.key == KEY
    sf.write(tmp_path / "tone.wav", (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32"), rate)
    assert L.settle(L.measure(tmp_path / "tone.wav"), bpm).bpm is None
