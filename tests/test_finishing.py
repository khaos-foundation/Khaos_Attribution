"""The last steps of every piece: one level, room for the mark, the mark last, and a measurement that changes nothing;
and BS.1770-4 itself against signals of known loudness."""
import hashlib
import logging
import math

import numpy as np
import pytest

from khaos_attribution import finishing as F
from khaos_attribution.watermark import Mark, pcm16

SR = 48000
ID = 50485


def _sine(dbfs, seconds=5.0, freq=997.0, sr=SR, channels=2):
    t = np.arange(int(sr * seconds)) / sr
    return np.repeat((10 ** (dbfs / 20) * np.sin(2 * np.pi * freq * t))[:, None], channels, axis=1).astype(np.float32)


class _Marker:
    """Adds a fixed tone and keeps what it was handed and what it gave back."""

    def __init__(self, level_db=-40.0):
        self.level_db, self.given, self.returned, self.asked = level_db, None, None, None

    def embed_verified(self, audio, sr, watermark_id, **asked):
        self.given, self.asked = audio.copy(), (watermark_id, asked)
        marked = audio + _sine(self.level_db, len(audio) / sr, 440.0, sr, audio.shape[1])[:len(audio)]
        self.returned = (pcm16(marked) / 32768.0).astype(np.float32)
        return self.returned, 1.5


# ---- the order ----

@pytest.mark.parametrize("dbfs", [-3.0, -30.0])
def test_the_mark_is_the_last_change_to_the_samples(dbfs):
    """A loud piece and a quiet one are levelled before they are marked, and the samples handed back are the marker's."""
    marker = _Marker()
    done = F.finish(_sine(dbfs), SR, ID, marker=marker)
    assert F.integrated_lufs(marker.given, SR) == pytest.approx(-14.0, abs=0.05)
    assert done.samples.dtype == np.int16 and np.array_equal(done.samples / 32768.0, marker.returned)
    assert marker.asked == (ID, {"as_pcm16": True}) and done.strength == 1.5


def test_the_finished_piece_says_which_quieter_copy_its_mark_was_worked_out_on():
    """A mark worked out on the host leaves mark_copy_db None and every other field as it was; a copy's drop is carried."""
    host_mark = F.finish(_sine(-9.0, seconds=1.0), SR, ID, marker=_Marker())
    assert host_mark.mark_copy_db is None and host_mark.strength == 1.5

    class Copied(_Marker):
        def embed_verified(self, audio, sr, watermark_id, **asked):
            return Mark(*super().embed_verified(audio, sr, watermark_id, **asked), copy_db=6.0)

    copied = F.finish(_sine(-9.0, seconds=1.0), SR, ID, marker=Copied())
    assert copied.mark_copy_db == 6.0 and copied.strength == 1.5
    assert np.array_equal(copied.samples, host_mark.samples) and copied.loudness == host_mark.loudness
    assert F.Finished(host_mark.samples, 1.5, None).mark_copy_db is None
    assert F.finish(_sine(-9.0, seconds=1.0), SR, None).mark_copy_db is None


def test_a_file_written_from_the_samples_holds_exactly_them(tmp_path):
    """The 16-bit write is no change after the mark: what is read from the file is what the mark was read in."""
    sf = pytest.importorskip("soundfile")
    marker = _Marker()
    done = F.finish(_sine(-9.0, seconds=1.0), SR, ID, marker=marker)
    sf.write(str(tmp_path / "piece.wav"), done.samples, SR, subtype="PCM_16")
    back, _ = sf.read(str(tmp_path / "piece.wav"), dtype="float32", always_2d=True)
    assert np.array_equal(back, marker.returned)


def test_the_level_leaves_the_mark_its_room_under_the_ceiling():
    """A piece its peak holds back stops the headroom short of the ceiling, and the marked piece stays under it."""
    clicks = np.zeros((SR * 5, 2), dtype=np.float32)
    clicks[::SR // 4] = 0.5
    marker = _Marker()
    done = F.finish(clicks, SR, ID, marker=marker)
    assert F.true_peak_dbtp(marker.given) == pytest.approx(-1.0 - F.MARK_HEADROOM_DB, abs=0.01)
    assert done.loudness["peak_limited"] and done.loudness["under_ceiling"] and not done.loudness["on_target"]
    unmarked = F.finish(clicks, SR, None).loudness
    assert unmarked["mark_headroom_db"] == 0.0 and unmarked["output_true_peak_dbtp"] == pytest.approx(-1.0, abs=0.01)
    assert unmarked["under_ceiling"], "a piece held exactly at its ceiling is not over it"


def test_the_report_measures_the_finished_samples():
    """The output figures are read from the marked samples, not worked out from the gain."""
    done = F.finish(_sine(-30.0), SR, ID, marker=_Marker(-20.0))
    said = done.loudness
    assert said["output_lufs"] == pytest.approx(F.integrated_lufs(done.samples / 32768.0, SR), abs=1e-3)
    assert said["output_lufs"] != pytest.approx(said["input_lufs"] + said["gain_db"], abs=0.1)
    assert said["input_lufs"] == pytest.approx(-30.0, abs=0.1) and said["on_target"] == (abs(said["output_lufs"] + 14) <= 0.5)


def test_a_piece_over_its_ceiling_is_reported_and_left_as_marked(caplog):
    """A mark louder than its headroom takes the piece over: the report says so and the samples are the marker's still."""
    clicks = np.zeros((SR * 5, 2), dtype=np.float32)
    clicks[27::SR // 4] = 0.5      # on the crests of the marker's 440 Hz tone
    marker = _Marker(-12.0)
    with caplog.at_level(logging.WARNING):
        done = F.finish(clicks, SR, ID, marker=marker)
    assert done.loudness["under_ceiling"] is False and "over its ceiling" in caplog.text
    assert np.array_equal(done.samples / 32768.0, marker.returned)


def test_a_level_that_cannot_be_set_still_leaves_the_piece_marked(monkeypatch, caplog):
    monkeypatch.setattr(F, "integrated_lufs", lambda *a: 1 / 0)
    marker, audio = _Marker(), _sine(-9.0, seconds=1.0)
    done = F.finish(audio, SR, ID, marker=marker)
    assert done.loudness is None and done.strength == 1.5 and np.array_equal(marker.given, audio)
    assert "could not be set" in caplog.text


def test_a_mark_that_cannot_be_embedded_raises():
    class Broken:
        def embed_verified(self, *a, **k):
            raise RuntimeError("no model")
    with pytest.raises(RuntimeError, match="no model"):
        F.finish(_sine(-9.0, seconds=1.0), SR, ID, marker=Broken())


def test_no_level_asked_leaves_the_level_and_no_mark_asked_leaves_no_strength():
    marker, audio = _Marker(), _sine(-9.0, seconds=1.0)
    assert F.finish(audio, SR, ID, target_lufs=None, marker=marker).loudness is None
    assert np.array_equal(marker.given, audio)
    plain = F.finish(audio, SR, None, target_lufs=None)
    assert plain.strength is None and np.array_equal(plain.samples, pcm16(audio))


def test_silence_is_left_as_rendered_and_says_so():
    silent = np.zeros((SR * 2, 2), dtype=np.float32)
    done = F.finish(silent, SR, None)
    assert not done.samples.any() and done.loudness["gain_db"] == 0.0 and "note" in done.loudness
    assert done.loudness["output_lufs"] is None and done.loudness["output_true_peak_dbtp"] is None


def test_the_same_audio_gives_the_same_samples_in_every_room_and_version():
    """Pinned: a change to these bytes changes every piece both rooms make, so it is a version of its own."""
    audio = _sine(-9.0, 2.0) + _sine(-20.0, 2.0, 3100.0)
    done = F.finish(audio, SR, ID, marker=_Marker())
    assert hashlib.sha256(done.samples.astype("<i2").tobytes()).hexdigest() == PINNED


PINNED = "a3b3563d895858cbce13350032e5ec3ce315db6bb62093911c341125b68ab906"


# ---- BS.1770-4 ----

def test_k_weighting_is_the_recommendations_table_at_48k():
    (b1, a1), (b2, a2) = F.k_weighting_biquads(48000)
    assert np.allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-6)
    assert np.allclose(a1, [1.0, -1.69065929318241, 0.73248077421585], atol=1e-6)
    assert np.allclose(b2, [1.0, -2.0, 1.0], atol=1e-6)
    assert np.allclose(a2, [1.0, -1.99004745483398, 0.99007225036621], atol=1e-6)


@pytest.mark.parametrize("dbfs", [-23.0, -20.0, -14.0])
@pytest.mark.parametrize("sr", [44100, 48000])
def test_a_stereo_tone_reads_its_level(dbfs, sr):
    assert F.integrated_lufs(_sine(dbfs, sr=sr), sr) == pytest.approx(dbfs, abs=0.1)


def test_one_channel_is_three_db_under_two_and_the_gate_drops_silence():
    assert F.integrated_lufs(_sine(-20.0, channels=1), SR) == pytest.approx(-23.0, abs=0.1)
    padded = np.concatenate([np.zeros((SR * 4, 2), dtype=np.float32), _sine(-23.0, seconds=20.0)])
    assert F.integrated_lufs(padded, SR) == pytest.approx(-23.0, abs=0.1)
    quiet, loud = _sine(-36.0, 10.0), _sine(-23.0, 60.0)
    assert F.integrated_lufs(np.concatenate([quiet, loud, quiet]), SR) == pytest.approx(-23.0, abs=0.1)


def test_silence_and_short_audio_have_no_loudness():
    assert F.integrated_lufs(np.zeros((SR, 2)), SR) == -math.inf and F.integrated_lufs(np.zeros((100, 2)), SR) == -math.inf
    assert F.true_peak_dbtp(np.zeros((SR, 1))) == -math.inf and F.true_peak_dbtp(np.zeros((0, 2))) == -math.inf


def test_the_true_peak_sees_between_the_samples():
    assert F.true_peak_dbtp(_sine(-6.0)) == pytest.approx(-6.0, abs=0.05)
    # A quarter-rate tone sampled 45 degrees off its crest: its samples read 3 dB low.
    tone = 0.5 * np.sin(2 * np.pi * (SR / 4) * np.arange(SR) / SR + np.pi / 4)
    assert np.abs(tone).max() < 0.36 and F.true_peak_dbtp(tone) == pytest.approx(20 * math.log10(0.5), abs=0.1)
