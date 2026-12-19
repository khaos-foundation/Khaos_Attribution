"""A swapped part: what the piece is said to be made of, the splice and its level, and the two refusals."""
import numpy as np
import pytest

from khaos_attribution import finishing as F
from khaos_attribution import part_swap as S
from khaos_attribution import parts as P
from khaos_attribution import provenance_schema_version, validate_provenance_record
from khaos_attribution.engines import capabilities
from khaos_attribution.engines.descriptor import DescriptorError, packaged_descriptor, validate_descriptor
from khaos_attribution.validation import AttributionValidationError

RATE, SECONDS = 16000, 12
TABLE = {"cover_strength": 0.6, "second_cover_strength": 0.3, "own_seed": True, "seconds_max": 120, "says_timing": True}


def _tone(freq, level, seconds=SECONDS):
    t = np.arange(int(RATE * seconds)) / RATE
    return np.repeat((level * np.sin(2 * np.pi * freq * t))[:, None], 2, axis=1).astype(np.float32)


def _hits(level=0.4, late=0.0, every=0.5, seed=1):
    """Noise bursts on a beat with a few left out, so one lag fits best."""
    rng, out = np.random.default_rng(seed), np.zeros((RATE * SECONDS, 2), dtype=np.float32)
    skip = np.random.default_rng(5).random(int(SECONDS / every)) < 0.3
    for i in np.flatnonzero(~skip):
        a = int((i * every + late) * RATE)
        n = min(800, len(out) - a)
        out[a:a + n] += (level * rng.standard_normal(n) * np.exp(-np.arange(n) / 150))[:, None]
    return out


def _stems(drums=None, bass=0.1, other=0.08, vocals=0.0):
    return {"vocals": _tone(500, vocals), "drums": _hits() if drums is None else drums, "bass": _tone(80, bass),
            "other": _tone(330, other)}


def _piece(stems):
    return sum(stems.values())


# ---- what it is made of ----

def test_a_swap_names_each_part_and_a_swap_of_a_swap_names_the_first_piece():
    first = P.made_of("drums", source_id="a")
    assert [(p["part"], p["origin"], p["generation_id"]) for p in first] == [
        ("vocals", "kept", "a"), ("drums", "generated", None), ("bass", "kept", "a"), ("other", "kept", "a")]
    again = {p["part"]: p for p in P.made_of("bass", source_id="b", source_parts=first)}
    assert again["drums"] == {"part": "drums", "origin": "kept", "generation_id": "b"}, "the source made its own drums"
    assert again["other"]["generation_id"] == "a" and again["bass"]["origin"] == "generated"


def test_a_recording_stays_the_listeners_through_every_swap():
    first = P.made_of("drums", source_id=None)
    assert {p["origin"] for p in first if p["part"] != "drums"} == {"supplied_by_listener"}
    again = {p["part"]: p["origin"] for p in P.made_of("bass", source_id="b", source_parts=first)}
    assert again == {"vocals": "supplied_by_listener", "drums": "kept", "bass": "generated", "other": "supplied_by_listener"}
    record = {"parts": first}
    assert P.holds_a_recording(record) and not P.may_be_fingerprinted(record)
    assert P.disclosure(record) == "The drums are AI-generated. The rest was supplied by the listener."
    assert P.disclosure({"parts": P.made_of("bass", source_id="b", source_parts=first)}) == (
        "AI-generated: bass, drums. Supplied by the listener: voice, lead.")


def test_a_piece_made_whole_or_of_khaos_parts_says_nothing_of_a_recording():
    whole, swapped = {"generation_mode": "text2music"}, {"parts": P.made_of("other", source_id="a")}
    assert P.may_be_fingerprinted(whole) and P.may_be_fingerprinted(swapped)
    assert P.disclosure(whole) is None and P.disclosure(swapped) is None and P.split_scope(whole) is None
    assert P.split_scope(swapped) == ("This split is for the new lead only, read from the whole render it was taken from. "
                                      "The other parts keep the split of the piece they came from.")


def test_the_voice_is_never_swapped_and_a_strangers_list_reads_as_none():
    with pytest.raises(ValueError, match="vocals"):
        P.made_of("vocals", source_id="a")
    for junk in ("x", [1], [{"part": "drums"}], [{"part": "horns", "origin": "kept"}], None):
        assert P.of({"parts": junk}) == []


def test_a_swapped_piece_is_reworked_only_where_its_parts_can_still_be_named():
    khaos, mine = {"parts": P.made_of("drums", source_id="a")}, {"parts": P.made_of("drums", source_id=None)}
    for mode in ("repaint", "extend", "retake", "audio2audio", "part_swap"):
        assert P.rework_refused({}, mode) is None
        assert P.rework_refused(khaos, mode) == (P.SWAPPED_REWORK if mode in ("repaint", "extend") else None)
        assert P.rework_refused(mine, mode) == (None if mode == "part_swap" else P.RECORDING_REWORK)


# ---- the record ----

def _record(**over):
    return {"schema_version": "1.0.0", "artist_name": "A", "artist_id": "a", "adapter_version": "r", "adapter_hash": "ab" * 8,
            "prompt": "p", "timestamp": "2026-01-01T00:00:00Z", "base_model": "m", "base_model_licence": "l", **over}


def test_only_a_swap_takes_the_new_record_version():
    """A room on an older contract goes on reading every other piece."""
    assert provenance_schema_version("part_swap") == "1.1.0"
    for mode in ("text2music", "retake", "repaint", "extend", "audio2audio", None):
        assert provenance_schema_version(mode) == "1.0.0"
    parts = P.made_of("drums", source_id="a")
    good = _record(schema_version="1.1.0", generation_mode="part_swap", source_generation_id="a", parts=parts)
    assert validate_provenance_record(good) == good
    for bad in (_record(generation_mode="retake", parts=parts), _record(schema_version="1.1.0"),
                {**good, "schema_version": "1.0.0"}, {k: v for k, v in good.items() if k != "parts"},
                {**good, "parts": parts[:3]}, {**good, "parts": P.made_of("drums", source_id="a")[:3] + [dict(parts[1])]},
                {**good, "parts": [{**p, "origin": "kept", "generation_id": "a"} for p in parts]},
                {**good, "parts": [{**p, "generation_id": None} for p in parts]},
                {**good, "parts": [parts[0], parts[1], parts[2], {**parts[2], "generation_id": "b"}]},
                {**good, "parts": [parts[0], parts[1], {**parts[2], "origin": "generated", "generation_id": None}, parts[3]]},
                {**good, "parts": [{**parts[0], "origin": "generated", "generation_id": None},
                                   {**parts[1], "origin": "kept", "generation_id": "a"}, parts[2], parts[3]]}):
        with pytest.raises(AttributionValidationError):
            validate_provenance_record(bad)


# ---- the engines ----

def test_the_engines_that_rework_swap_a_part_and_mimetic_says_it_cannot():
    sa3, ace = capabilities("stable-audio-3"), capabilities("acestep-1.5")
    for caps in (sa3, ace):
        assert caps["part_swap"] == {"parts": ["drums", "bass", "other"], "seconds_max": 120}
    none = capabilities("mimetic-a0")
    assert none["part_swap"] is None and none["absent"]["rework.part_swap"] == "mimetic-a0 cannot swap one part."


def test_stable_audio_never_starts_a_swap_from_its_pieces_own_seed():
    sa3 = packaged_descriptor("khaos_attribution.engines.sa3").part_swap
    assert S.attempt(sa3, 1) == S.Attempt(1, 0.55, False)
    assert S.attempt(sa3, 2, "missing") == S.Attempt(2, 0.275, False) and S.attempt(sa3, 2, "drifted").cover_strength == 0.55
    assert S.attempt(TABLE, 1).own_seed and not S.attempt(TABLE, 2, "missing").own_seed


def test_a_descriptor_says_it_swaps_exactly_when_it_says_how():
    doc = dict(packaged_descriptor("khaos_attribution.engines.sa3").doc)
    doc.pop("part_swap")
    with pytest.raises(DescriptorError, match="part_swap"):
        validate_descriptor(doc)


# ---- the splice ----

def test_the_kept_parts_are_the_pieces_own_and_only_the_part_changes():
    old, new = _stems(), _stems(drums=_hits(seed=9), bass=0.1, other=0.08)
    piece = _piece(old)
    done = S.splice(piece, old, new, "drums", RATE)
    gain = 10 ** (done.facts["gain_db"] / 20)
    quiet = np.abs(old["drums"]).max(axis=1) + np.abs(new["drums"]).max(axis=1) < 1e-6
    assert quiet.mean() > 0.2
    assert np.allclose(done.audio[quiet], (piece * gain)[quiet], atol=2e-4), "where no drum plays, the piece is untouched"
    assert done.facts["had_part"] and done.facts["timing"]["read"] and abs(done.facts["timing"]["lag_ms"]) <= 8


def test_a_swap_is_as_loud_as_the_piece_and_only_the_new_part_is_held():
    """Drums far peakier than the old ones would hold the whole piece down; they alone give way."""
    old, new = _stems(drums=_hits(0.05), bass=0.25, other=0.2), _stems(drums=_hits(1.4, seed=9), bass=0.25, other=0.2)
    piece = F.finish(_piece(old), RATE, None).samples / 32768.0
    done = S.splice(piece, old, new, "drums", RATE)
    finished = F.finish(done.audio, RATE, None, target_lufs=done.target_lufs).samples / 32768.0
    assert done.target_lufs == pytest.approx(F.integrated_lufs(piece, RATE))
    assert F.integrated_lufs(finished, RATE) == pytest.approx(F.integrated_lufs(piece, RATE), abs=0.3)
    assert F.true_peak_dbtp(finished) <= F.TRUE_PEAK_CEILING_DBTP
    assert 0 < done.facts["part_held_share"] <= S.HELD_SHARE and done.facts["part_held_db"] < 0


def test_a_level_that_would_silence_the_new_part_is_not_reached():
    """A source hotter than any room makes: the piece comes out quieter rather than losing its new part."""
    old, new = _stems(drums=_hits(0.05), bass=0.75, other=0.7), _stems(drums=_hits(1.4, every=0.1, seed=9), bass=0.5, other=0.5)
    done = S.splice(_piece(old), old, new, "drums", RATE)
    assert done.facts["part_held_share"] <= S.HELD_SHARE
    assert F.integrated_lufs(done.audio, RATE) < done.target_lufs - 0.5


def test_a_recording_is_matched_to_what_the_room_would_give_it():
    loud = _tone(330, 0.9) + _hits(0.05)
    assert S.target_of(loud, RATE, recording=False) > -6
    assert S.target_of(loud, RATE, recording=True) == pytest.approx(-14.0, abs=0.1)
    assert S.target_of(np.zeros((RATE * 2, 2)), RATE, recording=True) is None


# ---- when it fails ----

def test_a_part_that_did_not_come_back_is_refused_in_the_persons_words():
    old, new = _stems(), _stems(drums=_hits(0.0005))
    with pytest.raises(S.PartSwapFailed) as no:
        S.splice(_piece(old), old, new, "drums", RATE)
    assert no.value.reason == "missing"
    assert str(no.value) == "No new drums came back, after two tries. Your piece is as it was."
    with pytest.raises(S.PartSwapFailed, match="Your recording is as it was"):
        S.splice(_piece(old), old, new, "drums", RATE, recording=True)


@pytest.mark.parametrize("late, refused", [(0.0, False), (0.032, False), (0.040, True)])
def test_a_part_more_than_the_limit_out_of_time_is_refused(late, refused):
    old, new = _stems(), _stems(drums=_hits(late=late, seed=9))
    if refused:
        with pytest.raises(S.PartSwapFailed, match="did not keep time with your piece") as no:
            S.splice(_piece(old), old, new, "bass", RATE)
        assert no.value.facts["timing"]["lag_ms"] > S.DRIFT_MS
    else:
        assert abs(S.splice(_piece(old), old, new, "bass", RATE).facts["timing"]["lag_ms"]) <= S.DRIFT_MS


def test_timing_that_cannot_be_read_is_recorded_and_never_refused():
    """No drums to read against, or drums that match nothing: delivered, with the reading marked unread."""
    for drums in (np.zeros((RATE * SECONDS, 2), dtype=np.float32), _hits(every=0.37, seed=3)):
        old, new = _stems(drums=drums), _stems(drums=_hits(every=0.61, seed=4))
        assert S.splice(_piece(old), old, new, "drums", RATE).facts["timing"]["read"] is False


def test_an_unread_timing_is_said_on_stable_audio_and_not_on_ace_step():
    unread, read = {"timing": {"read": False}}, {"timing": {"read": True}}
    ace, sa3 = (packaged_descriptor(f"khaos_attribution.engines.{e}").part_swap for e in ("acestep", "sa3"))
    assert S.timing_note(sa3, unread) == S.TIMING_UNREAD and S.timing_note(sa3, read) is None
    assert S.timing_note(ace, unread) is None and S.timing_note(ace, read) is None


def test_two_tries_at_most_and_the_second_follows_less_only_for_a_missing_part():
    old, silent, good = _stems(), _stems(drums=_hits(0.0005)), _stems(drums=_hits(seed=9))
    asked = []

    def render(answers):
        def go(attempt):
            asked.append((attempt.number, attempt.cover_strength, attempt.own_seed))
            return answers[len(asked) - 1]
        return go
    done, used = S.swap(TABLE, render([silent, good]), _piece(old), old, "drums", RATE)
    assert asked == [(1, 0.6, True), (2, 0.3, False)] and used.number == 2 and done.facts["part"] == "drums"
    asked.clear()
    late = _stems(drums=_hits(late=0.08, seed=9))
    with pytest.raises(S.PartSwapFailed, match="did not keep time"):
        S.swap(TABLE, render([late, late]), _piece(old), old, "bass", RATE)
    assert asked == [(1, 0.6, True), (2, 0.6, False)]
    asked.clear()
    with pytest.raises(S.PartSwapFailed, match="No new drums"):
        S.swap(TABLE, render([silent]), _piece(old), old, "drums", RATE, start=2)
    assert len(asked) == 1, "a room that spent the first try has one left"


def test_a_piece_keeps_its_length_whatever_its_render_came_back_as():
    old, new = _stems(), _stems(drums=_hits(seed=9))
    piece, cut = _piece(old), len(_piece(old)) - RATE // 10
    assert len(S.splice(piece, old, {k: v[:cut] for k, v in new.items()}, "drums", RATE).audio) == len(piece)
    assert len(S.splice(piece, old, {k: np.vstack([v, v]) for k, v in new.items()}, "drums", RATE).audio) == len(piece)
    with pytest.raises(ValueError, match="against the piece's"):
        S.splice(piece, old, {k: v[:len(v) // 2] for k, v in new.items()}, "drums", RATE)


def test_audio_of_the_wrong_shape_or_kind_is_a_fault_and_never_a_piece():
    old, new = _stems(), _stems(drums=_hits(seed=9))
    broken = new["drums"].copy()
    broken[5] = np.nan
    for parts, said in (({k: v.T for k, v in new.items()}, "shaped"), ({**new, "bass": new["bass"][:, :1]}, "channels"),
                        ({**new, "drums": broken}, "not numbers")):
        with pytest.raises(ValueError, match=said):
            S.splice(_piece(old), old, parts, "drums", RATE)
    with pytest.raises(ValueError, match="two tries|2 tries"):
        S.swap(TABLE, lambda attempt: new, _piece(old), old, "drums", RATE, start=0)


def test_another_rate_keeps_the_sound_and_its_length():
    tone = _tone(440, 0.5, seconds=3.1)
    there = S.at_rate(tone, RATE, 22050)
    back = S.at_rate(there, 22050, RATE, len(tone))
    assert len(there) == round(len(tone) * 22050 / RATE) and len(back) == len(tone)
    assert np.abs(back[400:-400] - tone[400:-400]).max() < 1e-3
    assert S.at_rate(tone, RATE, RATE, 10).shape == (10, 2)


def test_the_onset_reading_is_librosas():
    """The limits were measured through librosa's onset strength, so this one must give its numbers."""
    librosa = pytest.importorskip("librosa")
    drums = _hits()
    theirs = librosa.onset.onset_strength(y=drums.mean(axis=1), sr=RATE, hop_length=128)
    mine = S.onsets(drums, RATE)
    assert len(mine) == len(theirs) and np.abs(mine - theirs).max() < 1e-3 * theirs.max()
