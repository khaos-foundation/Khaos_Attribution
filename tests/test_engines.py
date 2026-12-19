"""The socket: every known engine ships a descriptor the schema accepts, read without importing its code; the
ACE-Step descriptor says what both rooms used to carry as constants; the pins helper reads a checkout and nothing
else."""
import re
import subprocess

import pytest

from khaos_attribution import engines as E
from khaos_attribution.engines import pins
from khaos_attribution.engines.descriptor import Descriptor, DescriptorError, validate_descriptor


def test_every_known_engine_has_a_valid_descriptor_read_as_data():
    for engine_id in E.KNOWN_ENGINES:
        d = E.descriptor(engine_id)
        assert d.id == engine_id and d.default_variant in d.variants
    assert set(E.descriptors()) == set(E.KNOWN_ENGINES)
    with pytest.raises(E.EngineUnavailable):
        E.descriptor("no-such-engine")


def test_the_acestep_descriptor_carries_the_facts_the_rooms_pinned_as_constants():
    d = E.descriptor("acestep-1.5")
    assert d.commit == "ca1e85fe9430179831e6bc6be790c332190a3866"
    assert d.variant_config("turbo") == "acestep-v15-turbo" and d.variant_config("base") == "acestep-v15-base"
    assert d.render_defaults("turbo") == {"steps": 20, "shift": 3.0, "guidance_scale": 7.0, "cfg_interval_start": 0.0,
                                          "cfg_interval_end": 1.0, "dcw_enabled": False}
    assert d.adapter_strength == 0.75
    assert d.render_defaults("base")["steps"] == 32 and d.render_defaults("base")["dcw_enabled"] is False
    assert d.render_settings("turbo", steps=0, shift=None) == d.render_defaults("turbo")
    assert d.render_settings("base", steps=20, dcw_enabled=True)["steps"] == 20
    assert d.render_settings("nowhere")["steps"] == 20, "an unknown variant resolves on the default's row"
    with pytest.raises(TypeError):
        d.render_settings("turbo", colour="blue")
    assert d.step_clamp("turbo") is None and d.step_clamp("base") is None, "the renderer lifts the engine's clamp"
    assert d.bound("duration_seconds") == (5, 600) and d.bound("takes") == (1, 16)
    assert list(d.vocal_languages) == ["en", "es", "fr", "de", "it", "pt", "ja", "ko", "zh"] and d.default_vocal_language == "en"
    assert d.sings and d.conditioning["lyrics"] and "repaint" in d.rework_modes
    assert d.supports("mps", "train") and not d.supports("cpu", "train")
    assert [w["repo"] for w in d.weights] == ["ACE-Step/Ace-Step1.5", "ACE-Step/acestep-v15-base"]
    assert d.adapter["type"] == "lokr" and d.licence["name"] == "MIT" and d.sample_rate == 48000


def test_a_descriptor_that_says_too_little_or_contradicts_itself_is_refused():
    good = E.descriptor("mock").doc
    with pytest.raises(DescriptorError, match="default_variant"):
        validate_descriptor({**good, "default_variant": "nope"})
    with pytest.raises(DescriptorError, match="lacks render settings"):
        validate_descriptor({**good, "variants": {"turbo": {"render": {"steps": 8}}}})
    with pytest.raises(DescriptorError):
        validate_descriptor({k: v for k, v in good.items() if k != "licence"})


def test_a_descriptor_states_its_strength_or_is_refused():
    """No fallback: a descriptor that leaves the artist strength unsaid does not load, and every shipped one says it."""
    good = E.descriptor("mock").doc
    with pytest.raises(DescriptorError, match="adapter_strength"):
        validate_descriptor({k: v for k, v in good.items() if k != "adapter_strength"})
    with pytest.raises(DescriptorError, match="adapter_strength"):
        validate_descriptor({**good, "adapter_strength": 0})
    assert {e: E.descriptor(e).adapter_strength for e in E.KNOWN_ENGINES} == {
        "acestep-1.5": 0.75, "stable-audio-3": 0.85, "mimetic-a0": 0.85, "mock": 0.85}
    from khaos_attribution.engines.mock.render import Renderer  # noqa: PLC0415
    assert Renderer().default_adapter_scale == 0.85 and Renderer(default_adapter_scale=0.6).default_adapter_scale == 0.6


def test_the_steps_bound_reads_per_variant_and_as_one_bound():
    """A bound set per variant reads for the variant and as the envelope when none is named; one bound still reads;
    a per-variant bound must name every variant and hold the variant's own default."""
    good = E.descriptor("mock").doc
    two = {**good, "variants": {"turbo": good["variants"]["turbo"], "base": {"render": {**good["variants"]["turbo"]["render"], "steps": 32}}}}
    d = Descriptor(validate_descriptor({**two, "bounds": {**good["bounds"], "steps": {"turbo": [1, 60], "base": [8, 200]}}}))
    assert d.bound("steps", "turbo") == (1, 60) and d.bound("steps", "base") == (8, 200)
    assert d.bound("steps") == (1, 200), "the envelope, so a caller that knows no variant refuses nothing"
    assert d.bound("steps", "nowhere") == (1, 60), "an unknown variant resolves on the default's bound"
    assert d.bound("takes") == (1, 16) and d.bound("takes", "turbo") == (1, 16), "one bound reads with or without a variant"
    single = Descriptor(validate_descriptor(two))
    assert single.bound("steps") == single.bound("steps", "base") == (1, 200)
    with pytest.raises(DescriptorError, match="covers every variant"):
        validate_descriptor({**two, "bounds": {**good["bounds"], "steps": {"turbo": [1, 60]}}})
    with pytest.raises(DescriptorError, match="outside its own bound"):
        validate_descriptor({**two, "bounds": {**good["bounds"], "steps": {"turbo": [1, 60], "base": [1, 20]}}})
    with pytest.raises(DescriptorError):
        validate_descriptor({**good, "bounds": {**good["bounds"], "steps": {"turbo": [1]}}})
    ace = E.descriptor("acestep-1.5")
    assert ace.bound("steps", "turbo") == (1, 200) and ace.bound("steps", "base") == (1, 200) and ace.bound("steps") == (1, 200)
    caps = E.capabilities("acestep-1.5")
    assert caps["bounds"]["steps"] == [1, 200] and caps["variants"]["base"]["steps"] == [1, 200]


def test_the_turbo_notes_say_what_a_room_shows():
    ace = E.descriptor("acestep-1.5")
    notes = ace.variant_notes("turbo")
    assert len(notes) == 3 and ace.variant_notes("base") == () and ace.variant_notes("nowhere") == ()
    assert "classifier-free guidance" in notes[0] and "20 steps" in notes[1] and "lifts" in notes[1] and "0.75" in notes[2]
    assert E.capabilities("acestep-1.5")["variants"]["turbo"]["notes"] == list(notes)
    with pytest.raises(DescriptorError):
        validate_descriptor({**ace.doc, "variants": {**ace.variants, "turbo": {**ace.variants["turbo"], "notes": [""]}}})


def test_the_engine_object_carries_its_descriptor_and_an_unknown_id_is_refused():
    assert E.engine("mock").descriptor.id == "mock"
    assert E.engine("acestep-1.5").descriptor.id == "acestep-1.5", "the package imports without ACE-Step installed"
    with pytest.raises(E.EngineUnavailable):
        E.engine("nope")


def test_the_pins_helper_reads_a_checkout_and_never_guesses(tmp_path, monkeypatch):
    assert pins.checkout_commit(None) is None and pins.checkout_commit(tmp_path) is None
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x"], check=True)
    sha = pins.checkout_commit(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", sha)
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    assert "GIT_DIR" not in pins.git_env() and pins.checkout_commit(tmp_path) == sha, "an inherited GIT_DIR never redirects the question"


def test_without_git_the_pins_helper_reads_heads_own_files(tmp_path, monkeypatch):
    """A clone on a machine whose git has gone: a detached SHA, a loose ref and a packed ref are read; nothing else."""
    sha = "a" * 40
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)

    def no_git(cmd, *a, **k):
        raise FileNotFoundError(2, "The system cannot find the file specified")
    monkeypatch.setattr(pins.subprocess, "run", no_git)
    (git / "HEAD").write_text(sha + "\n")
    assert pins.checkout_commit(tmp_path) == sha
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    assert pins.checkout_commit(tmp_path) is None, "a ref that names nothing is not guessed"
    (git / "packed-refs").write_text(f"# pack-refs with: peeled fully-peeled sorted\n{'b' * 40} refs/heads/main\n")
    assert pins.checkout_commit(tmp_path) == "b" * 40
    (git / "refs" / "heads" / "main").write_text(sha + "\n")
    assert pins.checkout_commit(tmp_path) == sha, "a loose ref is newer than the packed one"
    (git / "HEAD").write_text("not a sha\n")
    assert pins.checkout_commit(tmp_path) is None
    (git / "HEAD").write_bytes(b"\xff\xfe")
    assert pins.checkout_commit(tmp_path) is None, "an unreadable HEAD is None, never an exception"


def test_a_clone_git_refuses_is_read_from_its_files(tmp_path, monkeypatch):
    """git present but failing on the clone (a stub, a refused ownership): its HEAD is still read, never guessed."""
    sha = "c" * 40
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text(sha + "\n")
    monkeypatch.setattr(pins.subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 128, "", "fatal"))
    assert pins.checkout_commit(tmp_path) == sha


def test_capabilities_say_what_a_form_may_offer_and_explain_each_control_it_must_hide():
    """Both rooms hide a control the engine lacks and say why in the contract's words."""
    ace = E.capabilities("acestep-1.5")
    assert ace["sings"] and ace["musical"] and ace["absent"] == {} and ace["bounds"]["duration"] == [5, 600]
    assert ace["variants"]["turbo"]["step_clamp"] is None and ace["default_variant"] == "turbo"
    sa3 = E.capabilities("stable-audio-3")
    assert not sa3["sings"] and not sa3["musical"] and sa3["bounds"]["duration"] == [5, 120]
    assert sa3["absent"]["lyrics"].startswith("Stable Audio 3 Medium does not sing")
    assert sa3["absent"]["musical"] == ("Stable Audio 3 Medium takes no tempo, key or time signature; "
                                        "describe the feel in the prompt instead.")
    assert not [k for k in sa3["absent"] if k.startswith("rework.")], "Stable Audio 3 does every rework the rooms offer"
    assert sa3["rework_modes"] == ["retake", "repaint", "extend", "audio2audio", "part_swap"]
    assert sa3["parts_in_one_pass"] and not ace["parts_in_one_pass"], "ACE-Step fixes one part a render"
    assert E.capabilities("mimetic-a0")["absent"]["rework.extend"] == "mimetic-a0 cannot make a piece longer."
    assert sa3["vocal_languages"] == {} and sa3["sample_rate"] == 44100
    assert E.capabilities("mock")["absent"] == {}
    with pytest.raises(E.EngineUnavailable):
        E.capabilities("no-such-engine")


def test_an_adapter_renders_at_the_row_of_the_contract_it_was_trained_under():
    """A default chosen later for other adapters never reaches an older one; no version means the oldest row."""
    from khaos_attribution.engines import descriptor

    d = descriptor("acestep-1.5")
    old = d.render_row("turbo", "0.20.0")
    assert (old["steps"], old["dcw_enabled"], old["adapter_strength"]) == (8, True, 0.85)
    assert d.render_row("turbo", None)["steps"] == 8
    assert d.render_row("turbo", "0.45.6")["steps"] == 8, "the September adapters' row holds through the 27 October contract"
    assert d.render_row("turbo", "0.45.7")["steps"] == 20, "the adapters heard on 30 October were trained under 0.45.7"
    new = d.render_row("turbo", "0.46.0")
    assert (new["steps"], new["dcw_enabled"], new["adapter_strength"]) == (20, False, 0.75)
    assert d.render_row("turbo", "0.46.3") == new
    base_old, base_new = d.render_row("base", "0.30.0"), d.render_row("base", "0.46.2")
    assert base_old["adapter_strength"] == 0.85 and base_new["adapter_strength"] == 0.75
    assert base_old["steps"] == base_new["steps"], "the base row itself did not change"
    assert set(new) == set(d.render_setting_keys) | {"adapter_strength"}
