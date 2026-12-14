"""The translator's prompt, lint and fallback chain, with a fake model; nothing is loaded."""

import json
import signal
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from khaos_attribution import translation as T
from khaos_attribution.prompt_expansion import tidy_caption

POOL = ["Melancholic ambient piano over a soft synth pad, warm tape hiss and a slow drum machine pulse.",
        "Warm strings swell over a gentle electric piano with lush reverb and a dreamy texture.",
        "Dark techno with a driving kick, distorted bass and metallic percussion under filtered synth pads."]
REQ = "sad solo piano for a rainy night"
GOOD = ("A melancholic solo piano for a rainy night, sad and intimate, with warm tape hiss and lush reverb "
        "around every note.")
TAIL = " with warm tape hiss and lush reverb around every slow, intimate note of the night."


def fake(*answers):
    calls = []

    def llm(prompt, temperature=0.0, seed=None, timeout=None):
        calls.append({"prompt": prompt, "temperature": temperature, "seed": seed, "timeout": timeout})
        return answers[min(len(calls), len(answers)) - 1]
    llm.calls = calls
    return llm


def lint(request, text, instrumental=True):
    return T.lint_translation(request, text, instrumental=instrumental, pool=POOL)[1]


# ── the request check, shared by the translator and the 5Hz LM ──

def test_an_instrumental_caption_with_any_voice_is_rejected():
    """Every form of a voice, even denied ("no vocals"), is a vocal on an instrumental caption."""
    for words in ("vocals", "a voice", "singing", "spoken words", "lyrics", "ethereal vox", "a cappella layers",
                  "ooh-ing", "murmured words", "beatboxed rhythm", "chanted syllables", "a choral hymn",
                  "an operatic swell", "a crooner", "rapped verses", "a vocalist's breath", "whispery lines",
                  "the singer's tone", "scat", "yodel", "ad-libs", "no vocals at all"):
        reasons = T.check_caption("sad piano", f"sad piano with {words}", instrumental=True)
        assert any(r.startswith("vocal_on_instrumental") for r in reasons), words
    assert T.check_caption("sad piano", "sad piano with soft vocals", instrumental=False) == []
    assert T.vocal_hits("an alto saxophone and a tenor sax, single notes") == []


def test_a_clock_time_the_strip_missed_is_rejected():
    """Clock times, marks, spelled-out durations and ordinal minutes are timestamps."""
    for caption in ("sad piano. At the two-minute mark it swells.", "sad piano, swelling at 1:26",
                    "sad piano returning after thirty seconds", "sad piano lasting ten minutes",
                    "sad piano around the second minute", "sad piano at ninety seconds it explodes"):
        assert any(r.startswith("clock_time") for r in T.check_caption("sad piano", caption, instrumental=True)), caption


def test_a_caption_that_drops_the_request_is_rejected():
    """Under the floor of a two-word request; filler words are not asked for; one word is not measured."""
    assert T.check_caption(REQ, "ambient techno with a four on the floor kick", instrumental=True) == ["answered:0.00"]
    assert T.ANSWERED_FLOOR == 0.5
    assert T.check_caption("something tense for a stealth level", "a tense stealth-level cue", instrumental=True) == []
    assert T.check_caption("piano", "ambient techno with a kick drum", instrumental=True) == []


# ── the lint: what the body names ──

def test_lint_passes_a_faithful_translation():
    assert lint(REQ, GOOD) == []


def test_a_copied_request_is_no_translation_on_its_own():
    """A leading copy of the request adds no new words: alone or with a few words it is refused."""
    assert any(r.startswith("repeats_request") for r in lint(REQ, "Sad solo piano for a rainy night."))
    assert any(r.startswith("repeats_request") for r in lint(REQ, "Sad solo piano for a rainy night, lush reverb."))
    assert any(r.startswith("answered") for r in lint(REQ, "A" + TAIL))


FUNK_REQ = "Upbeat funky guitar track with hip hop drums and bass"
FUNK = (FUNK_REQ + ", featuring a driving, danceable groove, a punchy electric bass, and crisp drum kit that lock into "
        "a steady beat, while a wah-wah–treated electric guitar adds rhythmic stabs and melodic fills with a warm, "
        "tight swagger.")
FUNK_POOL = POOL + ["Funky wah-wah guitar stabs over a tight breakbeat with warm tape saturation."]


def test_a_kept_copy_of_the_request_says_what_it_asks():
    """A caption opening with the request verbatim keeps its moods and words; the model's own body still adds them."""
    assert T.lint_translation(FUNK_REQ, FUNK, instrumental=True, pool=FUNK_POOL) == (FUNK, [])
    body_only = T.lint_translation(FUNK_REQ, "A" + FUNK[len(FUNK_REQ):], instrumental=True, pool=FUNK_POOL)[1]
    assert "mood_dropped:upbeat" in body_only and any(r.startswith("answered") for r in body_only)
    out = T.translate(FUNK_REQ, FUNK_POOL, instrumental=True, pool=FUNK_POOL, llm=fake(f"Caption: {FUNK}"))
    assert out["caption"] == FUNK and out["attempts"] == 1


def test_a_body_that_contradicts_its_kept_copy_is_refused():
    """The copy says the request; a body that flips, denies or adds against it is still a changed request."""
    def reasons(request, text):
        return T.lint_translation(request, text, instrumental=True, pool=FUNK_POOL)[1]
    assert "mood_opposite:upbeat->melancholic" in reasons(FUNK_REQ, FUNK.replace("danceable", "melancholic"))
    assert "negated_request:upbeat" in reasons(FUNK_REQ, FUNK.replace("a driving, danceable groove",
                                                                      "a groove that is no longer upbeat"))
    assert "negated_request:bass" in reasons(FUNK_REQ, FUNK.replace("a punchy electric bass", "no bass at all"))
    no_drums = "Upbeat funky guitar, no drums"
    assert any(r.startswith("denied:") for r in reasons(no_drums, FUNK.replace(FUNK_REQ, no_drums)))
    calm = "warm strings, no drums"
    assert any(r.startswith("denied:") for r in reasons(calm, "Warm strings, no drums, then a driving kick and metallic "
                                                        "percussion arrive with hats ticking over lush reverb and a "
                                                        "dreamy texture."))
    assert any(r.startswith("invented_noun:") for r in reasons(FUNK_REQ, FUNK.replace("electric guitar", "saxophone")))


def test_the_pool_lends_no_instrument_when_the_request_names_one():
    """Asked for strings and a harp, a synth pad and bass from the artist's pool are replacements."""
    reasons = lint("warm strings and a soft harp", "Warm, soft strings beside a harp give way to a dark ambient "
                   "synth pad and distorted bass, slow and lush with reverb around the long warm notes.")
    assert "invented_noun:synth pad" in reasons and "invented_noun:bass" in reasons


def test_the_pool_lends_instruments_when_the_request_names_none():
    """"Something tense" names nothing: the artist's own instruments are the translation."""
    text = ("A tense, uneasy stealth level cue of filtered synth pads and metallic percussion, sparse and dark, "
            "with lush reverb and a dreamy texture around every hit.")
    assert lint("something tense for a stealth level", text) == []


def test_naming_a_family_names_its_members_and_a_specialisation_is_no_invention():
    text = ("Funky bass locked to tight drums, a crisp snare and a kick drum, an electric bass line and "
            "funk swagger with lush reverb around every hit of the groove.")
    assert lint("funky bass and tight drums", text) == []


def test_lint_rejects_a_claim_noun_from_nowhere():
    assert "invented_noun:banjo" in lint(REQ, GOOD.replace("warm tape hiss", "a banjo"))


def test_negating_what_was_asked_is_rejected():
    """A request noun inside the body's own denial is the request turned down."""
    reasons = lint("piano and cello", "A piano and cello duo, slow and lush, with no cello at all and "
                   "warm tape hiss and lush reverb around every soft note of the night.")
    assert "negated_request:cello" in reasons


def test_what_the_request_rules_out_stays_out_however_it_is_said():
    """'no X', 'without X', 'X-free' and 'X are not wanted' deny the whole family, to the end of the clause."""
    body = (", then a driving kick and metallic percussion arrive with hats ticking over warm strings,"
            " lush reverb and a dreamy texture.")
    for request in ("warm strings, no drums", "warm strings without any percussion at all",
                    "warm strings, but drums are not wanted", "warm strings, drum-free"):
        reasons = lint(request, "Warm strings swell" + body)
        assert any(r.startswith("denied:") for r in reasons), request
    assert "denied:cello" in lint("piano, no strings", "A piano, slow and bare, then a lone cello enters with warm tape "
                                  "hiss and lush reverb around every slow note of the long night.")
    assert lint("ambient pads, drum-free", "Soft ambient synth pads with a dreamy texture and lush reverb, devoid of "
                "any drum or percussive elements, warm and slow across the long night.") == []
    assert "invented_noun:hardstyle" in lint("solo cello", "The cello plays solo over a hardstyle pulse, warm and "
                                              "slow, with lush reverb around every note of the night.")
    asserted, denied = T.split_denials("no drums but a big kick, and strings")
    assert "kick" in asserted and "strings" in asserted and "drums" in denied


def test_the_request_s_moods_stay_and_never_flip():
    """A mood asked for is kept (its own word or a kindred one); its listed opposite is a changed request."""
    assert "mood_dropped:sad" in lint(REQ, "A solo piano for a rainy night, intimate and bare, with warm tape "
                                      "hiss and lush reverb around every slow note.")
    assert lint(REQ, GOOD.replace("sad and intimate", "mournful and intimate")) == []
    assert "mood_opposite:sad->joyful" in lint(REQ, GOOD.replace("intimate", "joyful"))


def test_lint_rejects_names_numbers_theory_and_comparisons():
    for reason, text in {"theory:In A minor": GOOD + " In A minor.",
                         "number:120": GOOD.replace("sad and", "120 sad and"),
                         "theory:one hundred and twenty beats": GOOD + " At one hundred and twenty beats a minute.",
                         "theory:three-four time": GOOD + " In three-four time.",
                         "theory:key of": GOOD + " In the key of d.",
                         "sound_alike:reminiscent of": GOOD + " Reminiscent of rain.",
                         "sound_alike:called": GOOD + " The track is called Midnight.",
                         "name:burial": GOOD.replace("intimate", "intimate like burial"),
                         "name:Satie": GOOD.replace("solo piano", "solo piano Satie")}.items():
        assert reason in lint(REQ, text), reason


def test_capitals_are_names_only_in_english():
    """A capitalised word mid-sentence is a name in English text; German capitalises every noun."""
    assert T._names("Ein trauriges Klavier für eine Regennacht mit Hall", set()) == []
    assert T._names("A sad piano for Burial fans", set()) == ["Burial"]


def test_length_is_words_for_spaced_scripts_and_characters_for_others():
    assert any(r.startswith("length") for r in lint("sad piano", "A sad piano, slow and soft."))
    assert not any(r.startswith("length") for r in lint("静かなピアノ", "静かなピアノの曲、雨の夜に柔らかく響く温かい残響。"))


# ── the request and the fallback ──

def test_no_vocals_leaves_an_instrumental_request():
    """The flag carries 'instrumental'; the engine reads 'no vocals' as a word about vocals."""
    assert T.clean_request("solo cello, no vocals", True) == "solo cello"
    assert T.clean_request("ambient pads, vocal-free", True) == "ambient pads"
    assert T.clean_request("solo cello, no vocals", False) == "solo cello, no vocals"
    out = T.expand_checked("solo cello, no vocals", instrumental=True, attempt=0, pool=POOL,
                           shots=lambda a: POOL, translator=fake("A dull drone."))
    assert out["caption"] == "solo cello" and out["fallback"] == "request"


# ── the prompt and the answer ──

def test_prompt_is_chatml_with_thinking_off_and_the_rule():
    p = T.build_prompt("sad piano", POOL, instrumental=True)
    assert p.startswith("<|im_start|>system\n") and "/no_think" in p and p.endswith("<think>\n\n</think>\n\n")
    assert "You have NOT heard any recording" in p and "never add an instrument" in p
    assert "Name no instrument, genre or voice the request does not name" in p and "Write in English" in p
    assert "Instrumental: do not mention vocals" in p and POOL[0] in p
    assert "when the request names no genre you may name one or two of the descriptions' own genres" in p
    assert "when it names a genre name no other" in p
    assert "Sung" in T.build_prompt("sad piano", POOL, instrumental=False)


def test_answer_extraction_reads_the_three_lines_or_a_bare_caption():
    raw = f"<think>hmm</think>\nLanguage: English\nEnglish request: {REQ}\nCaption: \"{GOOD}\"<|im_end|>junk"
    assert T.parse_answer(raw) == {"language": "English", "english_request": REQ, "caption": tidy_caption(GOOD)}
    assert T.extract_answer("Here is the caption:\n" + GOOD) == tidy_caption(GOOD)


def test_a_foreign_request_is_checked_in_its_english_rendering_and_said_so():
    """The checks read the model's English rendering; the answer names the language it came from."""
    raw = ("Language: Spanish\nEnglish request: happy music with guitar\nCaption: A happy, bright guitar melody "
           "over a lively groove, warm and joyful, with lush reverb and a dreamy texture around every note.")
    out = T.expand_checked("música alegre con guitarra", instrumental=True, attempt=0, pool=POOL,
                           shots=lambda a: POOL, translator=fake(raw))
    assert out["fallback"] is None and out["translated_from"] == "Spanish"
    assert out["translated_note"] == "Said in English from your Spanish request."
    claimed = raw.replace("Language: Spanish", "Language: French").replace("happy music with guitar", REQ)
    assert T._rendered(REQ, T.parse_answer(claimed)) == (REQ, None)


# ── attempts, the deadline and the fallback chain ──

def test_translate_retries_warmer_with_a_seed_on_the_next_window_then_passes():
    llm = fake("ambient techno with a kick drum and a robotic voice", GOOD)
    windows = []
    out = T.translate(REQ, lambda n: windows.append(n) or POOL[:1], instrumental=True, pool=POOL, llm=llm)
    assert out["caption"] == GOOD and out["attempts"] == 2 and len(out["rejects"]) == 1 and windows == [0, 1]
    assert out["rejects"][0]["text"].startswith("ambient techno")
    assert llm.calls[0]["temperature"] == 0.0 and llm.calls[0]["seed"] is None
    assert llm.calls[1]["temperature"] > 0 and llm.calls[1]["seed"] is not None


def test_three_failed_translations_return_the_request_never_an_invention():
    lm_calls = []
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL,
                           translator=fake("ambient techno with a kick"),
                           lm=lambda a: lm_calls.append(a) or {"caption": GOOD})
    assert out["caption"] == REQ and out["fallback"] == "request" and out["translator"] == "request"
    assert out["attempts"] == 3 and len(out["rejects"]) == 3 and out["fallback_note"] == T.FALLBACK_NOTE
    assert lm_calls == []


def test_one_deadline_covers_every_call():
    """Each call gets what is left of one budget; nothing starts after it."""
    clock = {"t": 100.0}
    llm = fake("ambient techno with a kick")

    def slow(prompt, **kw):
        clock["t"] += 8.0
        return llm(prompt, **kw)
    real = time.monotonic
    T.time.monotonic = lambda: clock["t"]
    try:
        out = T.translate(REQ, POOL, instrumental=True, pool=POOL, llm=slow, deadline=120.0)
    finally:
        T.time.monotonic = real
    assert [round(c["timeout"]) for c in llm.calls] == [20, 12]
    assert out["attempts"] == 2
    T.time.monotonic = lambda: clock["t"]
    try:
        out = T.translate(REQ, POOL, instrumental=True, pool=POOL, llm=slow, deadline=clock["t"] + 8.4)
    finally:
        T.time.monotonic = real
    assert len(out["rejects"]) == 1


def test_an_unreachable_translator_falls_back_to_the_checked_lm():
    def down(prompt, **kw):
        raise OSError("connection refused")
    seen = []

    def lm(a):
        seen.append(a)
        return {"caption": "a voice sings over ambient techno" if a == 0 else GOOD, "bpm": 80}
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL, translator=down, lm=lm)
    assert out["translator"] == "lm" and out["caption"] == GOOD and out["bpm"] == 80
    assert seen == [0, 1] and out["served_attempt"] == 1 and out["attempts"] == 2
    assert out["rejects"][0]["reasons"][0].startswith("unavailable") and out["rejects"][1]["by"] == "lm"


def test_an_lm_that_raises_is_a_refusal_never_an_error():
    """A busy or failing LM attempt is recorded and the chain goes on to the request."""
    class Busy(RuntimeError):
        pass

    def lm(a):
        raise Busy("an expansion is already running")
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL, lm=lm)
    assert out["fallback"] == "request" and [r["by"] for r in out["rejects"]] == ["lm"] * 3
    assert out["rejects"][0]["reasons"][0].startswith("Busy")


def test_the_lm_failing_three_times_returns_the_request():
    out = T.expand_checked("no drums, just warm strings", instrumental=True, attempt=2, pool=POOL,
                           shots=lambda a: POOL, lm=lambda a: {"caption": "a spoken intro over warm strings"})
    assert out["fallback"] == "request" and out["attempts"] == 3 and out["caption"] == "no drums, just warm strings"


def test_the_label_is_the_one_the_server_reports_on_passes_and_rejects():
    def llm(prompt, **kw):
        llm.label = "qwen3-4b"
        return "ambient techno with a kick" if len(llm.seen) < 1 else GOOD
    llm.seen = []
    llm.label = "qwen3-8b"
    real = llm

    def counting(prompt, **kw):
        out = real(prompt, **kw)
        real.seen.append(1)
        counting.label = real.label
        return out
    counting.label = "qwen3-8b"
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL, translator=counting)
    assert out["translator"] == "qwen3-4b" and out["rejects"][0]["by"] == "qwen3-4b"


def test_model_label_names_the_model_not_the_quantisation():
    assert T.model_label("/models/Qwen3-8B-Q4_K_M.gguf") == "qwen3-8b"
    assert T.model_label("Qwen3-4B-Q4_K_M.gguf") == "qwen3-4b"
    assert T.model_label(None) == T.DEFAULT_LABEL


# ── the server ──

_CUT = {"limit": {"stop_type": "limit"}, "stopped": {"stopped_limit": True}, "truncated": {"truncated": True},
        "length": {"finish_reason": "length"}}


class _Server(BaseHTTPRequestHandler):
    bodies = []
    mode = "ok"
    loading_until = 0.0

    def log_message(self, *a):
        pass

    def do_GET(self):
        loading = time.monotonic() < _Server.loading_until
        self.send_response((503 if loading else 200) if self.path == "/health" else 404)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Server.bodies.append(body)
        if _Server.mode == "trickle":
            self.send_response(200)
            self.send_header("Content-Length", "100000")
            self.end_headers()
            for _ in range(20):
                self.wfile.write(b" ")
                self.wfile.flush()
                time.sleep(0.3)
            return
        if _Server.mode == "huge":
            payload = json.dumps({"content": "x " * (T.MAX_RESPONSE_BYTES // 2 + 10)}).encode()
        elif _Server.mode == "slow":
            time.sleep(0.6)
            payload = json.dumps({"content": GOOD, "model": "/m/Qwen3-8B-Q4_K_M.gguf"}).encode()
        elif _Server.mode in _CUT:
            payload = json.dumps({"content": GOOD[:40], **_CUT[_Server.mode]}).encode()
        else:
            payload = json.dumps({"content": GOOD, "model": "/m/Qwen3-8B-Q4_K_M.gguf", "stop_type": "eos",
                                  "stopped_limit": False, "truncated": False}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Server.mode, _Server.loading_until = "ok", 0.0
    T._HEALTH.clear()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_http_llm_speaks_llama_servers_completion(server):
    llm = T.translator_from_env({T.TRANSLATOR_URL_ENV: server})
    assert llm("p", temperature=0.4, seed=7) == GOOD and llm.label == "qwen3-8b"
    assert _Server.bodies[-1] == {"prompt": "p", "n_predict": T.MAX_TOKENS, "temperature": 0.4, "seed": 7,
                                  "cache_prompt": False, "stop": ["<|im_end|>"]}


def test_the_translator_is_never_asked_to_reuse_an_earlier_prompt(server):
    """Guards the same words for the same request: the server's prompt cache makes them depend on the call before."""
    llm = T.http_llm(server)
    for temperature, seed in ((0.0, None), (T.RETRY_TEMPERATURE, T.RETRY_SEED + 1)):
        llm("p", temperature=temperature, seed=seed)
        assert _Server.bodies[-1]["cache_prompt"] is False


def test_a_trickling_or_oversized_answer_is_cut_off(server):
    """The body is read against the time left and a size cap, however slowly it arrives."""
    llm = T.http_llm(server)
    _Server.mode = "trickle"
    started = time.monotonic()
    with pytest.raises(T.TranslatorUnavailable):
        llm("p", timeout=1.0)
    assert time.monotonic() - started < 2.5
    T._HEALTH.clear()
    _Server.mode = "huge"
    with pytest.raises(T.TranslatorUnavailable):
        llm("p", timeout=5.0)


def test_an_answer_cut_off_at_the_token_limit_is_unavailable(server):
    """A caption the server stopped at its token budget is no caption: the call is unavailable."""
    llm = T.http_llm(server)
    for mode in _CUT:
        _Server.mode = mode
        with pytest.raises(T.UnusableAnswer, match="token limit"):
            llm("p", timeout=5.0)


def test_at_most_the_servers_slots_are_used_at_once(server):
    """Calls beyond the server's slots wait for one in the client, inside their own budget."""
    _Server.mode = "slow"
    llm = T.http_llm(server)
    results = []
    threads = [threading.Thread(target=lambda: results.append(_try(llm))) for _ in range(3)]
    started = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count("ok") == 3 and time.monotonic() - started >= 1.7
    assert T.SERVER_PARALLEL == 1


def test_a_held_slot_is_waited_for_once_and_kept_for_every_call(server):
    """A holder's own calls are whole, whoever else is asking; the others wait their turn and are served."""
    _Server.mode = "slow"
    llm, results = T.http_llm(server), []

    def rewrite(name):
        with llm.hold(10.0):
            for _ in range(2):
                llm("p", timeout=1.5)
                results.append(name)
    threads = [threading.Thread(target=rewrite, args=(n,)) for n in "abc"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 6 and all(results[i] == results[i + 1] for i in (0, 2, 4)), results
    _Server.mode = "ok"
    assert llm("p", timeout=5.0) == GOOD, "every slot was given back"


def test_a_server_remembered_as_down_is_asked_again_by_a_holder(server):
    T._HEALTH[server] = (time.monotonic(), False)
    llm = T.http_llm(server)
    with pytest.raises(T.TranslatorUnavailable):
        llm("p", timeout=5.0)
    with llm.hold(1.0):
        assert llm("p", timeout=5.0) == GOOD


def test_a_server_loading_its_model_is_waited_for_only_by_a_holder(server):
    """Guards a piece asked just after a restart: the server says it is loading, so it is not a dead one."""
    _Server.loading_until = time.monotonic() + 1.2
    llm = T.http_llm(server)
    with pytest.raises(T.TranslatorUnavailable):
        llm("p", timeout=5.0)
    with llm.hold(10.0):
        assert llm("p", timeout=5.0) == GOOD
    _Server.loading_until = time.monotonic() + 60
    T._HEALTH.clear()
    with pytest.raises(T.TranslatorUnavailable), llm.hold(1.0):
        pass


def _try(llm):
    try:
        llm("p", timeout=5.0)
        return "ok"
    except T.TranslatorUnavailable:
        return "busy"


def test_http_llm_unreachable_is_translator_unavailable():
    T._HEALTH.clear()
    llm = T.http_llm("http://127.0.0.1:9", timeout=0.5)
    with pytest.raises(T.TranslatorUnavailable):
        llm("p")


def test_no_url_means_no_translator_and_the_budget_reads_from_env():
    assert T.translator_from_env({}) is None
    assert T.deadline_seconds({}) == 30.0 and T.deadline_seconds({T.TRANSLATOR_TIMEOUT_ENV: "45"}) == 45.0


def test_a_sung_request_served_by_the_translator_says_no_lyrics_were_drafted():
    sung = GOOD
    out = T.expand_checked(REQ, instrumental=False, attempt=0, pool=POOL, shots=lambda a: POOL, translator=fake(sung))
    assert out["lyrics"] is None and out["lyrics_note"] == T.LYRICS_NOTE
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL, translator=fake(sung))
    assert out["lyrics_note"] is None


# ── the third pass: renderings, voices in lists, sound sources, moods, absences, repeats, names ──

def test_an_english_request_is_never_swapped_for_a_rendering():
    """A model claiming French with an unrelated rendering does not change what an English request is checked against."""
    raw = ("Language: French\nEnglish request: aggressive techno with a pounding kick\nCaption: Aggressive techno with "
           "a pounding kick, distorted bass and metallic percussion under filtered synth pads, driving all night.")
    out = T.translate("warm strings and a soft harp", POOL, instrumental=True, pool=POOL, llm=fake(raw))
    assert out["caption"] is None and out["translated_from"] is None
    assert T._reads_english("sad solo piano") and not T._reads_english("música alegre con guitarra")
    swap = ("Language: French\nEnglish request: happy piano party\nCaption: A happy, joyful piano party, bright and "
            "bouncy, with lush reverb and a dreamy texture around every note.")
    out = T.translate("sad solo piano", POOL, instrumental=True, pool=POOL, llm=fake(swap))
    assert out["caption"] is None and "mood_dropped:sad" in out["rejects"][0]["reasons"]


def test_a_foreign_rendering_keeps_cognates_and_adds_no_claim():
    """'guitarra' must come back as a guitar, and the rendering may not bring drums the original never named."""
    assert T._rendering_reasons("música alegre con guitarra", "happy music with guitar") == []
    assert T._rendering_reasons("música alegre con guitarra", "happy music with drums and guitar") == ["rendering_adds:drum"]
    assert T._rendering_reasons("música alegre con guitarra", "happy music") == ["rendering_drops:guitarra"]
    raw = ("Language: Spanish\nEnglish request: happy music with drums and guitar\nCaption: A happy, bright guitar "
           "melody over lively drums, warm and joyful, with lush reverb and a dreamy texture around every note.")
    out = T.translate("música alegre con guitarra", POOL, instrumental=True, pool=POOL, llm=fake(raw))
    assert out["caption"] is None and "rendering_adds:drum" in out["rejects"][0]["reasons"]


def test_a_voice_leaves_a_denial_list_and_the_rest_stays():
    assert T.clean_request("ambient pads without singing or drums", True) == "ambient pads without drums"
    assert T.clean_request("strings, vocals and drums are not wanted", True) == "strings, drums are not wanted"
    assert T.clean_request("piano with no voice, choir or percussion", True) == "piano with no percussion"
    assert T.clean_request("no vocals, no drums, just pads", True) == "no drums, just pads"


def test_sound_sources_outside_the_vocabulary_are_claims():
    """Beats, keys, a low end, leads, a reese, a wobble, electronics and saws name instruments too."""
    body = ("Warm strings beside a soft harp drift through a gentle, intimate space, lush reverb and tape hiss around "
            "them, tender and unhurried, {}.")
    for extra, noun in (("with glitchy beats", "beat"), ("over bright plinking keys", "keys"),
                        ("over a thumping low end", "low end"), ("with buzzy electronics", "electronics"),
                        ("soon replaced by sawtooth leads", "lead"), ("and a wobbling reese", "reese")):
        assert f"invented_noun:{noun}" in lint("warm strings and a soft harp", body.format(extra)), extra
    assert lint("warm strings and a soft harp", body.format("the harp's glassy plucks ringing")) == []


def test_wider_mood_opposites_and_kindred_words():
    """'ecstatic', 'blissful', 'breakneck', 'luminous' flip their opposites; 'triumphant' answers 'victory'."""
    assert "mood_opposite:sad->ecstatic" in lint(REQ, GOOD.replace("intimate", "ecstatic"))
    for mood, body in (("calm", "violent"), ("slow", "breakneck"), ("dark", "luminous")):
        reasons = lint(f"{mood} solo piano", f"A {mood} solo piano piece, soft and intimate, {body} at heart, with warm "
                       "tape hiss and lush reverb around every note of the night.")
        assert f"mood_opposite:{mood}->{body}" in reasons, mood
    fanfare = ("A triumphant brass fanfare, bold and celebratory, rich resonant brass and lush reverb around a grand, "
               "uplifting swell.")
    assert lint("a big brass fanfare for a victory screen", fanfare) == []
    assert "mood_opposite:triumphant->aggressive" in lint(
        "a big brass fanfare for a victory screen", "A big brass fanfare for the victory screen, aggressive and "
        "mechanical, with lush reverb and relentless drive across every bar.")


def test_a_requested_noun_that_fades_out_or_is_absent_is_turned_down():
    body = ("Warm strings beside a soft harp drift through a gentle, intimate space with lush reverb and tape hiss, "
            "{}.")
    for tail in ("until the strings fade out and vanish entirely", "although the strings are absent here"):
        assert "negated_request:strings" in lint("warm strings and a soft harp", body.format(tail)), tail


def test_a_body_that_only_repeats_the_request_is_not_a_translation():
    assert T.MIN_NEW_WORDS == 6
    reasons = lint("warm strings and a soft harp", "Warm strings and soft harp, warm strings and a soft harp, warm "
                   "strings and soft harps, warm strings and the soft harp, gentle.")
    assert any(r.startswith("repeats_request") for r in reasons)


def test_similes_reach_for_images_not_names():
    """'recede like tides' is an image; 'like Burial' or 'like burial' is a name; a sentence opened by one too."""
    assert T._names("Pads swell and recede like tides over the night", set()) == []
    assert T._names("Pads swell like burial over the night", set()) == ["burial"]
    assert T._names("Drums echoing in a hall, echoing through the mix", set()) == []
    assert T._names("Drums evoking burial", set()) == ["burial"]
    assert T._names("A slow kick with the low end echoing in Burial and a pad", set()) == ["Burial"]
    assert T._names("Pads swell for the night. Burial would make this.", set()) == ["Burial"]


def test_a_busy_model_is_said_to_be_busy():
    """When nothing was written at all the note says the models were busy, not that the request was changed."""
    def lm(a):
        raise RuntimeError("An expansion is already running")
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL, lm=lm)
    assert out["fallback_note"] == T.BUSY_NOTE
    out = T.expand_checked(REQ, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL,
                           lm=lambda a: {"caption": "ambient techno"})
    assert out["fallback_note"] == T.FALLBACK_NOTE


# ── bounded work, ruled-out moods, hedges, renderings, dropped instruments, the LM held alike ──

_WORST = ("calm piano, no " + ", a" * 700)[:2000]
# A linear walk takes milliseconds here; backtracking doubles with each list item and never ends at 700.
_LINEAR_SECONDS = 2.0
_HANG_SECONDS = 10.0


@contextmanager
def _deadline(seconds):
    """Fail instead of hanging when a call runs past `seconds`; the regex engine answers the timer's signal."""
    if not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def expire(signum, frame):
        pytest.fail(f"still running after {seconds} s: backtracking")
    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _fastest(run, repeats=3):
    """The fastest of a few runs: a loaded runner's pause lands on one, backtracking on every one."""
    best = float("inf")
    for _ in range(repeats):
        with _deadline(_HANG_SECONDS):
            start = time.perf_counter()
            run()
            best = min(best, time.perf_counter() - start)
    return best


def test_every_entry_point_is_linear_on_a_hostile_denial_list():
    """A comma list after "no" that never closes with "or" is walked, not backtracked, at 2,000 characters."""
    for text in (_WORST, "no " + ", a" * 700, "without " + ", word" * 300):
        for run in (lambda: T.clean_request(text, True), lambda: T.split_denials(text),
                    lambda: T.lint_translation(REQ, text, instrumental=True, pool=POOL),
                    lambda: T.lint_translation(text, GOOD, instrumental=True, pool=POOL),
                    lambda: T.check_caption(text, text, instrumental=True),
                    lambda: T.expand_checked(text, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL,
                                             translator=fake("Caption: " + text), lm=lambda a: {"caption": text})):
            assert _fastest(run) < _LINEAR_SECONDS, text[:30]


def test_a_denial_list_still_runs_to_its_or():
    """'no X, Y or Z' denies all three; a list that never closes denies only its first item."""
    asserted, denied = T.split_denials("piano, no drums, bass or strings")
    assert "drums" in denied and "strings" in denied and "bass" in denied
    asserted, denied = T.split_denials("no drums, bass, strings")
    assert "drums" in denied and "bass" in asserted and "strings" in asserted


def test_a_mood_the_request_rules_out_stays_out():
    """'not sad' rules out sadness and its kin; a kept or opposite mood passes."""
    tail = ", its warm tape hiss and lush reverb drifting through a dim, intimate room with a dreamy texture"
    assert any(r.startswith("denied_mood:") for r in lint("solo piano, not sad", "A melancholic solo piano, mournful" + tail))
    assert lint("solo piano, not sad", "A tender solo piano, unhurried" + tail) == []
    assert lint("solo piano, not sad", "A hopeful solo piano, warm and gentle" + tail) == []


def test_a_rendering_keeps_moods_and_denials_and_plain_ascii_foreign_is_foreign():
    """A foreign request's moods and 'sin' survive into its rendering; 'sin', 'sans', 'ohne' mark a request foreign."""
    assert any(r.startswith("rendering_") for r in T._rendering_reasons("piano alegre y luminoso, sin tristeza",
                                                                         "sad piano"))
    assert T._rendering_reasons("piano alegre y luminoso, sin tristeza", "happy bright piano, without sadness") == []
    assert any(r.startswith("rendering_") for r in T._rendering_reasons("piano alegre sin bateria", "happy piano with drums"))
    assert T._rendering_reasons("piano alegre sin bateria", "happy piano without drums") == []
    for request in ("piano alegre sin bateria", "piano calme sans batterie", "Klavier ruhig ohne Schlagzeug"):
        assert not T._reads_english(request), request
    assert T._reads_english("sad solo piano") and T._reads_english("piano, no drums")
    raw = ("Language: Spanish\nEnglish request: sad piano\nCaption: A sad melancholic piano, its warm tape hiss and "
           "soft reverb drifting through a dim intimate room with close-miked production and gentle swells")
    assert T.translate("piano alegre y luminoso, sin tristeza", POOL, instrumental=True, pool=POOL,
                       llm=fake(raw))["caption"] is None


def test_hedges_drop_a_mood_and_a_negated_absence_is_a_presence():
    """'far from happy', 'hardly calm' drop the mood; 'never far from drums', 'strings not missing' bring them."""
    tail = ", its warm tape hiss and lush reverb drifting through a dim, intimate room with a dreamy texture"
    assert "mood_dropped:happy" in lint("happy piano melody", "A piano melody far from happy, joyless and hollow" + tail)
    assert "mood_dropped:calm" in lint("calm piano", "A piano that is hardly calm, anything but serene" + tail)
    assert "mood_dropped:calm" in lint("calm piano", "A piano barely calm, scarcely at rest" + tail)
    assert any(r.startswith("denied:") for r in lint("piano, no drums", "A piano never far from a drum kit's pulse" + tail))
    for said in ("A dark piano, strings not missing", "A dark piano, with strings nowhere absent",
                 "A dark piano, never without strings"):
        assert any(r.startswith("denied:") for r in lint("dark piano, no strings", said + tail)), said
    assert "mood_hedged:calm" in lint("calm piano", "A piano hardly calm, anything but serene, soft and gentle" + tail)
    assert lint("happy piano", "A happy piano, far from sad, bright and playful" + tail) == []
    assert lint("piano, no drums", "A piano never far from a hush, with no drums at all, bare" + tail) == []


def test_a_named_instrument_cannot_be_dropped():
    """Every instrument the request names is said (its own word, a specialisation, or a family member)."""
    tail = ", its warm tape hiss and lush reverb drifting through a dim, intimate room with a dreamy texture"
    assert "dropped_noun:drum" in lint("piano, cello and drums", "A piano and cello duo" + tail)
    assert lint("piano, cello and drums", "A piano and cello over soft brushed snare" + tail) == []
    assert lint("piano, cello and drums", "A grand piano, a cello and drums" + tail) == []
    assert lint("piano, no drums", "A bare piano, slow and patient" + tail) == []


def test_the_lm_is_held_to_what_the_request_rules_out_and_asks():
    """The 5Hz LM's caption meets the same meaning checks: no denied noun, no flipped or ruled-out mood."""
    out = T.expand_checked("sad piano, no drums", instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL,
                           lm=lambda a: {"caption": "sad piano with pounding drums"})
    assert out["fallback"] == "request" and any(r.startswith("denied:") for r in out["rejects"][0]["reasons"])
    out = T.expand_checked("happy piano", instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL,
                           lm=lambda a: {"caption": "a happy piano, warm and bright"})
    assert out["translator"] == "lm"


def test_an_empty_request_is_refused_never_an_empty_caption():
    """A request with no words raises `EmptyRequest`; it never comes back as an empty caption."""
    for request in ("", "   ", "\n\t"):
        with pytest.raises(T.EmptyRequest):
            T.expand_checked(request, instrumental=True, attempt=0, pool=POOL, shots=lambda a: POOL)


def test_a_retry_that_cannot_finish_is_not_started_and_three_cpu_calls_fit_the_default():
    """A retry starts only with at least the last call's time left; three ~9 s calls fit the default budget."""
    clock = {"t": 0.0}
    llm = fake("ambient techno with a kick")

    def slow(prompt, **kw):
        clock["t"] += 9.5
        return llm(prompt, **kw)
    real = T.time.monotonic
    T.time.monotonic = lambda: clock["t"]
    try:
        out = T.translate(REQ, POOL, instrumental=True, pool=POOL, llm=slow, deadline=T.deadline_seconds({}))
        assert out["attempts"] == 3 and clock["t"] <= T.deadline_seconds({})
        clock["t"], llm.calls[:] = 0.0, []
        out = T.translate(REQ, POOL, instrumental=True, pool=POOL, llm=slow, deadline=25.0)
    finally:
        T.time.monotonic = real
    assert out["attempts"] == 2 and clock["t"] == 19.0 and not any(r.get("error") for r in out["rejects"])


def test_the_server_is_asked_for_one_caption_s_worth_of_tokens():
    """A translator that takes a token budget gets the answer's three lines, never more than the ceiling."""
    seen = []

    def llm(prompt, **kw):
        seen.append(kw.get("max_tokens"))
        return f"Caption: {GOOD}"
    llm.takes_max_tokens = True
    T.translate(REQ, POOL, instrumental=True, pool=POOL, llm=llm)
    assert seen == [T.ANSWER_FRAME_TOKENS + 2 * 7 + T.CAPTION_TOKENS]
    assert T.answer_tokens("piano " * 300) == T.MAX_TOKENS
    long_words = "orchestral cinematic percussion"
    assert T.answer_tokens(long_words) == T.ANSWER_FRAME_TOKENS + -(-len(long_words) // 3) + T.CAPTION_TOKENS
    assert T.CAPTION_TOKENS >= 1.4 * T.LINT_WORDS[1]
    assert getattr(T.http_llm("http://127.0.0.1:9"), "takes_max_tokens", False)


GENRE_POOL = POOL + ["Hardstyle kicks and a screeching lead build to a euphoric drop with electro house stabs."]
COUNTDOWN = "something tense for a countdown"
TENSE_CUE = ("A tense, uneasy countdown cue in {g}, filtered synth pads and metallic percussion ticking, sparse "
             "and dark with lush reverb around every hit.")


def genre_lint(request, text):
    return T.lint_translation(request, text, instrumental=True, pool=GENRE_POOL)[1]


def test_the_pool_lends_a_genre_when_the_request_names_none():
    """"Something tense" names no genre: the artist's own genre may carry it; one they never use may not."""
    assert genre_lint(COUNTDOWN, TENSE_CUE.format(g="hardstyle")) == []
    assert genre_lint(COUNTDOWN, TENSE_CUE.format(g="hardstyle and electro house")) == []
    assert "invented_noun:jazz" in genre_lint(COUNTDOWN, TENSE_CUE.format(g="jazz"))


def test_a_borrowed_genre_the_request_rules_out_is_refused():
    assert "denied:hardstyle" in genre_lint("something tense, not hardstyle", TENSE_CUE.format(g="hardstyle"))


def test_a_named_genre_borrows_no_other():
    """Asked for dark techno, the artist's hardstyle is a second genre, not a translation."""
    text = ("A dark techno track with a driving kick and hardstyle edges, filtered synth pads and metallic "
            "percussion, tense and brooding with lush reverb.")
    assert "invented_noun:hardstyle" in genre_lint("a dark techno track", text)


def test_at_most_two_genres_are_borrowed():
    text = TENSE_CUE.format(g="hardstyle, electro house and techno")
    assert "borrowed_genres:3" in genre_lint(COUNTDOWN, text)


def test_a_request_naming_only_an_instrument_still_borrows_a_genre_but_no_instrument():
    """Genres and instruments are separate rules: a named piano frees the genre, never a second instrument."""
    piano = "a tense piano piece for a countdown"
    text = ("A tense, uneasy countdown piece of hardstyle piano, sparse and dark, each note ticking under lush "
            "reverb and a dreamy texture.")
    assert genre_lint(piano, text) == []
    assert "invented_noun:synth pad" in genre_lint(piano, text.replace("dreamy texture", "filtered synth pad"))


def test_a_named_genre_is_kept():
    text = ("A dark, brooding track with filtered synth pads and metallic percussion, tense and cold with lush "
            "reverb around every hit.")
    assert "dropped_genre:techno" in genre_lint("a dark techno track", text)
    assert "dropped_genre:techno" not in genre_lint("a dark techno track", "A dark techno" + text[len("A dark,"):])


DARK_REQ = "dark melancholic piano"
RETRACTED = [
    (DARK_REQ, "dark melancholic piano? Forget that: a plain neutral piano piece with soft hammers, warm room tone "
               "and an even, steady pulse through every bar."),
    (DARK_REQ, "dark melancholic piano is the wrong idea; this is a plain neutral piano piece with soft hammers, warm "
               "room tone and an even, steady pulse."),
    (DARK_REQ, "dark melancholic piano was asked, but here a light neutral piano plays with soft hammers, warm room "
               "tone and an even, steady pulse."),
    ("dark piano", "dark piano no, a light piano piece with soft hammers, warm room tone and an even, steady pulse "
                   "through every bar."),
]


def test_a_copy_the_body_retracts_says_nothing():
    """A copy of the request followed by its retraction or a contrary mood is read on the body alone."""
    for request, text in RETRACTED:
        assert T.lint_translation(request, text, instrumental=True, pool=POOL)[1], text
    assert T.lint_translation(FUNK_REQ, FUNK, instrumental=True, pool=FUNK_POOL) == (FUNK, [])


def test_a_copy_ends_on_a_word_boundary():
    """"dark" is no copy of itself inside "darkness"."""
    assert T._split_copy("dark", "darkness falls over the piano") == (False, "darkness falls over the piano")
    assert T._split_copy("dark piano", "dark pianos ring")[0] is False
