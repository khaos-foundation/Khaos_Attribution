"""A resident Stable Audio 3 render worker, behind a descriptor switch that ships on: off, every render is a worker
of its own; on, renders share one worker per model, which takes one adapter off before it loads another, a stop ends
it and the next render starts fresh, and yielding the memory ends it."""
import faulthandler
import json
import os
import sys
import time
from pathlib import Path

import pytest

from khaos_attribution.engines import contract_guard
from khaos_attribution.engines import worker_process as W
from khaos_attribution.engines.render import RenderCancelled, RenderRequest
from khaos_attribution.engines.sa3 import DESCRIPTOR
from khaos_attribution.engines.sa3 import render as R

# One JSON request per line; a row, then the audio, then the reply naming the process that rendered it.
SERVING = r'''
import json, os, sys, time, wave
assert "--serve" in sys.argv
for line in sys.stdin:
    req = json.loads(line)
    print("khaos-row " + json.dumps({"step": 1, "of": 2}), flush=True)
    time.sleep(float(os.environ.get("SA3_FAKE_STEP", "0.01")))
    print("khaos-row " + json.dumps({"step": 2, "of": 2}), flush=True)
    with open(req["out"] + ".asked.json", "w") as fh:
        json.dump({"pid": os.getpid(), "adapter": req.get("adapter"), "adapter_key": req.get("adapter_key")}, fh)
    with wave.open(req["out"], "wb") as fh:
        fh.setnchannels(2); fh.setsampwidth(2); fh.setframerate(44100); fh.writeframes(b"\0\0\0\0" * 441)
    print("khaos-reply " + json.dumps({"seed": 3, "sample_rate": 44100, "dropped": [], "pid": os.getpid(),
                                        "adapter": req.get("adapter"), "scale": req.get("adapter_scale")}), flush=True)
'''


@pytest.fixture(autouse=True)
def bounded():
    """No resident test waits on a hung worker for longer than a minute."""
    faulthandler.dump_traceback_later(60, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


@pytest.fixture
def engine(tmp_path, monkeypatch):
    root = tmp_path / "stable-audio-3"
    root.mkdir()
    worker = tmp_path / "serving.py"
    worker.write_text(SERVING)
    monkeypatch.setattr(R, "WORKER", worker)
    monkeypatch.setattr(R, "python_for", lambda root, runtime: Path(sys.executable))
    monkeypatch.setattr(contract_guard, "refusal", lambda *a, **k: None)

    made = []

    def make(on: bool):
        monkeypatch.setitem(DESCRIPTOR.doc, "runtime", {**DESCRIPTOR.runtime, "resident_render": on})
        made.append(R.Renderer(repo_dir=root, device="cpu"))
        return made[-1]
    yield make
    for renderer in made:
        renderer._end_resident()


def _render(renderer, tmp_path, name, **kw):
    return renderer.generate(RenderRequest(prompt="p", duration_seconds=5, seed=3), None, tmp_path / f"{name}.wav", **kw)


def _gone(pid: int) -> bool:
    for _ in range(80):
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.1)
    return False


def _asked(tmp_path, name) -> dict:
    return json.loads((tmp_path / f"{name}.wav.asked.json").read_text())


def test_the_switch_ships_on_with_the_workers_footprint():
    assert DESCRIPTOR.runtime.get("resident_render") is True
    assert DESCRIPTOR.doc["memory"]["resident_gb"] > 0
    assert R.Renderer(device="cuda").resident is True and R.Renderer(device="mps").resident is False


def test_off_every_render_is_its_own_worker(engine, tmp_path, monkeypatch):
    renderer = engine(False)
    assert renderer.resident is False
    asked = []
    monkeypatch.setattr(R, "run_worker", lambda *a, **k: asked.append(a[2]["out"]) or
                        (Path(a[2]["out"]).write_bytes(b"x"), {"seed": 3, "sample_rate": 44100})[1])
    _render(renderer, tmp_path, "a")
    _render(renderer, tmp_path, "b")
    assert len(asked) == 2 and renderer._resident is None


def test_on_renders_share_one_worker_and_an_adapter_change_is_told_to_it(engine, tmp_path):
    renderer = engine(True)
    assert renderer.resident is True
    seen = []
    first = _render(renderer, tmp_path, "a", on_progress=lambda d, t=1.0: seen.append(d / t))
    pid = renderer._resident.proc.pid
    _render(renderer, tmp_path, "b")
    assert renderer._resident.proc.pid == pid and renderer._resident.asked == 2
    assert first.audio_path.is_file() and seen == sorted(seen) and seen[-1] == 1.0
    assert _asked(tmp_path, "b")["adapter_key"] is None
    adapter = tmp_path / "adapter_model.safetensors"
    adapter.write_bytes(b"a")
    renderer.apply_adapter(adapter, 0.5)
    _render(renderer, tmp_path, "c")
    told = _asked(tmp_path, "c")
    assert told["pid"] == pid, "another adapter, the same worker: the base stays loaded"
    assert told["adapter_key"] == [str(adapter.resolve()), 1, adapter.stat().st_mtime_ns, adapter.stat().st_ino]
    renderer.yield_memory()
    assert renderer._resident is None and _gone(pid)


def test_a_rewritten_adapter_file_is_named_anew_so_the_worker_loads_it_again(engine, tmp_path):
    renderer = engine(True)
    adapter = tmp_path / "adapter_model.safetensors"
    adapter.write_bytes(b"a")
    renderer.apply_adapter(adapter, 0.5)
    _render(renderer, tmp_path, "a")
    adapter.write_bytes(b"other")
    _render(renderer, tmp_path, "b")
    swapped = tmp_path / "swapped.safetensors"
    swapped.write_bytes(b"equal")
    os.utime(swapped, ns=(adapter.stat().st_atime_ns, adapter.stat().st_mtime_ns))
    swapped.replace(adapter)
    _render(renderer, tmp_path, "c")
    keys = [tuple(_asked(tmp_path, name)["adapter_key"]) for name in "abc"]
    assert len(set(keys)) == 3, "other bytes, and another file of the same size and time, are each another adapter"
    assert len({_asked(tmp_path, name)["adapter"] for name in "abc"}) == 1


def test_a_worker_is_replaced_after_its_share_of_adapter_changes(engine, tmp_path, monkeypatch):
    """What a change may leave behind never builds up: past the cap the next change starts a fresh worker."""
    monkeypatch.setattr(R, "MAX_ADAPTER_CHANGES", 2)
    renderer = engine(True)
    adapters = [tmp_path / f"{n}.safetensors" for n in "ab"]
    for path in adapters:
        path.write_bytes(b"a")
    pids = []
    for i in range(5):
        renderer.apply_adapter(adapters[i % 2], 0.5)
        _render(renderer, tmp_path, f"r{i}")
        _render(renderer, tmp_path, f"again{i}")
        pids.append(_asked(tmp_path, f"again{i}")["pid"])
    assert pids[0] == pids[1] == pids[2] != pids[3] == pids[4] and _gone(pids[0])


def test_the_contract_check_is_asked_at_every_render(engine, tmp_path, monkeypatch):
    renderer = engine(True)
    asked = []
    monkeypatch.setattr(contract_guard, "refusal", lambda *a, **k: asked.append(1) and None)
    for name in "abc":
        _render(renderer, tmp_path, name)
    assert len(asked) == 3 and renderer._resident.asked == 3


def test_on_a_stop_ends_the_worker_and_the_next_render_starts_fresh(engine, tmp_path, monkeypatch):
    renderer = engine(True)
    _render(renderer, tmp_path, "a")
    pid = renderer._resident.proc.pid
    monkeypatch.setenv("SA3_FAKE_STEP", "5")
    renderer._end_resident()
    assert _gone(pid)
    rows = []
    with pytest.raises(RenderCancelled):
        _render(renderer, tmp_path, "stopped", on_progress=lambda d, t=1.0: rows.append(d),
                should_stop=lambda: bool(rows) and rows[-1] > 0)
    assert renderer._resident is None
    monkeypatch.setenv("SA3_FAKE_STEP", "0.01")
    assert _render(renderer, tmp_path, "after").audio_path.is_file()


def test_a_resident_worker_that_dies_is_said_and_replaced(engine, tmp_path):
    renderer = engine(True)
    _render(renderer, tmp_path, "a")
    W.stop_tree(renderer._resident.proc)
    assert _render(renderer, tmp_path, "b").audio_path.is_file()


@pytest.fixture
def served(monkeypatch):
    """The worker's resident mode over a stand-in model: what it loaded, took off and put on, in order."""
    from khaos_attribution.engines.sa3 import worker as WK
    did, left = [], []
    model = type("Model", (), {"set_lora_strength": lambda self, scale: did.append(("strength", scale))})()
    monkeypatch.setattr(WK, "_loaded_torch", lambda req: did.append(("load", req.get("adapter"))) or model)
    monkeypatch.setattr(WK, "_detach", lambda m: did.append(("off",)))
    monkeypatch.setattr(WK, "_attach", lambda m, req: did.append(("on", req.get("adapter"))))
    monkeypatch.setattr(WK, "_adapted", lambda m: list(left))
    monkeypatch.setattr(WK, "render_torch", lambda req, m=None: {"seed": 1, "model": m})
    return WK, WK._Resident(), did, left


def _req(adapter=None, key=None, **more) -> dict:
    return {"model": "m", "adapter": adapter, "adapter_key": key, "adapter_scale": 0.85, "out": "o", **more}


def test_the_worker_loads_its_model_once_and_takes_an_adapter_off_before_it_loads_another(served):
    WK, serve, did, _ = served
    a = serve(_req("/a", ["/a", 1, 1]))
    b = serve(_req("/a", ["/a", 1, 1], adapter_scale=0.0))
    assert did == [("load", "/a"), ("strength", 0.0)] and a["model"] is b["model"]
    serve(_req("/b", ["/b", 1, 1]))
    assert did[2:] == [("off",), ("on", "/b")]
    serve(_req("/b", ["/b", 2, 9]))
    assert did[4:] == [("off",), ("on", "/b")], "the same path with other bytes is another adapter"
    serve(_req(None))
    assert did[6:] == [("off",), ("on", None)]
    serve(_req("/a", ["/a", 1, 1]))
    assert did[8:] == [("on", "/a")], "nothing to take off a model that holds no adapter"
    with pytest.raises(RuntimeError, match="started with"):
        serve(_req("/a", ["/a", 1, 1], model="other"))
    with pytest.raises(RuntimeError, match="torch only"):
        serve({"model": "m", "runtime": "mlx"})


def test_a_worker_whose_adapter_did_not_come_off_whole_ends(served):
    """Two adapters never share the model: a worker that cannot be sure of it stops serving."""
    WK, serve, did, left = served
    serve(_req("/a", ["/a", 1, 1]))
    left.append("model.transformer.layers.0.to_q")
    with pytest.raises(SystemExit) as ended:
        serve(_req("/b", ["/b", 1, 1]))
    assert ended.value.code == WK.ADAPTER_CHANGE_EXIT and ("on", "/b") not in did


@pytest.mark.parametrize("broken", ["_detach", "_attach"])
def test_a_worker_whose_adapter_change_fails_part_way_ends(served, monkeypatch, broken):
    WK, serve, did, _ = served
    serve(_req("/a", ["/a", 1, 1]))

    def fails(*args):
        raise OSError("unreadable")
    monkeypatch.setattr(WK, broken, fails)
    with pytest.raises(SystemExit) as ended:
        serve(_req("/b", ["/b", 1, 1]))
    assert ended.value.code == WK.ADAPTER_CHANGE_EXIT


def test_what_counts_as_an_adapter_left_is_read_from_the_two_parts_an_adapter_is_loaded_onto():
    from types import SimpleNamespace as NS

    from khaos_attribution.engines.sa3 import worker as WK

    def part(*modules):
        return NS(named_modules=lambda: list(modules))
    clean, held = NS(), NS(parametrizations={})
    model = NS(model=NS(model=part(("a", clean), ("b", held)), conditioner=part(("c", held)),
                        pretransform=part(("d", held))))
    assert WK._adapted(model) == ["model.b", "conditioner.c"]


def test_release_base_keeps_the_worker_and_yielding_or_forgetting_ends_it(engine, tmp_path):
    """The rooms call release_base after every job on a variant named base, which is this engine's only one."""
    renderer = engine(True)
    _render(renderer, tmp_path, "a")
    pid = renderer._resident.proc.pid
    renderer.release_base()
    _render(renderer, tmp_path, "b")
    assert renderer._resident.proc.pid == pid
    renderer.forget_adapter()
    assert renderer._resident is None and _gone(pid)
    _render(renderer, tmp_path, "c")
    renderer.yield_memory()
    assert renderer._resident is None


def test_a_worker_that_ends_itself_fails_that_render_and_the_next_starts_fresh(engine, tmp_path, monkeypatch):
    renderer = engine(True)
    R.WORKER.write_text(SERVING.replace('for line in sys.stdin:', 'for line in sys.stdin:\n    if "quit" in line: sys.exit(4)'))
    _render(renderer, tmp_path, "a")
    with pytest.raises(R.RenderFailed):
        renderer.generate(RenderRequest(prompt="quit", duration_seconds=5, seed=3), None, tmp_path / "b.wav")
    assert renderer._resident is None
    assert _render(renderer, tmp_path, "c").audio_path.is_file()


def test_a_progress_callback_that_raises_ends_the_worker_so_no_later_render_reads_its_reply(engine, tmp_path):
    renderer = engine(True)
    _render(renderer, tmp_path, "a")
    pid = renderer._resident.proc.pid

    def broken(done, total=1.0):
        if done > 0:
            raise RuntimeError("the room's progress handler failed")
    with pytest.raises(RuntimeError, match="progress handler"):
        _render(renderer, tmp_path, "b", on_progress=broken)
    assert renderer._resident is None and _gone(pid)
    after = _render(renderer, tmp_path, "c")
    assert after.audio_path.name == "c.wav" and after.audio_path.is_file()


def test_an_end_asked_mid_render_waits_for_the_render_and_never_breaks_it(engine, tmp_path, monkeypatch):
    """The Space forgets an adapter outside its engine lock: the render finishes whole, then the worker ends."""
    import threading
    renderer = engine(True)
    _render(renderer, tmp_path, "warm")
    monkeypatch.setenv("SA3_FAKE_STEP", "1.5")
    renderer._end_resident()
    started, outcome = threading.Event(), {}

    def render():
        try:
            outcome["result"] = _render(renderer, tmp_path, "long", on_progress=lambda d, t=1.0: d > 0 and started.set())
        except Exception as exc:  # noqa: BLE001
            outcome["error"] = exc
    thread = threading.Thread(target=render)
    thread.start()
    assert started.wait(30)
    renderer.forget_adapter()
    thread.join(30)
    assert "error" not in outcome, outcome.get("error")
    assert outcome["result"].audio_path.is_file() and renderer._resident is None


# ── the driver's compiled kernels ─────────────────────────────────────────────

@pytest.fixture
def linux_box(tmp_path, monkeypatch):
    """A Linux machine whose home folder cannot be written, and a temp folder of its own."""
    import tempfile
    home, temp = tmp_path / "home", tmp_path / "tmp"
    home.mkdir()
    temp.mkdir()
    home.chmod(0o500)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    yield {"HOME": str(home)}, temp / f"khaos-cuda-cache-{os.getuid()}"
    home.chmod(0o700)


@pytest.mark.skipif(os.name != "posix", reason=W.POSIX_ONLY)
def test_engine_children_get_a_kernel_cache_only_where_the_driver_has_none(linux_box, monkeypatch):
    base, folder = linux_box
    got = W.kernel_cache_env(base)
    assert got == {"CUDA_CACHE_PATH": str(folder), "CUDA_CACHE_MAXSIZE": str(W.KERNEL_CACHE_BYTES)}
    assert folder.is_dir() and folder.stat().st_mode & 0o777 == 0o700
    assert W.kernel_cache_env({**base, "CUDA_CACHE_MAXSIZE": "1"})["CUDA_CACHE_MAXSIZE"] == "1"
    assert W.kernel_cache_env({**base, "CUDA_CACHE_PATH": "/elsewhere"}) == {}
    assert W.kernel_cache_env({**base, "CUDA_CACHE_DISABLE": "1"}) == {}
    Path(base["HOME"]).chmod(0o700)
    assert W.kernel_cache_env(base) == {}, "a home the driver can write keeps the driver's own place"
    Path(base["HOME"]).chmod(0o500)
    monkeypatch.setattr(W, "host_env", lambda: dict(base))
    assert W.engine_env("/engine")["CUDA_CACHE_PATH"] == str(folder)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert W.kernel_cache_env(base) == {}


@pytest.mark.skipif(os.name != "posix", reason=W.POSIX_ONLY)
def test_a_cache_folder_that_is_not_this_users_alone_is_not_used(linux_box):
    base, folder = linux_box
    folder.mkdir(mode=0o700)
    folder.chmod(0o770)
    assert W.kernel_cache_env(base) == {}
    folder.rmdir()
    (folder.parent / "elsewhere").mkdir()
    folder.symlink_to(folder.parent / "elsewhere")
    assert W.kernel_cache_env(base) == {}
