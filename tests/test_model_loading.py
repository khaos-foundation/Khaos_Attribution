"""No model is built empty while another thread loads one: every load takes the process's model lock, and an
empty-weights swap left behind is undone. Needs torch; the rooms' venvs have it, the contract's own may not."""
import contextlib
import sys
import threading
import types

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from khaos_attribution import model_loading as ML  # noqa: E402
from khaos_attribution import watermark as W  # noqa: E402

# How long a load is given to finish inside another's window before the test takes it as waiting.
WAITS_S = 0.5


@contextlib.contextmanager
def _replica_window():
    """accelerate's init_on_device as it is written: the method it finds saved, its own put in, the saved one back."""
    old = nn.Module.register_parameter

    def register_empty_parameter(module, name, param):
        old(module, name, param)
        if param is not None:
            module._parameters[name] = type(module._parameters[name])(module._parameters[name].to("meta"),
                                                                     requires_grad=param.requires_grad)

    nn.Module.register_parameter = register_empty_parameter
    try:
        yield
    finally:
        nn.Module.register_parameter = old


def _transformers_window():
    return pytest.importorskip("transformers.integrations.accelerate").init_empty_weights()


def _accelerate_window():
    return pytest.importorskip("accelerate").init_empty_weights()


WINDOWS = {"replica": _replica_window, "transformers": _transformers_window, "accelerate": _accelerate_window}


@pytest.fixture(autouse=True)
def _torch_own_after():
    own = {n: nn.Module.__dict__[n] for n in ML._PATCHED}
    yield
    for name, fn in own.items():
        setattr(nn.Module, name, fn)


@pytest.fixture
def stub_audioseal(monkeypatch):
    """AudioSeal's two loaders as small modules built from a checkpoint, and no pair loaded yet."""
    def load(_name):
        model = nn.Linear(4, 4)
        model.load_state_dict({"weight": torch.ones(4, 4), "bias": torch.ones(4)}, strict=False)
        return model

    fake = types.ModuleType("audioseal")
    fake.AudioSeal = types.SimpleNamespace(load_generator=load, load_detector=load)
    monkeypatch.setitem(sys.modules, "audioseal", fake)
    monkeypatch.setattr(W, "_MODELS", None)


def _beside_a_window(window, victim):
    """`victim` run on a thread while another thread's locked load holds `window` open; what it returned or raised."""
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    out = {}

    def hold():
        with ML.building("window"), window():
            entered.set()
            release.wait(10)

    def run():
        try:
            out["value"] = victim()
        except Exception as exc:  # noqa: BLE001 — the test reads it
            out["error"] = exc
        done.set()

    holder = threading.Thread(target=hold)
    holder.start()
    assert entered.wait(10)
    worker = threading.Thread(target=run)
    worker.start()
    finished_inside = done.wait(WAITS_S)
    release.set()
    holder.join(10)
    worker.join(10)
    out["finished_inside"] = finished_inside
    return out


@pytest.mark.parametrize("window", list(WINDOWS))
def test_audioseal_built_beside_another_load_waits_and_has_its_weights(stub_audioseal, window):
    """AudioSeal's build waits for another thread's empty-weights load to end, and its pair holds data."""
    out = _beside_a_window(WINDOWS[window], W._load_models)
    assert "error" not in out, out.get("error")
    assert not out["finished_inside"]
    assert ML.empty_tensors(*out["value"]) == 0 and W._MODELS is out["value"]


def test_a_loaded_pair_is_returned_without_the_lock(stub_audioseal):
    """A warm process marks and reads without queueing behind another model's load."""
    pair = W._load_models()
    out = _beside_a_window(_replica_window, W._load_models)
    assert out["finished_inside"] and out["value"] is pair


def test_a_swap_left_in_place_is_undone_before_the_next_build(stub_audioseal):
    """Two windows overlapping leave one swap in place; the next locked build puts torch's own back and is whole."""
    first, second = _replica_window(), _replica_window()
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    second.__exit__(None, None, None)
    assert ML.patch_active()
    before = ML.swaps_undone()
    pair = W._load_models()
    assert ML.empty_tensors(*pair) == 0
    assert ML.swaps_undone() == before + 1 and not ML.patch_active()


def _not_found_swap(module, name, param):
    """A swap that keeps torch's own method where the closure walk cannot reach it."""
    _GENUINE["register_parameter"](module, name, param)


_GENUINE = {}


def test_a_swap_whose_own_method_cannot_be_found_is_said_once_and_every_load_goes_on(stub_audioseal, monkeypatch,
                                                                                      caplog):
    """building() never raises: a swap with torch's own out of reach is named once, and the loads behind it still run."""
    _GENUINE["register_parameter"] = nn.Module.register_parameter
    monkeypatch.setattr(ML, "_own", None)
    monkeypatch.setattr(ML, "_unfound_said", False, raising=False)
    nn.Module.register_parameter = _not_found_swap
    with caplog.at_level("ERROR", logger=ML.log.name):
        pair = W._load_models()
        with ML.building("a second load"):
            pass
    assert ML.empty_tensors(*pair) == 0
    said = [r for r in caplog.records if "cannot be found" in r.getMessage()]
    assert len(said) == 1


@pytest.mark.parametrize("window", ["transformers", "accelerate"])
def test_torch_own_is_found_behind_a_real_window_held_open_on_another_thread(stub_audioseal, monkeypatch, window):
    """The closure walk reaches torch's own behind the real libraries' swap, and a locked build beside it is whole."""
    own = {n: nn.Module.__dict__[n] for n in ML._PATCHED}
    monkeypatch.setattr(ML, "_own", None)
    entered, release = threading.Event(), threading.Event()

    def hold():
        with WINDOWS[window]():
            entered.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert entered.wait(10) and ML.patch_active()
        assert ML._torch_own() == own
        before = ML.swaps_undone()
        pair = W._load_models()
        assert ML.empty_tensors(*pair) == 0 and ML.swaps_undone() == before + 1
    finally:
        release.set()
        holder.join(10)
    assert not ML.patch_active()


def test_a_pair_built_empty_is_never_kept(stub_audioseal, monkeypatch):
    """A pair that still comes out empty is refused, never cached, and the error names it."""
    monkeypatch.setattr(W, "LOAD_TRIES", 2)
    monkeypatch.setattr(W, "LOAD_WAIT_S", 0.0)
    monkeypatch.setattr(ML, "empty_tensors", lambda *modules: 3)
    with pytest.raises(W.WatermarkModelsEmpty):
        W._load_models()
    assert W._MODELS is None


def test_load_models_names_its_checkpoints_literally():
    """The Workshop reads the two checkpoint names from `_load_models`'s source."""
    import inspect
    import re
    names = re.findall(r'load_(?:generator|detector)\("([^"]+)"\)', inspect.getsource(W._load_models))
    assert names == ["audioseal_wm_16bits", "audioseal_detector_16bits"]


class _Handler:
    """ACE-Step's add_lora as it fails: the adapter's layers built, moved to the device, errors returned as text."""

    def __init__(self):
        self.model = types.SimpleNamespace(decoder=None)

    def add_lora(self, path, adapter_name=None):
        try:
            self.model.decoder = nn.Linear(4, 4).to("cpu")
        except Exception as exc:  # noqa: BLE001 — ACE-Step answers in words
            return f"❌ Failed to load LoRA: {exc}"
        return "✅ loaded"

    def unload_lora(self):
        return "✅ unloaded"

    def set_use_lora(self, on):
        return "✅"

    def set_lora_scale(self, name, scale):
        return "✅"


@pytest.mark.parametrize("window", list(WINDOWS))
def test_an_adapter_loaded_beside_another_load_waits_and_has_its_weights(tmp_path, window):
    """An adapter attached while another thread's empty-weights load runs waits for it, and its layers hold data."""
    from khaos_attribution.engines.acestep import render as R
    renderer = R.AceStepRenderer(repo_dir=tmp_path, checkpoint_dir=tmp_path, device="cpu")
    handler = _Handler()
    renderer._handlers["turbo"] = handler
    adapter = tmp_path / "artist" / "adapter_model.safetensors"
    out = _beside_a_window(WINDOWS[window], lambda: renderer.apply_adapter(adapter, 0.5, "turbo"))
    assert "error" not in out, out.get("error")
    assert not out["finished_inside"]
    assert ML.empty_tensors(handler.model.decoder) == 0


def test_building_is_reentrant():
    """A load inside a load on the same thread does not wait for itself, nor undo its own window."""
    with ML.building("outer"), _replica_window(), ML.building("inner"):
        assert ML.patch_active()
    assert not ML.patch_active()


class _Service:
    """ACE-Step's handler as far as a load goes: its service builds the model."""

    def initialize_service(self, **kwargs):
        self.model = nn.Linear(4, 4)
        return "ok", True

    def is_turbo_model(self):
        return True

    def _get_vae_dtype(self, device=None):
        return None


@pytest.mark.parametrize("window", list(WINDOWS))
def test_the_engine_loaded_beside_another_load_waits_and_has_its_weights(monkeypatch, tmp_path, window):
    """The engine's service, built while another thread's empty-weights load runs, waits for it and holds data."""
    from khaos_attribution.engines.acestep import render as R
    monkeypatch.setitem(sys.modules, "acestep", types.ModuleType("acestep"))
    monkeypatch.setitem(sys.modules, "acestep.handler",
                        types.SimpleNamespace(AceStepHandler=type("AceStepHandler", (_Service,), {})))
    renderer = R.AceStepRenderer(repo_dir=tmp_path, checkpoint_dir=tmp_path, device="cpu")
    out = _beside_a_window(WINDOWS[window], renderer.load)
    assert "error" not in out, out.get("error")
    assert not out["finished_inside"]
    assert ML.empty_tensors(renderer.handler.model) == 0
