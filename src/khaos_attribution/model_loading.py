"""One lock for every model a process builds. transformers' from_pretrained and accelerate's init_empty_weights swap
`nn.Module.register_parameter` on the class, for the whole process, while they build: a module built on another thread
in that window gets weights on the meta device, and a checkpoint loaded into it changes nothing. Two such windows
overlapping on two threads can leave the swap in place for good. Every load here and in the rooms is built inside
`building()`, so no two overlap, and a swap found left behind is undone."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
import time

log = logging.getLogger("khaos_attribution.model_loading")

# Re-entrant: a load inside a load (the engine's text encoder inside its service) is the same thread's.
_LOCK = threading.RLock()
_depth = 0
_leaks = 0
_own: dict | None = None
# A wait longer than this for another model's load is said in the log.
WAIT_SAID_S = 5.0
_PATCHED = ("register_parameter", "register_buffer")


def _torch_own() -> dict:
    """torch's own `nn.Module` methods that an empty-weights window swaps, found behind any swap left in place."""
    global _own
    if _own is None:
        import torch.nn as nn  # noqa: PLC0415
        own = {}
        for name in _PATCHED:
            fn = getattr(nn.Module, name)
            # A window's replacement keeps the method it replaced in its closure.
            while fn is not None and getattr(fn, "__qualname__", "") != f"Module.{name}":
                fn = next((c.cell_contents for c in (getattr(fn, "__closure__", None) or ())
                           if callable(getattr(c, "cell_contents", None)) and hasattr(c.cell_contents, "__qualname__")),
                          None)
            if fn is None:
                raise RuntimeError(f"torch's own nn.Module.{name} cannot be found behind what replaced it")
            own[name] = fn
        _own = own
    return _own


def patch_active() -> bool:
    """Whether an empty-weights window has `nn.Module` swapped now, in any thread; False while torch.nn is not loaded."""
    module = getattr(sys.modules.get("torch.nn"), "Module", None)
    if module is None:
        return False  # never imports torch: a process that has not loaded it has no window to find
    found = {name: getattr(module, name, None) for name in _PATCHED}
    return any(fn is not None and getattr(fn, "__qualname__", "") != f"Module.{name}" for name, fn in found.items())


def leaks_undone() -> int:
    """How many times this process found an empty-weights swap left in place and undid it."""
    return _leaks


def _undo_leak(what: str) -> None:
    global _leaks
    import torch.nn as nn  # noqa: PLC0415
    own = _torch_own()
    undone = [name for name in _PATCHED if getattr(nn.Module, name) is not own[name]]
    for name in undone:
        setattr(nn.Module, name, own[name])
    _leaks += 1
    log.error("An empty-weights load left nn.Module.%s replaced; torch's own was put back before %s loaded",
              " and ".join(undone), what)


@contextlib.contextmanager
def building(what: str):
    """Hold the process's model lock while `what` is built; never wait on anything else inside it. Outermost, it first
    undoes a swap no load holds any more, since no other locked load can be inside a window then."""
    global _depth
    started = time.monotonic()
    with _LOCK:
        waited = time.monotonic() - started
        if waited > WAIT_SAID_S:
            log.info("%s waited %.1f s for another model's load", what, waited)
        if _depth == 0 and patch_active():
            _undo_leak(what)
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1


def empty_tensors(*modules) -> int:
    """How many weights and buffers of the modules hold no data (the meta device)."""
    return sum(1 for m in modules if hasattr(m, "parameters")
               for t in [*m.parameters(), *m.buffers()] if t.is_meta)
