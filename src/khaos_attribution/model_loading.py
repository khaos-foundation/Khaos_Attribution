"""One lock for every model a process builds. transformers' from_pretrained and accelerate's init_empty_weights swap
`nn.Module.register_parameter` on the class, for the whole process, while they build: a module built on another thread
in that window gets weights on the meta device, and a checkpoint loaded into it changes nothing. Two such windows
overlapping on two threads can leave the swap in place for good. Every load here and in the rooms is built inside
`building()`, so no two overlap, and a swap found outside the lock is undone."""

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
_undone = 0
_own: dict | None = None
_unfound_said = False
# A wait longer than this for another model's load is said in the log.
WAIT_SAID_S = 5.0
_PATCHED = ("register_parameter", "register_buffer")


def _torch_own() -> dict:
    """torch's own `nn.Module` methods that an empty-weights window swaps, found behind any swap; a method that cannot
    be found is left out, and the whole is kept only once both are found."""
    global _own
    if _own is not None:
        return _own
    import torch.nn as nn  # noqa: PLC0415
    own = {}
    for name in _PATCHED:
        fn, steps = getattr(nn.Module, name), 0
        # A window's replacement keeps the method it replaced in its closure; a closure that loops is given up on.
        while fn is not None and getattr(fn, "__qualname__", "") != f"Module.{name}":
            steps += 1
            fn = None if steps > 32 else next(
                (c.cell_contents for c in (getattr(fn, "__closure__", None) or ())
                 if callable(getattr(c, "cell_contents", None)) and hasattr(c.cell_contents, "__qualname__")), None)
        if fn is not None:
            own[name] = fn
    if len(own) == len(_PATCHED):
        _own = own
    return own


def patch_active() -> bool:
    """Whether an empty-weights window has `nn.Module` swapped now, in any thread; False while torch.nn is not loaded."""
    module = getattr(sys.modules.get("torch.nn"), "Module", None)
    if module is None:
        return False  # never imports torch: a process that has not loaded it has no window to find
    found = {name: getattr(module, name, None) for name in _PATCHED}
    return any(fn is not None and getattr(fn, "__qualname__", "") != f"Module.{name}" for name, fn in found.items())


def swaps_undone() -> int:
    """How many times this process found an empty-weights swap outside the lock and undid it."""
    return _undone


def _undo_swap(what: str) -> None:
    """torch's own methods put back; one that cannot be found is said once and left, and the load goes on, since a
    build that comes out empty is refused where it is made."""
    global _undone, _unfound_said
    import torch.nn as nn  # noqa: PLC0415
    try:
        own = _torch_own()
    except Exception:  # noqa: BLE001 — finding torch's own must never stop a load
        own = {}
    undone = [name for name, fn in own.items() if getattr(nn.Module, name) is not fn]
    for name in undone:
        setattr(nn.Module, name, own[name])
    if undone:
        _undone += 1
        # It may be another thread's live window, from a load that does not take the lock, or one left behind.
        log.error("An empty-weights swap of nn.Module.%s was found outside the model lock and undone before %s loaded",
                  " and ".join(undone), what)
    unfound = [name for name in _PATCHED if name not in own]
    if unfound and not _unfound_said:
        _unfound_said = True
        log.error("torch's own nn.Module.%s cannot be found behind what replaced it: left as it is",
                  " and ".join(unfound))


@contextlib.contextmanager
def building(what: str):
    """Hold the process's model lock while `what` is built; never wait on anything else inside it. Outermost, it first
    undoes a swap found then, since no other locked load can be inside a window."""
    global _depth
    started = time.monotonic()
    with _LOCK:
        waited = time.monotonic() - started
        if waited > WAIT_SAID_S:
            log.info("%s waited %.1f s for another model's load", what, waited)
        if _depth == 0 and patch_active():
            _undo_swap(what)
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1


def empty_tensors(*modules) -> int:
    """How many weights and buffers of the modules hold no data (the meta device)."""
    return sum(1 for m in modules if hasattr(m, "parameters")
               for t in [*m.parameters(), *m.buffers()] if t.is_meta)
