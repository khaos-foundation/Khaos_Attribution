"""c2pa-python stays below 0.39 wherever the contract asks for it: 0.39 reads an expired certificate as tampered."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
REFUSED = ("0.39.0", "0.39.1", "0.39.2", "0.40.0", "1.0.0")


def _c2pa_requirements() -> dict[str, Requirement]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    groups = {"dependencies": project.get("dependencies", []), **project.get("optional-dependencies", {})}
    return {name: req for name, reqs in groups.items() for req in map(Requirement, reqs)
            if canonicalize_name(req.name) == "c2pa-python"}


def test_every_extra_that_asks_for_c2pa_refuses_0_39_and_later():
    """A room that installs any extra naming c2pa-python can never resolve 0.39 or later, however its lock moves."""
    found = _c2pa_requirements()
    assert {"credentials", "verify", "rooms"} <= set(found)
    for name, req in found.items():
        assert "0.38.0" in req.specifier, name
        for version in REFUSED:
            assert version not in req.specifier, f"{name} admits c2pa-python {version}"


def test_the_lock_holds_a_c2pa_below_0_39():
    """The suite runs on what uv.lock holds, so the lock is held to the same cap."""
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    locked = re.search(r'^name = "c2pa-python"\nversion = "([^"]+)"', lock, re.M).group(1)
    assert Version(locked) < Version("0.39")
