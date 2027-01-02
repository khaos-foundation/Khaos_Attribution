"""An engine's descriptor: what it is and can do, read as data from its package and validated against the contract's
schema. Both rooms read the same file; the Engine Room pins their copies equal."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

SCHEMA_NAME = "descriptor.schema.json"


class DescriptorError(ValueError):
    """A descriptor that does not say what an engine must say."""


@dataclass(frozen=True)
class Descriptor:
    doc: dict

    @property
    def id(self) -> str:
        return self.doc["id"]

    @property
    def name(self) -> str:
        return self.doc["name"]

    @property
    def status(self) -> str:
        """"stable", or "experimental": offered for trial and labelled so wherever the base model is named."""
        return self.doc.get("status", "stable")

    @property
    def status_note(self) -> str | None:
        return self.doc.get("status_note")

    @property
    def commit(self) -> str | None:
        return (self.doc.get("code") or {}).get("commit")

    @property
    def commit_note(self) -> str | None:
        return (self.doc.get("code") or {}).get("commit_note")

    @property
    def licence(self) -> dict:
        return self.doc["licence"]

    @property
    def variants(self) -> dict:
        return self.doc["variants"]

    @property
    def default_variant(self) -> str:
        return self.doc["default_variant"]

    @property
    def adapter_strength(self) -> float:
        """The default artist strength, one number for both rooms; every descriptor states it."""
        return float(self.doc["adapter_strength"])

    @property
    def render_setting_keys(self) -> tuple:
        return tuple(self.doc.get("render_setting_keys") or ())

    def render_defaults(self, variant: str | None = None) -> dict:
        """The render row for *variant*; an unknown variant resolves on the default's row."""
        v = self.variants.get(variant) or self.variants[self.default_variant]
        return dict(v["render"])

    def render_settings(self, variant: str, **overrides) -> dict:
        """Every render setting for *variant*: the caller's value where given (None means not given), the row's
        otherwise; steps 0 or None means the variant's own."""
        row = self.render_defaults(variant)
        unknown = set(overrides) - set(self.render_setting_keys)
        if unknown:
            raise TypeError(f"render_settings got unknown setting(s): {sorted(unknown)}")
        out = {}
        for k in self.render_setting_keys:
            given, default = overrides.get(k), row[k]
            if k == "steps":
                out[k] = int(given) if given else int(default)
            elif isinstance(default, bool):
                out[k] = bool(default if given is None else given)
            else:
                out[k] = float(default if given is None else given)
        return out

    def render_row(self, variant: str, trained_under: str | None = None) -> dict:
        """Every render setting and the strength for an adapter trained under contract *trained_under*: the row
        of its day, so a default chosen later for other adapters never reaches it. No version means the oldest."""
        row = dict(self.render_defaults(variant))
        strength = self.adapter_strength
        history = sorted((self.variants.get(variant) or {}).get("render_history") or [],
                         key=lambda h: _version_tuple(h["until"]))
        for h in history:
            if not trained_under or _version_tuple(trained_under) <= _version_tuple(h["until"]):
                row.update(h.get("render") or {})
                strength = float(h.get("adapter_strength", strength))
                break
        return {**row, "adapter_strength": strength}

    def variant_config(self, variant: str) -> str | None:
        return (self.variants.get(variant) or {}).get("config")

    def step_clamp(self, variant: str) -> int | None:
        return (self.variants.get(variant) or {}).get("step_clamp")

    def variant_notes(self, variant: str) -> tuple:
        return tuple((self.variants.get(variant) or {}).get("notes") or ())

    def bound(self, name: str, variant: str | None = None) -> tuple:
        """(low, high) for *name*. A bound set per variant reads for *variant* (an unknown one resolves on the
        default's); with no variant it is the envelope of every variant, so a caller that knows no variant
        refuses nothing a variant allows."""
        b = self.doc["bounds"][name]
        if isinstance(b, dict):
            if variant is None:
                return min(lo for lo, _ in b.values()), max(hi for _, hi in b.values())
            b = b.get(variant) or b[self.default_variant]
        lo, hi = b
        return lo, hi

    @property
    def vocal_languages(self) -> dict:
        return dict(self.doc.get("vocal_languages") or {})

    @property
    def default_vocal_language(self) -> str | None:
        return self.doc.get("default_vocal_language")

    @property
    def sings(self) -> bool:
        return bool(self.doc["sings"])

    @property
    def conditioning(self) -> dict:
        return dict(self.doc.get("conditioning") or {})

    @property
    def rework_modes(self) -> tuple:
        return tuple(self.doc.get("rework_modes") or ())

    @property
    def rework(self) -> dict:
        """How the engine reworks around its own worker (noise per strength, seam, extend chunks); empty when its
        engine does that itself."""
        return copy.deepcopy(dict(self.doc.get("rework") or {}))

    @property
    def part_swap(self) -> dict:
        """How closely a swap's re-render follows the piece, on each try, and the longest piece; empty when the engine
        swaps no part."""
        return dict(self.doc.get("part_swap") or {})

    @property
    def weights(self) -> list:
        return list(self.doc["weights"])

    @property
    def adapter(self) -> dict:
        return dict(self.doc["adapter"])

    @property
    def platforms(self) -> dict:
        return {k: tuple(v) for k, v in self.doc["platforms"].items()}

    def supports(self, platform: str, slot: str) -> bool:
        return slot in self.platforms.get(platform, ())

    @property
    def sample_rate(self) -> int:
        return int(self.doc["sample_rate"])

    @property
    def feature_version(self) -> str:
        return self.doc["measure"]["feature_version"]

    @property
    def latent_fps(self) -> float | None:
        """Latent frames a second of audio, for an engine whose seams cut its latents by time; None where unstated."""
        return self.doc.get("latent_fps")

    @property
    def train(self) -> dict:
        """The engine's own training defaults for a recipe; empty when the room's defaults apply."""
        return dict(self.doc.get("train") or {})

    @property
    def recipes(self) -> dict:
        """Named training recipes beside the defaults, ``{name: {label, note, values}}``; empty when there are none."""
        return copy.deepcopy(dict(self.doc.get("recipes") or {}))

    @property
    def runtime(self) -> dict:
        """The switches for how the engine's processes run; empty, every switch off, when the descriptor names none."""
        return dict(self.doc.get("runtime") or {})

    @property
    def memory(self) -> dict:
        """The engine's footprint and its scorer's peak, in GB, as measured on it; empty when never measured."""
        return dict(self.doc.get("memory") or {})


def _schema() -> dict:
    return json.loads(resources.files("khaos_attribution.engines").joinpath(SCHEMA_NAME).read_text(encoding="utf-8"))


def _version_tuple(version: str | None) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", str(version or ""))[:3])


def validate_descriptor(doc: dict) -> dict:
    import jsonschema  # noqa: PLC0415
    try:
        jsonschema.validate(doc, _schema())
    except jsonschema.ValidationError as exc:
        raise DescriptorError(f"engine descriptor: {exc.message} (at {'/'.join(str(p) for p in exc.absolute_path) or 'top level'})") from None
    if doc["default_variant"] not in doc["variants"]:
        raise DescriptorError(f"engine descriptor: default_variant {doc['default_variant']!r} is not a variant")
    for name in doc.get("recipes") or {}:
        # A recipe's name travels on a command line and into a run's record.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", name):
            raise DescriptorError(f"engine descriptor: recipe name {name!r} is not a plain token")
    if ("part_swap" in (doc.get("rework_modes") or [])) != bool(doc.get("part_swap")):
        raise DescriptorError("engine descriptor: part_swap is a rework mode exactly when its block says how")
    if doc.get("rework"):
        longest = doc["bounds"]["duration_seconds"]
        longest = max(hi for _, hi in longest.values()) if isinstance(longest, dict) else longest[1]
        if doc["rework"]["window_seconds"] > longest:
            raise DescriptorError(f"engine descriptor: a rework pass is given {doc['rework']['window_seconds']} s, "
                                  f"past the {longest} s the engine makes at all")
    keys = doc.get("render_setting_keys") or []
    for name, v in doc["variants"].items():
        missing = [k for k in keys if k not in v["render"]]
        if missing:
            raise DescriptorError(f"engine descriptor: variant {name!r} lacks render settings {missing}")
    for name, v in doc["variants"].items():
        for h in v.get("render_history") or []:
            unknown = set(h.get("render") or {}) - set(keys)
            if unknown or not _version_tuple(h.get("until")):
                raise DescriptorError(f"engine descriptor: variant {name!r} has a render_history entry with "
                                      f"unknown settings {sorted(unknown)} or no contract version")
    for name, b in doc["bounds"].items():
        if not isinstance(b, dict):
            continue
        if set(b) != set(doc["variants"]):
            raise DescriptorError(f"engine descriptor: the {name} bound names {sorted(b)} but the variants are "
                                  f"{sorted(doc['variants'])}; a bound set per variant covers every variant and no other")
        for variant, (lo, hi) in b.items():
            default = doc["variants"][variant]["render"].get(name)
            if default is not None and not lo <= default <= hi:
                raise DescriptorError(f"engine descriptor: variant {variant!r} renders {name} {default} by default, "
                                      f"outside its own bound [{lo}, {hi}]")
    return doc


def load_descriptor(path: Path | str) -> Descriptor:
    return Descriptor(validate_descriptor(json.loads(Path(path).read_text(encoding="utf-8"))))


def packaged_descriptor(package: str) -> Descriptor:
    """The descriptor an engine package ships as engine.json, read without importing the package's code."""
    text = resources.files(package).joinpath("engine.json").read_text(encoding="utf-8")
    return Descriptor(validate_descriptor(json.loads(text)))
