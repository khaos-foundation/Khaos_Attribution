"""What a piece with a swapped part is made of: its four parts, where each came from, and what may be said of them. A
record's `parts` is the one place that says it; a room, the signed record and Verify all read it through here."""

from __future__ import annotations

# The four stems every room separates into; all but the voice may be swapped.
STEMS = ("vocals", "drums", "bass", "other")
SWAPPABLE = ("drums", "bass", "other")
LABELS = {"vocals": "voice", "drums": "drums", "bass": "bass", "other": "lead"}
MODE = "part_swap"
# This piece's own render; a stored Khaos piece, named by its ID; or the person's own recording, on their word.
GENERATED, KEPT, SUPPLIED = "generated", "kept", "supplied_by_listener"
ORIGINS = (GENERATED, KEPT, SUPPLIED)


def label(part: str) -> str:
    """What a person calls a part: the fourth stem is the lead."""
    return LABELS[part]


def made_of(part: str, *, source_id: str | None, source_parts: list | None = None) -> list[dict]:
    """The parts of a piece that swaps *part*. The rest keep what the source's own parts say, so a swap of a swap names
    each part's first piece; no source ID means the rest is the person's recording."""
    if part not in SWAPPABLE:
        raise ValueError(f"{part!r} is not a part that can be swapped")
    before = {p["part"]: p for p in source_parts or []}
    out = []
    for stem in STEMS:
        was = before.get(stem) or {}
        if stem == part:
            row = {"origin": GENERATED, "generation_id": None}
        elif was.get("origin") == SUPPLIED or source_id is None:
            row = {"origin": SUPPLIED, "generation_id": None}
        else:
            row = {"origin": KEPT, "generation_id": was["generation_id"] if was.get("origin") == KEPT else source_id}
        out.append({"part": stem, **row})
    return out


def of(record: dict | None) -> list[dict]:
    """A record's parts, or an empty list for a piece made in one, or for a list in no shape this contract writes: a
    stranger's file is read through here too."""
    found = record.get("parts") if isinstance(record, dict) else None
    if not isinstance(found, list) or not all(isinstance(p, dict) and p.get("part") in STEMS and p.get("origin") in ORIGINS
                                              for p in found):
        return []
    return found


def holds_a_recording(record: dict | None) -> bool:
    """Whether a piece holds someone's own recording."""
    return any(p.get("origin") == SUPPLIED for p in of(record))


def may_be_fingerprinted(record: dict | None) -> bool:
    """Never a piece holding a recording: its fingerprint is the recording's, and an index would answer that Khaos made
    the person's own file."""
    return not holds_a_recording(record)


def generated_part(record: dict | None) -> str | None:
    """The one part this piece's own render made, which its split stands for; None for a piece made whole."""
    return next((p["part"] for p in of(record) if p.get("origin") == GENERATED), None)


def split_scope(record: dict | None) -> str | None:
    """What a swapped piece's split stands for, in one sentence or two; None for a piece made whole."""
    part = generated_part(record)
    if part is None:
        return None
    rest = ("The rest was supplied by the listener and is outside it." if holds_a_recording(record)
            else "The other parts keep the split of the piece they came from.")
    return f"This split is for the new {label(part)} only, read from the whole render it was taken from. {rest}"


# What both rooms say, in the same words.
RECORDING_REWORK = ("This piece holds a person's own recording, so it can only have a part swapped: any other rework would make "
                    "the recording over.")
RECORDING_STEMS = "This piece holds a person's own recording, so its stems are not exported."
SWAPPED_REWORK = ("A part of this piece was swapped, so a section cannot be fixed or added: the record could no longer say "
                  "where each part came from. Fix or lengthen the piece first, then swap.")
MARKED_UPLOAD = ("This recording already carries a Khaos mark, so its parts are not yours alone to keep. Swap a part from "
                 "the piece's own card instead.")
UNCHECKED_UPLOAD = "This recording could not be checked for a Khaos mark, so nothing was made. Try it again, or send it as a WAV."
RENDER_GONE = "The render this piece's new part came from is not kept, so its split cannot be read."


def rework_refused(record: dict | None, mode: str) -> str | None:
    """Why a piece with a swapped part may not be reworked this way, or None."""
    if mode == MODE or not of(record):
        return None
    if holds_a_recording(record):
        return RECORDING_REWORK
    return SWAPPED_REWORK if mode in ("repaint", "extend") else None


NOT_PAYABLE = "This split is for one part of the piece, and nothing says how much of the piece that part is."


def disclosure(record: dict | None) -> str | None:
    """What is AI-generated in a piece holding a recording, for its file, its card and Verify; None for any other piece,
    which is AI-generated whole."""
    part = generated_part(record)
    if part is None or not holds_a_recording(record):
        return None
    supplied = [label(p["part"]) for p in of(record) if p["origin"] == SUPPLIED]
    kept = [label(p["part"]) for p in of(record) if p["origin"] == KEPT]
    made = [label(part), *kept]
    if len(supplied) == len(STEMS) - 1:
        return f"The {label(part)} {'is' if part in ('bass', 'other') else 'are'} AI-generated. The rest was supplied by the listener."
    return f"AI-generated: {', '.join(made)}. Supplied by the listener: {', '.join(supplied)}."


__all__ = ["GENERATED", "KEPT", "LABELS", "MARKED_UPLOAD", "MODE", "NOT_PAYABLE", "ORIGINS", "RECORDING_REWORK", "RECORDING_STEMS",
           "RENDER_GONE", "STEMS", "SUPPLIED", "SWAPPABLE", "SWAPPED_REWORK", "UNCHECKED_UPLOAD", "disclosure",
           "generated_part", "holds_a_recording", "label", "made_of", "may_be_fingerprinted", "of", "rework_refused", "split_scope"]
