"""The one listing and removal rule: what an operating system leaves beside a file is never read, and never stops a removal."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from khaos_attribution import files as F

SRC = Path(__file__).resolve().parents[1] / "src"
LEFTOVERS = ["._take_0.wav", "._lokr_weights.safetensors", ".DS_Store", "Thumbs.db", "desktop.ini", "__MACOSX",
             ".Spotlight-V100", ".fseventsd", "$RECYCLE.BIN", ".AppleDouble", ".apdisk", ".localized"]


def _seed(folder: Path) -> None:
    """A folder as an exFAT drive leaves it: each real file and folder with a ``._`` twin, and the indexers' droppings."""
    (folder / "sub").mkdir(parents=True)
    for rel in ("take_0.wav", "lokr_weights.safetensors", "score.json", ".removing-x", "sub/inner.wav"):
        (folder / rel).write_bytes(b"real")
        twin = (folder / rel).with_name("._" + Path(rel).name)
        twin.write_bytes(b"\x00\x05\x16\x07" + b"\xff" * 60)
    (folder / "._sub").write_bytes(b"\x00\x05\x16\x07")
    for name in (".DS_Store", "Thumbs.db", "desktop.ini"):
        (folder / name).write_bytes(b"x")
    (folder / "__MACOSX").mkdir()
    (folder / "__MACOSX" / "take_0.wav").write_bytes(b"x")


@pytest.mark.parametrize("name", LEFTOVERS)
def test_a_leftover_is_known_as_one(name):
    """Every name an operating system writes on its own is a leftover, and never a real file."""
    assert F.is_os_leftover(name) and not F.is_real_file(name)


@pytest.mark.parametrize("name", [".removing-run_1", ".pending_removals.unfiled.jsonl", ".khaos-storage.json"])
def test_the_apps_own_hidden_names_are_listed_but_are_not_tracks(name):
    """A hidden name the app writes stays visible to a listing; only is_real_file keeps it out of the tracks."""
    assert not F.is_os_leftover(name) and not F.is_real_file(name)


@pytest.mark.parametrize("name", ["take_0.wav", "...And Then.mp3", "a/b/song.flac", "C:\\x\\song.wav"])
def test_a_real_name_is_real(name):
    assert F.is_real_file(name) and not F.is_os_leftover(name)


def test_listings_drop_the_leftovers_and_keep_the_apps_hidden_names(tmp_path):
    """glob, rglob, iterdir, listdir and walk each return the real entries only, sorted."""
    _seed(tmp_path)
    assert [p.name for p in F.real_glob(tmp_path, "*.wav")] == ["take_0.wav"]
    assert [p.name for p in F.real_glob(tmp_path, "*.safetensors")] == ["lokr_weights.safetensors"]
    assert sorted(p.relative_to(tmp_path).as_posix() for p in F.real_rglob(tmp_path, "*.wav")) == ["sub/inner.wav",
                                                                                                    "take_0.wav"]
    names = [p.name for p in F.real_iterdir(tmp_path)]
    assert names == sorted(names) == [".removing-x", "lokr_weights.safetensors", "score.json", "sub", "take_0.wav"]
    assert F.real_listdir(tmp_path) == names
    walked = {Path(r).relative_to(tmp_path).as_posix(): sorted(fs) for r, _, fs in F.real_walk(tmp_path)}
    assert walked == {".": [".removing-x", "lokr_weights.safetensors", "score.json", "take_0.wav"],
                      "sub": ["inner.wav"]}
    assert F.real_match(os.listdir(tmp_path), "*.json") == ["score.json"]


def test_remove_leftovers_takes_the_leftover_files_and_nothing_else(tmp_path):
    """A plain walk of the folder afterwards meets no twin, dropping or metadata folder; real files, the app's hidden
    names, and a trash or system folder with all it holds stay; a leftover-named link goes, never what it names."""
    _seed(tmp_path)
    for kept in (".Trashes", "$RECYCLE.BIN"):
        (tmp_path / kept).mkdir()
        (tmp_path / kept / "a person's file.wav").write_bytes(b"x")
        (tmp_path / kept / "._a person's file.wav").write_bytes(b"x")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / ".AppleDouble").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert F.remove_leftovers(tmp_path) == 11
    assert sorted(os.listdir(tmp_path)) == ["$RECYCLE.BIN", ".Trashes", ".removing-x", "elsewhere",
                                            "lokr_weights.safetensors", "score.json", "sub", "take_0.wav"]
    assert os.listdir(tmp_path / "sub") == ["inner.wav"]
    for kept in (".Trashes", "$RECYCLE.BIN"):
        assert sorted(os.listdir(tmp_path / kept)) == ["._a person's file.wav", "a person's file.wav"], "never entered"
    assert F.remove_leftovers(tmp_path) == 0 and F.remove_leftovers(tmp_path / "gone") == 0


def test_a_missing_folder_lists_as_the_plain_call_does(tmp_path):
    """glob lists nothing for a missing folder and iterdir raises, so a call site keeps its behaviour."""
    gone = tmp_path / "gone"
    assert F.real_glob(gone, "*") == [] and F.real_rglob(gone, "*") == []
    with pytest.raises(FileNotFoundError):
        F.real_iterdir(gone)
    with pytest.raises(FileNotFoundError):
        F.real_listdir(gone)


def test_remove_tree_takes_a_folder_whose_twins_vanish_with_their_files(tmp_path, monkeypatch):
    """A twin that is gone by the time rmtree reaches it, as on exFAT, is not an error."""
    _seed(tmp_path / "run")
    real_unlink, real_scandir = os.unlink, os.scandir

    class FilesThenTwins(list):
        """A folder's entries, each twin after the files: a disk lists them in an order of its own."""
        def __init__(self, folder):
            with real_scandir(folder) as entries:
                super().__init__(sorted(entries, key=lambda e: os.fsdecode(e.name).startswith("._")))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    def unlink_with_twin(path, *args, **kwargs):
        real_unlink(path, *args, **kwargs)
        name = os.fsdecode(path)
        twin = os.path.join(os.path.dirname(name), "._" + os.path.basename(name))
        dir_fd = kwargs.get("dir_fd")
        try:
            real_unlink(twin, dir_fd=dir_fd) if dir_fd is not None else real_unlink(twin)
        except FileNotFoundError:
            pass

    monkeypatch.setattr(os, "unlink", unlink_with_twin)
    monkeypatch.setattr(os, "scandir", FilesThenTwins)
    with pytest.raises(FileNotFoundError):
        shutil.rmtree(tmp_path / "run")
    F.remove_tree(tmp_path / "run")
    assert not (tmp_path / "run").exists()
    F.remove_tree(tmp_path / "run", missing_ok=True)


def test_copy_and_move_leave_the_leftovers_behind(tmp_path):
    _seed(tmp_path / "a")
    F.copy_tree(tmp_path / "a", tmp_path / "b")
    assert sorted(os.listdir(tmp_path / "b")) == F.real_listdir(tmp_path / "a")
    F.move(tmp_path / "b", tmp_path / "c")
    assert not (tmp_path / "b").exists() and (tmp_path / "c" / "sub" / "inner.wav").is_file()


@pytest.fixture(scope="module")
def exfat(tmp_path_factory):
    """A small real exFAT drive, where macOS itself writes and removes the twins."""
    if sys.platform != "darwin" or not shutil.which("hdiutil"):
        pytest.skip("needs macOS's hdiutil to make an exFAT drive")
    work = tmp_path_factory.mktemp("exfat")
    image, mnt = work / "drive.dmg", work / "mnt"
    mnt.mkdir()
    made = subprocess.run(["hdiutil", "create", "-size", "16m", "-fs", "ExFAT", "-volname", "KX", str(image)],
                          capture_output=True, text=True)
    if made.returncode != 0:
        pytest.skip(f"hdiutil could not make an exFAT image: {made.stderr.strip()[:200]}")
    att = subprocess.run(["hdiutil", "attach", "-nobrowse", "-mountpoint", str(mnt), str(image)],
                         capture_output=True, text=True)
    if att.returncode != 0:
        pytest.skip(f"hdiutil could not attach the image: {att.stderr.strip()[:200]}")
    try:
        yield mnt
    finally:
        subprocess.run(["hdiutil", "detach", "-force", str(mnt)], capture_output=True)


def test_on_a_real_exfat_drive(exfat):
    """On a real exFAT drive the plain calls read the twins and rmtree fails; the helpers do neither."""
    run = exfat / "run"
    (run / "final").mkdir(parents=True)
    for name in ("final/lokr_weights.safetensors", "take_0.wav", "score.json"):
        (run / name).write_bytes(b"real")
        subprocess.run(["xattr", "-w", "com.apple.provenance", "x", str(run / name)], capture_output=True)
    if not any(n.startswith("._") for n in os.listdir(run)):
        pytest.skip("macOS wrote no ._ twins on this drive")
    assert sorted((run / "final").glob("*.safetensors"))[0].name.startswith("._")
    assert [p.name for p in F.real_glob(run / "final", "*.safetensors")] == ["lokr_weights.safetensors"]
    assert [p.name for p in F.real_glob(run, "*.wav")] == ["take_0.wav"]
    copy = exfat / "copy"
    shutil.copytree(run, copy)
    with pytest.raises(FileNotFoundError):
        shutil.rmtree(copy)
    F.remove_tree(copy)
    F.remove_tree(run)
    assert not copy.exists() and not run.exists()


def test_remove_leftovers_on_a_real_exfat_drive(exfat):
    """The twins macOS writes beside a latents folder's files go, so a reader listing it plainly sees each clip once."""
    latents = exfat / "latents"
    latents.mkdir()
    for name in ("a.npy", "a.json", "b.npy", "b.json"):
        (latents / name).write_bytes(b"real")
        subprocess.run(["xattr", "-w", "com.apple.provenance", "x", str(latents / name)], capture_output=True)
    if not any(n.startswith("._") for n in os.listdir(latents)):
        pytest.skip("macOS wrote no ._ twins on this drive")
    F.remove_leftovers(latents)
    assert sorted(os.listdir(latents)) == ["a.json", "a.npy", "b.json", "b.npy"]
    F.remove_tree(latents)


# What may still call the plain listing and removal functions: the helper itself, and a line marked with its reason.
_LISTING_ATTRS = {"glob", "rglob", "iterdir"}
_PLAIN = {("os", "listdir"), ("os", "scandir"), ("os", "walk"), ("glob", "glob"), ("glob", "iglob"),
          ("shutil", "rmtree"), ("shutil", "move"), ("shutil", "copytree")}
MARK = "# os-leftovers:"


def _plain_calls(path: Path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and any((node.module, n.name) in _PLAIN for n in node.names):
            yield f"{path.relative_to(SRC).as_posix()}:{node.lineno}: {lines[node.lineno - 1].strip()}"
            continue
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        f = node.func
        plain_walk = f.attr == "walk" and not (isinstance(f.value, ast.Name) and f.value.id in ("ast", "os"))
        plain = (isinstance(f.value, ast.Name) and (f.value.id, f.attr) in _PLAIN) or f.attr in _LISTING_ATTRS
        if plain or plain_walk:
            line = lines[node.lineno - 1]
            reason = line.split(MARK, 1)[1].strip() if MARK in line else ""
            if not reason:
                yield f"{path.relative_to(SRC).as_posix()}:{node.lineno}: {line.strip()}"


def test_every_listing_and_removal_goes_through_the_helper():
    """A plain glob, iterdir, listdir, walk, rmtree, move or copytree reads or trips on the twins; each line that keeps
    one names its reason with ``# os-leftovers:``."""
    found = [hit for p in sorted(SRC.rglob("*.py")) if p.name != "files.py" or p.parent.name != "khaos_attribution"
             for hit in _plain_calls(p)]
    assert found == [], "list or remove through khaos_attribution.files:\n" + "\n".join(found)


def test_ace_steps_dataset_is_handed_the_real_pairs(tmp_path):
    """ACE-Step's dataset lists its folder itself unless a manifest names the pairs; the manifest names the real
    pairs only, in the folder's own order."""
    import json
    from khaos_attribution.engines.acestep.train import PAIR_MANIFEST, write_pair_manifest
    _seed(tmp_path)
    for name in ("a_seg_000.pt", "b_seg_001.pt"):
        (tmp_path / name).write_bytes(b"pair")
        (tmp_path / f"._{name}").write_bytes(b"\x00\x05\x16\x07")
    path = write_pair_manifest(tmp_path)
    samples = json.loads(path.read_text(encoding="utf-8"))["samples"]
    assert path.name == PAIR_MANIFEST and sorted(samples) == ["a_seg_000.pt", "b_seg_001.pt"]
    assert samples == [n for n in os.listdir(tmp_path) if n in samples]
    assert write_pair_manifest(tmp_path / "gone") is None


def _no_rename(monkeypatch):
    """os.rename refused, as it is between two drives."""
    import errno

    def refuse(*_a, **_k):
        raise OSError(errno.EXDEV, "Cross-device link")
    monkeypatch.setattr(os, "rename", refuse)


def test_a_move_between_drives_copies_the_real_entries_and_removes_the_source(tmp_path, monkeypatch):
    _seed(tmp_path / "a")
    (tmp_path / "a" / "link").symlink_to("take_0.wav")
    _no_rename(monkeypatch)
    F.move(tmp_path / "a", tmp_path / "b")
    assert not (tmp_path / "a").exists()
    assert sorted(os.listdir(tmp_path / "b")) == sorted([*F.real_listdir(tmp_path / "b")])
    assert os.readlink(tmp_path / "b" / "link") == "take_0.wav"


def test_a_move_refuses_what_shutil_refuses(tmp_path, monkeypatch):
    """Into itself, or onto a name already in the destination folder: refused, and nothing is lost."""
    _seed(tmp_path / "a")
    _no_rename(monkeypatch)
    with pytest.raises(shutil.Error, match="into itself"):
        F.move(tmp_path / "a", tmp_path / "a" / "sub")
    (tmp_path / "d" / "a").mkdir(parents=True)
    with pytest.raises(shutil.Error, match="already exists"):
        F.move(tmp_path / "a", tmp_path / "d")
    assert (tmp_path / "a" / "take_0.wav").read_bytes() == b"real"


def test_a_case_only_rename_is_a_rename(tmp_path):
    (tmp_path / "Run").mkdir()
    (tmp_path / "Run" / "x.wav").write_bytes(b"real")
    F.move(tmp_path / "Run", tmp_path / "run")
    assert (tmp_path / "run" / "x.wav").read_bytes() == b"real"


def test_remove_tree_on_a_missing_folder_raises_unless_asked_not_to(tmp_path):
    with pytest.raises(FileNotFoundError):
        F.remove_tree(tmp_path / "gone")
    F.remove_tree(tmp_path / "gone", missing_ok=True)
    F.remove_tree(tmp_path / "gone", ignore_errors=True)


def test_a_bottom_up_walk_skips_the_leftovers_too(tmp_path):
    _seed(tmp_path)
    roots = [Path(r).relative_to(tmp_path).as_posix() for r, _, _ in F.real_walk(tmp_path, topdown=False)]
    assert sorted(roots) == [".", "sub"]
