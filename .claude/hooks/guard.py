"""PreToolUse guard: nothing under a folder named data, artists or outputs is edited or removed from a session.
Called by guard.sh with the call on stdin, then the root and the folders it guards under it (none: the root is one).
"""
import json
import os
import re
import shlex
import sys
import threading

PROTECTED = ("data", "artists", "outputs")
# Tracked notes inside a protected folder; they are source and stay editable.
TRACKED_NOTES = ("artists/README.md",)
REMOVERS = ("rm", "rmdir", "unlink", "shred", "truncate", "grm", "grmdir", "gunlink", "gshred", "gtruncate")
FINDERS = ("find", "gfind")
SHELLS = ("bash", "sh", "zsh", "dash", "ksh")
WRAPPERS = ("sudo", "env", "command", "exec", "nice", "nohup", "time", "timeout", "caffeinate", "xargs")
KNOWN = REMOVERS + FINDERS + SHELLS + WRAPPERS + ("rsync", "git", "eval", "trap", "ssh")
# Commands whose words are only text, or are only read, copied or moved: what they are handed is never judged.
HARMLESS = ("echo", "printf", "cat", "grep", "egrep", "fgrep", "rg", "sed", "ls", "gh", "head", "tail", "wc", "diff",
            "sort", "uniq", "cut", "tr", "cp", "mv", "mkdir", "test", "[", "[[")
# Commands that never run what a pipe hands them, though their own words may not be harmless.
READERS = HARMLESS + ("git", "awk", "tee", "jq")
KEYWORDS = ("if", "then", "elif", "else", "do", "while", "until", "!", "{", "export", "local", "declare", "readonly")
# What moves a checkout's HEAD or its files, and the words a switch or checkout to a tag may carry besides the tag.
CONTRACT_MOVERS = ("pull", "merge", "rebase", "reset", "switch", "checkout", "commit", "cherry-pick", "revert", "am",
                   "restore", "stash")
TAG_OPTIONS = ("--detach", "-d", "-q", "--quiet")
GIT_VALUE_OPTIONS = ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--config-env")
RSYNC_VALUE_OPTIONS = ("--exclude", "--include", "--filter", "-f", "-e", "--rsh", "--files-from", "--exclude-from",
                       "--include-from")
FIND_PATTERNS = ("-path", "-ipath", "-wholename", "-name", "-iname", "-regex")
SSH_VALUE_OPTIONS = "bcDEeFIiJLlmOopQRSWw"
# A path's divider: Windows takes a backslash too.
SLASH = r"[/\\]" if os.name == "nt" else "/"
ASSIGNMENT = re.compile(r"[A-Za-z_]\w*\+?=")
VARIABLE = re.compile(r"\$(\w+)|\$\{(\w+)\}")
# A brace list or range, not a ${...} variable: the innermost first.
BRACE = re.compile(r"(?<!\$)\{([^{}]*)\}")
REDIRECT = re.compile(r"\d*(?:<|>>?|&>>?)(.*)")
GLOB = re.compile(r"[*?\[]")
HEREDOC = re.compile(r"<<(-?)[ \t]*((?:\\.|'[^']*'|\"[^\"]*\"|[^\s;&|()<>'\"\\])+)")
# A heredoc is a script when a shell is in its pipeline, or when it is written to a shell script's file.
SHELL_WORD = re.compile(r"(?<![\w.-])(?:bash|sh|zsh|dash|ksh|ssh)(?![\w.-])|>\s*[^\s;|&<>]*\.(?:sh|bash|zsh)(?![\w.])")
INTERPRETER = r"(?:python[\d.]*|perl|ruby|node|osascript)"
INTERPRETER_WORD = re.compile(r"(?<![\w.-])" + INTERPRETER + r"(?![\w.-])")
# Code cannot be read as shell: a call that removes, and a protected folder written as a file path (not a URL).
CODE_REMOVE = re.compile(r"rmtree|removedirs|os\.(?:remove|unlink|rmdir)|\.(?:unlink|rmdir)\(|(?:rm|unlink|rmdir)Sync"
                         r"|[\"']rm[\"']|(?<![\w.-])rm\s+-|(?<![\w.])unlink\b")
CODE_PATH = re.compile(r"(?<![A-Za-z0-9_])(?<!api/)(?<!operator/)(?:data|artists|outputs)" + SLASH)
CODE_REMOVE_NAMED = re.compile(r"(?:rmtree|removedirs|remove|unlink|rmdir|rmSync|unlinkSync|rmdirSync)\(\s*[rfb]?[\"']"
                               r"[^\"']*(?<![A-Za-z0-9_])(?:data|artists|outputs)[\"']")
# A protected folder named by its bare quoted name where code builds a path: joined with a slash (Path(r) / "data"),
# or handed to a call as an argument (os.path.join(r, "data"), Path(r, "data")), at any depth of brackets.
CODE_JOINED = re.compile(r"/\s*[rfbu]?[\"'](?:data|artists|outputs)[\"']|[rfbu]?[\"'](?:data|artists|outputs)[\"']\s*/"
                         r"|[(,]\s*[rfbu]?[\"'](?:data|artists|outputs)[\"']\s*[,)]")
CRUDE_VERB = re.compile(r"(?<![A-Za-z0-9_])(?:rm|remove|unlink|shred|truncate)|-delete|--del")
# In the words of a command the guard does not model, a removing word is not an option (--rm) or part of a path.
HANDED_VERB = re.compile(r"(?<![\w./-])(?:rm|remove|unlink|shred|truncate)|(?<![\w-])-delete|--del")
CRUDE_PATH = re.compile(r"(?<![A-Za-z0-9_])(?:data|artists|outputs)" + SLASH)
# The removing word of the floor rule: a line that holds one the guard cannot place, and a protected path, is refused.
REMOVING_WORD = re.compile(r"(?<![A-Za-z0-9_-])rm(?:dir|tree|Sync|dirSync)?(?![A-Za-z0-9_])")
# The most folders a removal's glob may expand to for the guard to judge each one.
GLOB_FOLDERS = 256
# The most values a removal's target may expand to (variables and brace lists) for the guard to judge each one.
EXPANSIONS = 256
# Where a loop or a group ends: what it printed may be piped on from there.
CLOSERS = ("done", "fi", "esac", "}")
# Claude Code lets a call through when its hook outlasts the 10 seconds each settings.json gives it: refuse first.
LIMIT_SECONDS = 8


class Refuse(Exception):
    pass


class ContractRefuse(Refuse):
    """A refusal of the contract rule, said as it is: it is not about artist material."""


def native(path):
    """A path as the system opens it: on Windows a backslash divides it and Git Bash's /c/x is C:/x; anywhere else
    the path as written. Only a word judged as a path is read this way, never a line about to be read again."""
    if os.name != "nt":
        return path
    path = path.replace("\\", "/")
    drive = re.fullmatch(r"/([A-Za-z])(/.*)?", path, re.S)
    return drive.group(1).upper() + ":" + (drive.group(2) or "/") if drive else path


def under(full, base):
    """True when a path sits below a folder; Windows compares paths in any case."""
    return os.path.normcase(full).startswith(os.path.normcase(base) + os.sep)


def protected_under(full, bases, notes=()):
    """The protected folder a path sits under inside one of the repositories, or None."""
    for base in bases:
        if not under(full, base):
            continue
        parts = os.path.relpath(full, base).replace(os.sep, "/").split("/")
        for i, part in enumerate(parts[:-1]):
            if part.lower() in PROTECTED:
                if "/".join(parts[i:]) in notes:
                    break
                return part
    return None


# --- Edit, Write, NotebookEdit ---

def judge_edit(path, cwd, bases):
    given = os.path.abspath(os.path.join(native(cwd), native(path)))
    # A protected folder may be a link to another disk, so the path is judged as written and as resolved.
    for full in {given, os.path.realpath(given)}:
        name = protected_under(full, bases, TRACKED_NOTES)
        if name:
            raise Refuse(path + " is under a folder named " + name + "; artist material is never edited from a session")


def main_checkout(root):
    """The main checkout of the worktree at root, read from the link its .git file holds; None when root is not one."""
    gitfile = os.path.join(root, ".git")
    if not os.path.isfile(gitfile):
        return None
    # git writes the link with forward slashes on Windows too, and may write it relative to the worktree.
    link = native(open(gitfile, encoding="utf-8").read().split("gitdir:", 1)[-1].strip())
    gitdir = os.path.normpath(os.path.join(root, link))
    found = gitdir.split(os.sep + ".git" + os.sep + "worktrees")[0]
    return found if found != gitdir else None


def judge_sibling(path, cwd, root):
    """Refuse a write into another repository: a folder beside this one, or beside its main checkout, holding .git."""
    given = os.path.abspath(os.path.join(native(cwd), native(path)))
    parents, own = set(), {os.path.basename(root)}
    main = main_checkout(root)
    if main:
        parents.add(os.path.dirname(main))
        own.add(os.path.basename(main))
    parents.add(os.path.dirname(root))
    for full in {given, os.path.realpath(given)}:
        for parent in parents | {os.path.realpath(p) for p in parents}:
            if under(full, parent):
                first = os.path.relpath(full, parent).split(os.sep)[0]
                if os.path.normcase(first) not in {os.path.normcase(name) for name in own} \
                        and os.path.exists(os.path.join(parent, first, ".git")):
                    raise Refuse(path + " is inside the " + first + " repository; this one never writes to another")


# --- Bash: the line is split into simple commands, and only a removing command's own words are read ---

def closing(text, i, quote, escapes=True):
    """Index of the quote that closes the one at text[i]."""
    j = i + 1
    while j < len(text):
        if escapes and text[j] == "\\":
            j += 2
        elif text[j] == quote:
            return j
        else:
            j += 1
    raise ValueError("no closing quote")


def substitution(text, i, nested):
    """Where a command substitution opens at text[i]: queue its body and return the index after it; else None."""
    if text[i] == "`":
        j = closing(text, i, "`")
        nested.append(text[i + 1:j].replace("\\`", "`"))
        return j + 1
    if text.startswith("$(", i):
        _, inside, j = scan(text, i + 2, True)
        # $(( )) is arithmetic, not a command: only the substitutions inside it are commands.
        nested.extend(inside if text.startswith("$((", i) else [text[i + 2:j]])
        return j + 1
    return None


def double_quoted(text, i, nested):
    """The double-quoted string opening at text[i], each substitution replaced by $_, and the index after it."""
    out, j = ['"'], i + 1
    while j < len(text):
        if text[j] == "\\":
            out.append(text[j:j + 2])
            j += 2
        elif text[j] == '"':
            return "".join(out) + '"', j + 1
        else:
            k = substitution(text, j, nested)
            out.append(text[j] if k is None else "$_")
            j = j + 1 if k is None else k
    raise ValueError("no closing quote")


def code_path(text):
    """True when code names a protected folder as a path: written with a slash, or joined from its bare name."""
    return bool(CODE_PATH.search(text) or CODE_JOINED.search(text))


def crude_path(text):
    """The crude rules' protected path: a protected name and a slash anywhere, or a name joined as code joins it."""
    return bool(CRUDE_PATH.search(text) or CODE_JOINED.search(text))


def code_removes(code):
    return bool(CODE_REMOVE.search(code) and code_path(code) or CODE_REMOVE_NAMED.search(code))


def occurrences(text):
    return len(REMOVING_WORD.findall(text))


def heredoc_bodies(cmd, i, pending, nested, pieces):
    """Skip the heredoc bodies starting at cmd[i]. One that is run is queued; one that is only text is not read,
    and the removing words in it are counted for the command it is handed to."""
    for delimiter, strip_tabs, quoted, pipeline, owner in pending:
        line, body, ended = cmd[pipeline:i], [], False
        while i < len(cmd) and not ended:
            j = cmd.find("\n", i)
            j = len(cmd) if j < 0 else j
            text, i = cmd[i:j], j + 1
            ended = (text.lstrip("\t") if strip_tabs else text) == delimiter
            if not ended:
                body.append(text)
        body = "\n".join(body)
        # A body with no end may not be a heredoc at all (a << inside arithmetic), so it is read as commands too.
        if SHELL_WORD.search(line) or not ended:
            nested.append(body)
        elif INTERPRETER_WORD.search(line):
            if code_removes(body):
                raise Refuse("the code in the heredoc holds a removing call and a data/, artists/ or outputs/ path")
        elif quoted:
            pieces[owner][3] += occurrences(body)
        else:
            pieces[owner][3] += occurrences(double_quoted('"' + body.replace('"', " ") + '"', 0, nested)[0])
    return min(i, len(cmd))


def scan(cmd, i=0, bracketed=False):
    """Split a command line into simple commands: [text, a pipe feeds it, removing words in its comments, and in the
    heredoc text it is handed]; also the command lines nested in it, and where it ended. With `bracketed`, the line
    is the inside of a $( ) and ends at its bracket."""
    pieces, nested, buf, pending, pipeline, depth, piped, comments = [], [], [], [], i, 0, False, 0
    while i < len(cmd):
        c, after = cmd[i], cmd[i + 1:i + 2]
        last = buf[-1][-1] if buf else " "
        if c == "\\":
            if after != "\n":
                buf.append(cmd[i:i + 2])
            i += 2
        elif c == "'":
            j = closing(cmd, i, c, escapes=False)
            buf.append(cmd[i:j + 1])
            i = j + 1
        elif c == '"':
            text, i = double_quoted(cmd, i, nested)
            buf.append(text)
        elif c == "$" and after == "'":
            j = closing(cmd, i + 1, "'")
            buf.append(shlex.quote(re.sub(r"\\(.)", r"\1", cmd[i + 2:j])))
            i = j + 1
        elif c == "$" and after == '"':
            i += 1
        elif c == "#" and last.isspace():
            j = cmd.find("\n", i)
            j = len(cmd) if j < 0 else j
            comments += occurrences(cmd[i:j])
            i = j
        elif cmd.startswith("<<", i) and cmd[i + 2:i + 3] != "<" and last != "<":
            found = HEREDOC.match(cmd, i)
            if not found:
                raise ValueError("heredoc without a delimiter")
            word = re.sub(r"[\\'\"]", "", found.group(2))
            pending.append((word, bool(found.group(1)), word != found.group(2), pipeline, len(pieces)))
            buf.append(" ")
            i = found.end()
        elif c == "&" and (after == ">" or last in "<>"):
            buf.append(c)
            i += 1
        elif c == "|" and last == ">":
            buf.append(c)
            i += 1
        elif c in ";&|()\n":
            pieces.append(["".join(buf), piped, comments, 0])
            if c == ")" and bracketed and depth == 0:
                return pieces, nested, i
            depth += (c == "(") - (c == ")")
            operator = cmd[i:i + 2] if cmd[i:i + 2] in ("&&", "||", "|&", ";;") else c
            buf, piped, comments = [], operator in ("|", "|&"), 0
            i += len(operator)
            if c == "\n" and pending:
                i = heredoc_bodies(cmd, i, pending, nested, pieces)
                pending = []
            if not piped:
                pipeline = i
        else:
            k = substitution(cmd, i, nested)
            buf.append(c if k is None else "$_")
            i = i + 1 if k is None else k
    if bracketed:
        raise ValueError("no closing bracket")
    return pieces + [["".join(buf), piped, comments, 0]], nested, i


def named(word, fold=True):
    """True when a word holds a protected folder name as a path segment (in any case, unless `fold` is false)."""
    # A word with a space in it may be a sentence, so only its slashes divide it.
    if re.search(r"\s", word):
        dividers = SLASH
    else:
        dividers = r"[/\\:={},]" if os.name == "nt" else r"[/:={},]"
    return any((part.lower() if fold else part) in PROTECTED for part in re.split(dividers, word))


def reaches(word, cwd):
    """True when a word names a protected folder, or holds a glob that expands to one."""
    if named(word):
        return True
    if "$" in word or not GLOB.search(word):
        return False
    import fnmatch
    import glob
    parts = native(word).split("/")
    for i, part in enumerate(parts):
        for name in PROTECTED:
            if GLOB.search(part) and fnmatch.fnmatch(name, part.lower()):
                if cwd is None:
                    return True
                stem = os.path.expanduser("/".join(parts[:i] + [name]))
                if next(glob.iglob(os.path.join(glob.escape(cwd), stem)), None) is not None:
                    return True
    return False


def expand(word, variables, strict=False):
    """The word with each variable the line itself sets replaced by its values, and its brace lists expanded, the
    word as written kept beside its expansions; any other variable is left as written. With `strict` (a removal's
    target), more values than the guard reads is refused unread."""
    out = [word]
    for found in VARIABLE.finditer(word):
        values = variables.get(found.group(1) or found.group(2))
        if values:
            out = [text.replace(found.group(0), value) for text in out for value in values][:EXPANSIONS + 1]
    expanded = []
    for text in out[:EXPANSIONS + 1]:
        expanded += [text] + [each for each in braces(text) if each != text] if BRACE.search(text) else [text]
    if strict and len(expanded) > EXPANSIONS:
        raise Refuse(word + " expands to more paths than the guard reads")
    return expanded[:EXPANSIONS]


def braces(word, depth=0):
    """A word's brace lists ({a,b}) and ranges ({1..3}, {a..c}, {1..9..2}) expanded as the shell would. One the guard
    cannot expand comes back with a $ in it, so it reads as a path not written out."""
    found = BRACE.search(word)
    if not found or depth > 8:
        return [word]
    head, body, tail = word[:found.start()], found.group(1), word[found.end():]
    span = re.fullmatch(r"(-?\d+|[A-Za-z])\.\.(-?\d+|[A-Za-z])(?:\.\.(-?\d+))?", body)
    if span:
        first, last, by = span.groups()
        numbers = first.lstrip("-").isdigit()
        if numbers != last.lstrip("-").isdigit() or by == "0":
            return [word.replace("{", "${", 1)]
        low, high = (int(first), int(last)) if numbers else (ord(first), ord(last))
        step = abs(int(by or 1)) * (1 if high >= low else -1)
        items = [str(n) if numbers else chr(n) for n in range(low, high + step, step)[:EXPANSIONS + 1]]
    elif "," in body and "{" not in body:
        items = body.split(",")
    else:
        return [word.replace("{", "${", 1)] if "," in body or ".." in body else [word]
    # One more than the guard reads is enough for a caller to know it stopped short.
    return [each for item in items for each in braces(head + item + tail, depth + 1)][:EXPANSIONS + 1]


def removing(what, args, state, fed, feed, globs=True):
    """Refuse a removing command when its own words, or the words that feed it its paths, reach a protected folder."""
    if state["inside"]:
        raise Refuse(what + " would run inside a data, artists or outputs folder")
    unread = False
    for arg in args:
        for text in expand(arg, state["vars"], strict=True):
            if reaches(text, state["cwd"]) if globs else named(text):
                raise Refuse(what + " names " + text)
            unread = unread or "$" in text
    for word in feed if fed else []:
        for text in expand(word, state["vars"]):
            if named(text):
                raise Refuse(what + " is fed its paths by a command that names " + text)
    if not unread:
        return
    # A path in a variable, a substitution or a loop the guard cannot follow: the crude rule, a protected path
    # anywhere on the line, and any find on the line is taken as where the path comes from.
    if crude_path(state["text"]):
        raise Refuse(what + " takes a path that is not written out, and the line holds a data/, artists/ or "
                     "outputs/ path")
    # Here only a path counts (a word with a slash), its names as the folders are written (not DATA, nor the system's
    # /System/Volumes/Data), and never a web address: the evidence is weaker than a removal's own words.
    for word in state.get("words", ()):
        for text in expand(word, state["vars"]):
            if "/" in native(text) and "://" not in text and (named(text, fold=False) or GLOB.search(text) and reaches(text, state["cwd"])):
                raise Refuse(what + " takes a path that is not written out, and the line names " + word)
    for args, folders, line in state.get("finds", ()):
        for start in find_starts(args):
            if named(start):
                raise Refuse(what + " takes a path that is not written out, and a find on the line starts at " + start)
        # The find runs in a folder its own line's cd may have taken it to; where that cannot be followed, the old
        # rule for that line.
        if folders is None:
            if CRUDE_VERB.search(line) and crude_path(line):
                raise Refuse(what + " takes a path that is not written out, from a find in a folder the guard cannot "
                             "follow, on a line that holds a data/, artists/ or outputs/ path")
            continue
        for where in folders:
            too_wide("find feeding " + what, find_starts(args), dict(state, cwd=where), None, find_narrowed(args))


def change_folder(args, state):
    """Follow a cd: its target is its first word that is neither an option nor a redirect."""
    targets, skip = [], False
    for arg in args:
        redirect = REDIRECT.fullmatch(arg)
        if redirect or skip:
            skip = bool(redirect) and not redirect.group(1)
        elif arg == "-" or not arg.startswith("-"):
            targets.append(arg)
    reached = expand(targets[0], state["vars"]) if targets else ["~"]
    target = reached[0]
    if GLOB.search(target) and len(reached) == 1:
        # A glob is matched against what is there, for the contract rule; the shell's own folder is then unknown.
        state["cwds"] = [each for each in step_into(state["cwd"], target) if each] or None
        state["cwd"] = None
        return
    # A protected name counts in any value the target may take, even where the rest of it cannot be followed.
    if any(named(text) for text in reached):
        state["inside"] = True
    if "$" in target or target == "-" or len(reached) > 1:
        # Each folder a loop's cd may reach, for the contract rule: the shell's own folder is then unknown.
        state["cwds"] = [each for text in reached for each in step_into(state["cwd"], text) if each] or None
        state["cwd"] = None
        return
    state["cwds"] = None
    target = native(os.path.expanduser(target))
    if os.path.isabs(target) and not named(target):
        state["inside"] = False
    if os.path.isabs(target) or state["cwd"] is not None:
        state["cwd"] = os.path.normpath(os.path.join(state["cwd"] or "/", target))


def git_folders(before, state):
    """The folders a git command runs in: the shell's (or each a loop's cd may reach), then each -C on it; None where
    the guard cannot follow one."""
    folders, j = [state["cwd"]] if state["cwd"] is not None else (state.get("cwds") or [None]), 0
    while j < len(before):
        if before[j] == "-C" and j + 1 < len(before):
            values = expand(before[j + 1], state["vars"])
            folders = [each for folder in folders for value in values for each in step_into(folder, value)]
            folders = folders[:EXPANSIONS]
        j += 2 if before[j] in GIT_VALUE_OPTIONS else 1
    return folders


def step_into(folder, value):
    """The folders `value` names from `folder`: a glob is matched against what is there; None where it cannot be."""
    value = native(os.path.expanduser(value))
    if "$" in value:
        return [None]
    full = os.path.normpath(value if os.path.isabs(value) else os.path.join(folder, value)) if (
        os.path.isabs(value) or folder is not None) else None
    if full is None:
        return [None]
    if GLOB.search(value):
        import glob  # noqa: PLC0415
        return sorted(glob.glob(full))[:GLOB_FOLDERS] or [full]
    return [full]


def contract_move(before, rest, state):
    """Refuse a git command that would move the shared contract checkout off the tag the rooms pin: a pull, merge,
    commit, reset, rebase, or a switch or checkout to anything but that tag. Its tabs, under .claude/worktrees, are
    their own."""
    contract = state.get("contract")
    if not contract or not rest or rest[0] not in CONTRACT_MOVERS:
        return
    target = [arg for arg in rest[1:] if arg not in TAG_OPTIONS]
    if rest[0] in ("switch", "checkout") and len(target) == 1:
        tag = re.sub(r"^(?:refs/)?tags/", "", target[0])
        pinned = tag == "v" + contract["pin"] if contract["pin"] else bool(re.fullmatch(r"v\d+\.\d+\.\d+", tag))
        if pinned:
            return
    for folder in git_folders(before, state):
        if folder is None:
            continue
        for full in {folder, os.path.realpath(folder)}:
            for home in contract["homes"]:
                if (os.path.normcase(full) == os.path.normcase(home) or under(full, home)) and not under(
                        full, os.path.join(home, ".claude", "worktrees")):
                    raise ContractRefuse(
                        "git " + rest[0] + " would move the shared contract checkout " + home + ", which stays on "
                        + ("the tag the rooms pin, v" + contract["pin"] if contract["pin"] else "a release tag")
                        + "; work on the contract in a worktree of its own, under its .claude/worktrees/")


def git(args, state, fed, feed):
    i, before = 0, []
    while i < len(args) and args[i].startswith("-"):
        step = 2 if args[i] in GIT_VALUE_OPTIONS else 1
        before += args[i:i + step]
        i += step
    contract_move(before, args[i:], state)
    if args[i:i + 1] != ["clean"]:
        return
    rest = args[i + 1:]
    flags = rest[:rest.index("--")] if "--" in rest else rest
    if any(re.match(r"-[^-]", flag) and re.search(r"[xX]", flag) for flag in flags):
        raise Refuse("git clean with -x or -X removes every ignored folder")
    removing("git clean", before + rest, state, fed, feed)


def find_targets(args):
    """Where a find looks: its starting points, and the patterns it neither negates nor prunes."""
    targets, i = [], 0
    while i < len(args) and args[i] not in ("(", "!") and not re.match(r"-..", args[i]):
        if not args[i].startswith("-"):
            targets.append(args[i])
        i += 1
    for j in range(i, len(args) - 1):
        negated = j > 0 and args[j - 1] in ("-not", "!")
        if args[j] in FIND_PATTERNS and not negated and args[j + 2:j + 3] != ["-prune"]:
            targets.append(args[j + 1])
    return targets


def find_starts(args):
    """The folders a find starts from: its words before the first test or option, else the folder it runs in."""
    starts = []
    for arg in args:
        if arg in ("(", "!") or re.match(r"-..", arg):
            break
        if not arg.startswith("-"):
            starts.append(arg)
    return starts or ["."]


def find_depth_first(args):
    """True when a find works depth first (-delete implies it), where -prune does nothing."""
    return any(arg in ("-delete", "-depth", "-d") for arg in args)


def find_narrowed(args):
    """True when a find picks what it acts on by name or path: a test neither negated nor a prune's own."""
    return any(arg in FIND_PATTERNS and not (j > 0 and args[j - 1] in ("-not", "!"))
               and args[j + 2:j + 3] != ["-prune"] for j, arg in enumerate(args))


def find_leaves_out(args, start, held):
    """True when a find prunes the protected folder `held` under start. Only a prune whose pattern matches the path
    find prints for that folder counts; a negation is not credited, since the guard cannot verify what it spares,
    and a prune does nothing under depth-first order."""
    import fnmatch
    if find_depth_first(args):
        return False
    # The path as find prints it: the start as written, so a trailing slash gives a double one.
    printed = "/" + held if start == "/" else start + "/" + held
    for j in range(len(args) - 1):
        test, pattern = args[j], args[j + 1]
        if test not in FIND_PATTERNS or test == "-regex" or args[j + 2:j + 3] != ["-prune"]:
            continue
        fold = str.lower if test.startswith("-i") else str
        name = held if test in ("-name", "-iname") else printed
        if fnmatch.fnmatchcase(fold(name), fold(pattern)):
            return True
    return False


def runs_remover(words):
    """True when a command line, through any wrappers before it, is a removing command."""
    cmd = bare(words)
    while cmd and os.path.basename(cmd[0]) in WRAPPERS:
        i = recognised(cmd[1:])
        if i is None:
            return False
        cmd = cmd[1 + i:]
    return bool(cmd) and os.path.basename(cmd[0]) in REMOVERS


def rsync_leaves_out(args, held):
    """True when an rsync excludes the protected folder `held` at the top of what it copies into. With
    --delete-excluded what is excluded is removed, so nothing is left out."""
    import fnmatch
    if any(arg.startswith("--delete-excluded") for arg in args):
        return False
    for i, arg in enumerate(args):
        pattern = None
        if arg.startswith("--exclude="):
            pattern = arg.split("=", 1)[1]
        elif arg == "--exclude" and i + 1 < len(args):
            pattern = args[i + 1]
        elif arg in ("-f", "--filter") and i + 1 < len(args) and args[i + 1][:2] in ("- ", "-/"):
            pattern = args[i + 1][2:]
        if pattern is not None and fnmatch.fnmatchcase(held, re.sub(r"/\**$", "", pattern.strip()).lstrip("/")):
            return True
    return False


def too_wide(what, targets, state, leaves_out=None, root_ok=False):
    """Refuse a removal whose target is a repository's root, or a folder that directly holds a protected folder that
    exists, unless `leaves_out(target, name)` says the command leaves that folder out (and `root_ok` the root)."""
    import glob
    for target in targets:
        for text in expand(target, state["vars"], strict=True):
            path = native(os.path.expanduser(text))
            if state["cwd"] is not None:
                path = re.sub(r"\$\{?PWD\}?(?![\w])", lambda found: state["cwd"], path)
            if "$" in path or (state["cwd"] is None and not os.path.isabs(path)):
                continue
            full = os.path.normpath(os.path.join(state["cwd"] or "/", path))
            # A glob is judged by every folder it expands to now; more than the guard reads is refused unread.
            pattern = path if os.path.isabs(path) else os.path.join(glob.escape(state["cwd"]), path)
            folders = [full]
            if GLOB.search(path):
                folders = sorted(each for each in glob.glob(pattern) if os.path.isdir(each))
            if len(folders) > GLOB_FOLDERS:
                raise Refuse(what + " takes " + text + ", which expands to more folders than the guard reads")
            for each in folders:
                if not os.path.isdir(each):
                    continue
                for held in PROTECTED:
                    if os.path.isdir(os.path.join(each, held)) and not (leaves_out and leaves_out(text, held)):
                        raise Refuse(what + " reaches " + text + ", which holds a " + held + "/ folder not left out")
                if os.path.exists(os.path.join(each, ".git")) and not root_ok:
                    raise Refuse(what + " would remove from " + text + ", a repository's root")


def positional(args, value_options):
    """The words of a command that are neither options nor the values of the options named."""
    return [arg for i, arg in enumerate(args)
            if not arg.startswith("-") and not (i and args[i - 1] in value_options)]


def remote_command(args):
    i = 0
    while i < len(args) and args[i].startswith("-"):
        i += 2 if len(args[i]) == 2 and args[i][1] in SSH_VALUE_OPTIONS else 1
    return " ".join(args[i + 1:])


def shell(args, state, fed, feed, depth):
    """Judge the command line a shell is handed: after -c, as a here-string, or down a pipe."""
    for i, arg in enumerate(args):
        if re.match(r"-[A-Za-z]*c[A-Za-z]*$", arg):
            return judge(" ".join(args[i + 1:i + 2]), state, depth + 1, fed, feed)
        if arg.startswith("<<<"):
            return judge(arg[3:] or " ".join(args[i + 1:i + 2]), state, depth + 1, fed, feed)
    if all(arg.startswith("-") for arg in args):
        # Nothing names a script, so the shell reads one from the pipe: a word upstream may be that script.
        for word in feed:
            if re.search(r"\s", word):
                judge(word, dict(state), depth + 1)


def bare(words, variables=None):
    """A simple command without its leading redirects, keywords and assignments; the assignments are recorded."""
    cmd = list(words)
    while cmd:
        redirect = REDIRECT.fullmatch(cmd[0])
        if redirect:
            cmd = cmd[1:] if redirect.group(1) else cmd[2:]
        elif cmd[0] == "function":
            cmd = cmd[2:]
        elif ASSIGNMENT.match(cmd[0]):
            if variables is not None:
                name, value = cmd[0].split("=", 1)
                variables[name.rstrip("+")] = expand(value, variables)
            cmd = cmd[1:]
        elif cmd[0] in KEYWORDS:
            cmd = cmd[1:]
        else:
            break
    return cmd


def recognised(args):
    """Index of the first word a wrapper's command can be: one the guard parses or takes as harmless. Else None."""
    for i, arg in enumerate(args):
        if os.path.basename(arg) in KNOWN + HARMLESS or re.fullmatch(INTERPRETER, os.path.basename(arg)):
            return i
    return None


def only_text(words):
    """True when a command never runs what a pipe hands it."""
    cmd = bare(words)
    if cmd and os.path.basename(cmd[0]) in WRAPPERS:
        i = recognised(cmd[1:])
        return i is not None and only_text(cmd[1 + i:])
    return not cmd or os.path.basename(cmd[0]) in READERS


def unmodelled(name, words, state, fed, feed, depth, quiet):
    """A command the guard does not model may run what it is handed: the crude rule for its own words, then its
    first word the guard knows is judged as its command. Its own options are not modelled."""
    handed = " ".join(words)
    if crude_path(handed) and (HANDED_VERB.search(handed) or CODE_REMOVE.search(handed)):
        raise Refuse(name + " is not a command the guard reads, and its words hold a removing command and a "
                     "data/, artists/ or outputs/ path")
    i = recognised(words[1:])
    if i is not None:
        command(words[1 + i:], state, fed, feed, depth, quiet)


def command(words, state, fed, feed, depth, quiet=True, bodies=0):
    """Judge one simple command, given as its words; `feed` is the words of the commands piped into it. The removing
    words it cannot run are placed: its own when it only reads them, and with `quiet` (nothing downstream runs
    what it prints) the ones in the text it is handed (`bodies`)."""
    cmd, tally = bare(words, state["vars"]), state["tally"]
    if not cmd:
        return
    name, args, own = os.path.basename(cmd[0]), cmd[1:], occurrences(" ".join(cmd))
    if "$" in name:
        # A command held in a variable: each value the line gives it is judged as the command line it makes. One
        # the guard cannot follow may be anything, text printed on this line included, so nothing said is placed.
        runs = [text for text in expand(cmd[0], state["vars"]) if text != cmd[0]]
        for text in runs:
            aside = dict(state, tally={"placed": 0, "void": False})
            judge(" ".join([text] + [shlex.quote(arg) for arg in args]), aside, depth + 1, fed, feed)
            tally["void"] = tally["void"] or aside["tally"]["void"]
        if not runs or any("$" in os.path.basename((text.split() or ["$"])[0]) for text in runs):
            tally["void"] = True
        unmodelled(name, cmd, state, fed, feed, depth, quiet)
    elif name == "for" and args[1:2] == ["in"]:
        state["vars"][args[0]] = [text for word in args[2:] for text in expand(word, state["vars"])][:64]
        tally["placed"] += own
    elif name in ("cd", "pushd"):
        change_folder(args, state)
        tally["placed"] += own
    elif name in WRAPPERS:
        i = recognised(args)
        if name == "command" and args[:1] in (["-v"], ["-V"]):
            tally["placed"] += own
        elif i is None:
            unmodelled(name, cmd, state, fed, feed, depth, quiet)
        else:
            tally["placed"] += occurrences(" ".join(cmd[:1 + i]))
            command(args[i:], state, fed or name == "xargs", feed, depth, quiet, bodies)
    elif name in SHELLS:
        shell(args, state, fed, feed, depth)
    elif name == "eval":
        judge(" ".join(args), state, depth + 1, fed, feed)
    elif name == "trap":
        judge(" ".join([arg for arg in args if not arg.startswith("-")][:1]), dict(state), depth + 1)
    elif name == "ssh":
        judge(remote_command(args), dict(state, cwd=None, inside=False), depth + 1)
    elif re.fullmatch(INTERPRETER, name):
        # With no script named, the interpreter reads its code from the pipe.
        code = args + (list(feed) if all(arg.startswith("-") for arg in args) else [])
        if any(code_removes(text) for text in code):
            raise Refuse("the code given to " + name + " holds a removing call and a data/, artists/ or outputs/ path")
    elif name == "git":
        git(args, state, fed, feed)
        tally["placed"] += own + bodies
    elif name in REMOVERS:
        removing(name, args, state, fed, feed)
        too_wide(name, [arg for arg in args if not arg.startswith("-")], state)
        finds = [i for i, word in enumerate(feed) if os.path.basename(word) in FINDERS]
        if fed and finds:
            # Names piped in from a find: its start is the target. Its prunes are not credited: the guard cannot see
            # what the find prints into the pipe.
            upstream = list(feed[finds[-1] + 1:])
            too_wide("find | " + name, find_starts(upstream), state, None, find_narrowed(upstream))
        tally["placed"] += own
    elif name in FINDERS:
        removes = "-delete" in args
        if removes:
            removing("find -delete", find_targets(args), state, fed, feed, globs=False)
        for i, arg in enumerate(args):
            if arg in ("-exec", "-execdir", "-ok", "-okdir"):
                run = args[i + 1:]
                end = min([run.index(stop) for stop in (";", "+") if stop in run] or [len(run)])
                removes = removes or runs_remover(run[:end])
                # The command find runs is fed its paths by find, and places its own words.
                own -= occurrences(" ".join(run[:end]))
                command(run[:end], state, True, find_targets(args[:i]), depth)
        if removes:
            too_wide("find", find_starts(args), state, lambda start, held: find_leaves_out(args, start, held),
                     find_narrowed(args))
        tally["placed"] += own
    elif name == "rsync":
        if any(arg.startswith("--del") for arg in args):
            removing("rsync --delete", positional(args, RSYNC_VALUE_OPTIONS), state, fed, feed)
            ends = positional(args, RSYNC_VALUE_OPTIONS)[1:][-1:]
            too_wide("rsync --delete", ends, state, lambda end, held: rsync_leaves_out(args, held))
        tally["placed"] += own
    elif name not in HARMLESS:
        unmodelled(name, cmd, state, fed, feed, depth, quiet)
    elif quiet:
        tally["placed"] += own + bodies


def judge(cmd, state, depth, fed=False, feed=()):
    """Raise Refuse when a command line removes artist material; ValueError when it cannot be read as shell."""
    if depth > 8:
        raise Refuse("the command is nested too deep to read")
    pieces, nested, _ = scan(cmd)
    lines = [(shlex.split(text), piped, comments, bodies) for text, piped, comments, bodies in pieces]
    # The words and finds of this line, nested ones included, are where a removal's unwritten path may come from.
    words, finds = line_parts(cmd, depth, ["."])
    # A find's folders are relative to where this line starts, before any cd on it moves the guard's own.
    start = state["cwd"]
    finds = [(args, None if folders is None or not start else
              [os.path.normpath(os.path.join(start, folder)) for folder in folders], line)
             for args, folders, line in finds]
    saved = state.get("words", []), state.get("finds", [])
    state["words"], state["finds"] = list(saved[0]) + words, list(saved[1]) + finds
    try:
        judge_pieces(lines, nested, state, depth, fed, feed)
    finally:
        state["words"], state["finds"] = saved


def judge_pieces(lines, nested, state, depth, fed, feed):
    """Judge a command line's simple commands in order, then the command lines nested in it."""
    for i, (words, piped, _, _) in enumerate(lines):
        # What a loop or a group printed is piped into something that may run it: nothing said in it is placed.
        if piped and not only_text(words) and (not lines[i - 1][0] or lines[i - 1][0][0] in CLOSERS):
            state["tally"]["void"] = True
    upstream = list(feed)
    for i, (words, piped, comments, bodies) in enumerate(lines):
        if not piped:
            upstream = list(feed)
        state["tally"]["placed"] += comments
        rest = i + 1
        while rest < len(lines) and lines[rest][1] and only_text(lines[rest][0]):
            rest += 1
        quiet = rest == len(lines) or not lines[rest][1]
        command(words, state, fed, upstream, depth, quiet, bodies)
        upstream += words
    for inner in nested:
        judge(inner, dict(state), depth + 1)


def moved(folders, args):
    """The folders a line may be in after a cd: those it may have been in (a cd can fail, sit in a subshell or a
    branch not taken) and each moved to the cd's target; None when a target cannot be followed."""
    targets = [arg for arg in args if arg == "-" or not arg.startswith("-") and not REDIRECT.fullmatch(arg)]
    target = native(os.path.expanduser(targets[0])) if targets else os.path.expanduser("~")
    if folders is None or "$" in target or target.startswith(("-", "~")):
        return None
    more = folders + [os.path.normpath(os.path.join(folder, target)) for folder in folders]
    more = list(dict.fromkeys(more))
    return more if len(more) <= 16 else None


def line_parts(cmd, depth, folders):
    """Every word of a command line, nested command lines included, and each find in it as (its arguments, the
    folders it may run in, relative to where the line starts, or None, the line it is on). A nested line that cannot
    be read is left out, never the whole line."""
    if depth > 8:
        raise Refuse("the command is nested too deep to read")
    pieces, nested, _ = scan(cmd)
    words, finds = [], []
    for text, _, _, _ in pieces:
        split = shlex.split(text)
        words += split
        run = bare(split)
        while run and os.path.basename(run[0]) in WRAPPERS:
            i = recognised(run[1:])
            run = run[1 + i:] if i is not None else []
        if run and os.path.basename(run[0]) in ("cd", "pushd"):
            folders = moved(folders, run[1:])
        elif run and os.path.basename(run[0]) == "popd":
            folders = None
        elif run and os.path.basename(run[0]) in FINDERS:
            finds.append((run[1:], folders, cmd))
    # Every folder this line may have been in at any point, since a cd only adds to them.
    for inner in nested:
        try:
            more_words, more_finds = line_parts(inner, depth + 1, folders)
        except (ValueError, IndexError):
            continue
        words += more_words
        finds += more_finds
    return words, finds


def judge_bash(cmd, cwd, bases, contract=None):
    cwd = native(cwd)
    try:
        inside = any(protected_under(os.path.join(full, "x"), bases) for full in {cwd, os.path.realpath(cwd)})
        tally = {"placed": 0, "void": False}
        judge(cmd, {"cwd": cwd, "inside": bool(inside), "vars": {}, "text": cmd, "tally": tally, "words": [],
                    "finds": [], "contract": contract}, 0)
        # The floor: a removing word the guard could not place, on a line that holds a protected path.
        if code_path(cmd) and occurrences(cmd) > (0 if tally["void"] else tally["placed"]):
            raise Refuse("the line holds a removing word the guard cannot place, and a data/, artists/ or outputs/ "
                         "path")
    except RecursionError:
        raise Refuse("the command is nested too deep to read")
    except ContractRefuse:
        raise
    except Refuse as refusal:
        raise Refuse(str(refusal) + "; artist material is never removed from a session")
    except Exception:
        # Not readable as shell: the crude rule, a removing word and a protected path anywhere in the text.
        if CRUDE_VERB.search(cmd) and crude_path(cmd):
            raise Refuse("the command could not be read, and it holds a removing command and a data/, artists/ or "
                         "outputs/ path; artist material is never removed from a session")


def guarded(root, repos):
    """The folders whose protected folders an edit may not reach: those named under the root, or the root itself,
    and the same under its main checkout when the root is a worktree. Only those that are there count."""
    tops = [root] + [main for main in [main_checkout(root)] if main]
    homes = [home for top in tops for home in ([os.path.join(top, repo) for repo in repos] or [top])
             if os.path.isdir(home)]
    return sorted(set(homes) | {os.path.realpath(home) for home in homes})


def contract_place(root, contract, pin):
    """The shared contract checkout `contract` (a path from the root, or from its main checkout when the root is a
    worktree) and the version the rooms pin, read from `pin` beside it; None when there is none."""
    if not contract:
        return None
    tops = [root] + [main for main in [main_checkout(root)] if main]
    homes = sorted({os.path.normpath(os.path.join(top, native(contract))) for top in tops
                    if os.path.isdir(os.path.join(top, native(contract), ".git"))})
    if not homes:
        return None
    version = None
    for top in tops if pin else ():
        try:
            with open(os.path.join(top, native(pin)), encoding="utf-8") as source:
                found = re.search(r'^CONTRACT_VERSION\s*=\s*"([^"]+)"', source.read(), re.M)
        except OSError:
            continue
        if found:
            version = found.group(1)
            break
    return {"homes": homes + [os.path.realpath(home) for home in homes], "pin": version}


def verdict(call, root, repos=(), siblings_read_only=False, contract=None, pin=None):
    """Why a tool call (the hook's JSON, parsed) is refused, or None. No `repos`: the root is the repository."""
    root = os.path.abspath(native(root))
    try:
        tool, args = call.get("tool_name", ""), call.get("tool_input") or {}
        cwd = call.get("cwd") or root
        if tool == "Bash":
            target = args.get("command", "")
        else:
            target = args.get("file_path") or args.get("notebook_path") or ""
        if not isinstance(target, str) or not isinstance(cwd, str):
            raise ValueError("not text")
    except Exception:
        return "the tool call could not be read"
    try:
        bases = guarded(root, repos)
        if tool == "Bash":
            judge_bash(target, cwd, bases, contract_place(root, contract, pin))
        elif target:
            # With none of them there, the edit rule would guard nothing, so nothing is let through unjudged.
            if not bases:
                raise Refuse("none of the folders the guard keeps is under " + root + ", so an edit cannot be judged")
            judge_edit(target, cwd, bases)
            if siblings_read_only:
                judge_sibling(target, cwd, root)
    except Refuse as refusal:
        return str(refusal)
    except Exception:
        return "the path could not be read"
    return None


# Whichever of the verdict and the deadline comes first is the only answer given.
ANSWER = threading.Lock()
ANSWERED = []


def late():
    with ANSWER:
        if ANSWERED:
            return
        print("refused: the guard did not finish judging the call within %g seconds" % LIMIT_SECONDS, file=sys.stderr)
        sys.stderr.flush()
        os._exit(2)


def main():
    timer = threading.Timer(LIMIT_SECONDS, late)
    timer.daemon = True
    timer.start()
    why = "the guard stopped before it judged the call"
    try:
        try:
            call = json.load(sys.stdin)
        except Exception:
            call = None
        repos = [arg for arg in sys.argv[2:] if not arg.startswith("--")]
        flags = dict(arg[2:].split("=", 1) for arg in sys.argv[2:] if arg.startswith("--") and "=" in arg)
        why = verdict(call, sys.argv[1], repos, "--siblings-read-only" in sys.argv[2:], flags.get("contract"),
                      flags.get("pin"))
    finally:
        with ANSWER:
            ANSWERED.append(True)
        timer.cancel()
    if why:
        print("refused: " + why, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
