#!/usr/bin/env bash
# Runs this repository's gates: those a change touches (--changed), named ones or all, or the quick check a Stop runs
# (--quick, which --hook answers with): only the test files for what changed since its last run that was not red.
# The same file in every Khaos repository; scripts/gate.conf.sh holds what is this repository's own and names this
# file's blob as GATE_CORE.

# The Stop's answer from a check's output in $2: $1 is 1 when it is red, which blocks once; $3 is the hook's input.
hook_answer() {
  local py=${VENV:-.venv/bin}/python
  [ -x "$py" ] || py=$(command -v python3 || command -v python) || return 0
  "$py" -I -S -c '
import json, sys
red, path = sys.argv[1] == "1", sys.argv[2]
try:
    active = bool(json.loads(sys.argv[3] or "{}").get("stop_hook_active"))
except ValueError:
    active = False
text = open(path, encoding="utf-8", errors="replace").read().strip()
if not text:
    sys.exit(0)
lines = text.splitlines()
summary = "; ".join(l for l in lines if l.startswith(("== ", "PASS ", "FAIL ", "SKIP ", "DRIFT ", "TIER ", "LEFT ")))
if red and not active:
    print(json.dumps({"decision": "block", "systemMessage": summary,
                      "reason": "A gate is red. Fix it before stopping:\n" + "\n".join(lines[-150:])}))
elif red:
    print(json.dumps({"systemMessage": "Still red after a fix attempt; not blocking again. " + summary}))
else:
    print(json.dumps({"systemMessage": summary}))
' "$1" "$2" "$3"
}
# Sourced with GATE_LIB=1, the file gives only hook_answer.
if [ -n "${GATE_LIB:-}" ]; then return 0 2> /dev/null || :; fi

SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.." || exit 2
VENV=.venv/bin
[ -d "$VENV" ] || VENV=.venv/Scripts

# What scripts/gate.conf.sh may set, with the default each has when it does not.
# shellcheck disable=SC2034
{
  ALL_GATES=          # the gates `all` runs
  OTHER_GATES=        # the gates that run only by name
  SUITE_GATE=         # the gate that runs every test file: the first of ALL_GATES unless set
  TEST_ENV=           # the environment every pytest here starts with, as `NAME=value ...`
  SRC_ON_PATH=1       # every gate gets this checkout's src/ as PYTHONPATH; empty when TEST_ENV sets it
  PINS_EXPECTED=      # 1 when a repository beside this one holds pins on it, so finding none is said
  NO_TEST_OK=         # exact paths under src/ and scripts/ that no test can name yet; the list only shrinks
  NO_TEST_OK_GLOBS=   # globs kept from before NO_TEST_OK took exact paths; they only shrink
  SIBLING_PINS=       # the tests here that read another repository, read as text by pins_declared
  GATE_CORE=          # the git blob of this file, which this repository's suite holds it to
  FULL_PATHS=         # globs whose change is full tier here, besides CORE_FULL_PATHS; a conf only adds to them
  XDIST_GATES=        # the gates whose pytest command ends where `-n <workers>` may follow (suite_workers)
}
# A conf's gate commands and its changed-path mapping; plan_from turns the mapping's lines into PLAN.
gate_cmd() { return 1; }
gates_for() { cat > /dev/null; }
plan_from() {
  PLAN=$(tr '\n' ' ')
  PLAN=${PLAN% }
}
if [ ! -f scripts/gate.conf.sh ]; then
  echo "scripts/gate.conf.sh is missing: it holds this repository's gates"
  exit 2
fi
# shellcheck source=/dev/null
. scripts/gate.conf.sh
[ -n "$SUITE_GATE" ] || SUITE_GATE=${ALL_GATES%% *}
# Every gate reads this checkout's code: a worktree shares a venv whose editable install is the main checkout's.
if [ -n "$SRC_ON_PATH" ]; then export PYTHONPATH="$PWD/src"; fi
GITDIR=$(git rev-parse --git-common-dir) || exit 2
# The repository's lock: every run on the venv the main checkout's runs use. A worktree on its own venv takes its own
# (choose_lock).
LOCK="$GITDIR/khaos-gate.lock"
LOCK_WORDS="this repository's lock"
GREEN="$GITDIR/khaos-gate.green"
# Per worktree: each checkout remembers its own last quick run, and the test files a quick run had to skip.
WORKTREE_GITDIR=$(git rev-parse --absolute-git-dir) || exit 2
# A linked worktree, not the main checkout: their git folders differ once links are resolved.
IS_WORKTREE=""
[ "$(cd "$GITDIR" && pwd -P)" = "$(cd "$WORKTREE_GITDIR" && pwd -P)" ] || IS_WORKTREE=1
# The tier the work in this worktree was declared at, when it was made; a run raises it from the change, never lowers it.
TIER_FILE="$WORKTREE_GITDIR/khaos-tier"
# Changed paths that make a change full tier in every repository: pins and locks, CI, the gate, the installers.
CORE_FULL_PATHS="pyproject.toml uv.lock */contract.py contract.py .github/* scripts/gate.sh scripts/gate.conf.sh
  scripts/install* scripts/sync-gpu.sh Commands/*"
# An added line that removes, moves or renames a file, as tests/confine.py and the guard count them; it leans towards
# raising, since a false raise costs one more gate run. Only product code counts: a test file removing what it made
# is not a removal (TEST_FILES_RE).
REMOVAL_RE='os\.(remove|unlink|rmdir|removedirs|rename|renames|replace|truncate)\(|shutil\.(rmtree|move)\(|\.(unlink|rmdir|rmtree)\(|\.(rename|replace)\((Path|os\.|[A-Za-z_]*(path|dir|dst|dest|target|new)[A-Za-z_]*)|(^|[;&|[:space:](`"'"'"'])(rm|rmdir|truncate)[[:space:]]|-delete([[:space:]]|$)|git[[:space:]]+(-C[[:space:]]+[^[:space:]]+[[:space:]]+)?(clean|branch[[:space:]]+-[dD]|tag[[:space:]]+-d|worktree[[:space:]]+remove|push[[:space:]].*(--delete|[[:space:]]:))|Remove-Item|rmSync|unlinkSync|rmdirSync|fs\.(rm|unlink|rmdir)\(|["'"'"'](rm|rmdir)["'"'"'][[:space:]]*,'
TEST_FILES_RE='(^|/)tests?/|(^|/)(test_[^/]*|[^/]*_test\.py|[^/]*_selftest\.py|conftest\.py|[^/]*_cases\.(py|json))$'
# Cleared at exit: the lock this run took and the temp folder it made.
HELD_LOCK=""
RUN_TMP=""
cleanup() {
  [ -z "$HELD_LOCK" ] || rm -rf "${HELD_LOCK:?}"
  [ -z "$RUN_TMP" ] || rm -rf "${RUN_TMP:?}"
}
trap cleanup EXIT
QUICK="$WORKTREE_GITDIR/khaos-gate.quick"
OWED="$QUICK.owed"
# The pins this branch turned red ("<holder> <test id>"), and those a run had to skip ("<holder> <why>"), one pair of
# files per branch: each later stop on it names them, and only a run of them settles them.
# A branch is named by its readable name and a hash of it, so a/b and a_b keep apart; a detached HEAD by its commit.
PINS_BRANCH=$(git symbolic-ref --short -q HEAD) || PINS_BRANCH="HEAD $(git rev-parse --short HEAD 2> /dev/null)"
PINS_RED="$QUICK.pins.$(printf '%s' "$PINS_BRANCH" | LC_ALL=C tr -c 'A-Za-z0-9._-' '_').$(printf '%s' "$PINS_BRANCH" | git hash-object --stdin | cut -c1-8)"
PINS_OWED="$PINS_RED.owed"
# A Stop waits at most this long; a change that names more test files waits for --changed before the PR.
QUICK_SECONDS=90
QUICK_MAX_FILES=25
QUICK_PYTEST="${TEST_ENV:+$TEST_ENV }$VENV/python -m pytest -q -p no:cacheprovider"

usage() {
  echo "usage: scripts/gate.sh [all | <gate>... | --changed | --plan | --quick | --hook | --unnamed | --stale | --tier-floor [RANGE]] [--budget SECONDS]"
  echo "all: $ALL_GATES"
  [ -z "$OTHER_GATES" ] || echo "by name only: $OTHER_GATES"
  echo "pins: the tests a repository beside this one holds on it, which --changed and --quick also run"
}

changed_paths() {
  local base
  base=$(git merge-base HEAD origin/main 2>/dev/null) || base=HEAD
  { git diff --name-only "$base" --; git ls-files --others --exclude-standard; } | sort -u
}

# Each changed file once, as "<blob> <path>" ("gone <path>" when deleted).
branch_files() {
  local p
  changed_paths | while IFS= read -r p; do
    if [ -f "$p" ]; then printf '%s %s\n' "$(git hash-object -- "$p")" "$p"; else printf 'gone %s\n' "$p"; fi
  done
}

# A helper's name, then every helper that imports it, at any depth: a change to one reaches tests through the others.
helper_closure() {
  local todo="$1" seen=" " h u
  while [ -n "$todo" ]; do
    # shellcheck disable=SC2086
    set -- $todo
    h=$1
    shift
    todo="$*"
    case "$seen" in *" $h "*) continue ;; esac
    seen="$seen$h "
    echo "$h"
    for u in $(git grep --untracked -l -w -F -e "helpers.$h" -- 'tests/helpers/*.py' 2> /dev/null); do
      u=${u##*/}
      todo="$todo ${u%.py}"
    done
  done
}

# Changed paths on stdin; on stdout, each once, the test files for them. A changed test file itself, and the files
# that import from it; under a changed conftest.py, every test file it reaches; for a doc, the test files that name it
# or its folder, and the repository's test_docs_current files; for any other file, the test files that name it by its
# file name, its module name, a script's name given to a loader, or its dotted path under src/, also as
# `from <package> import (... <name> ...)`; a shared helper under tests/helpers/ by its package path (helpers.<name>),
# through every helper that imports it.
quick_tests() {
  local p base mod item parent name f h
  local -a pats=() parents=() calls=()
  {
    while IFS= read -r p; do
      base=${p##*/}
      case "$p" in
        ''|*/|archive/*|reports/*|docs/research/*) continue ;;
        tests/helpers/*.py)
          for h in $(helper_closure "${base%.py}"); do pats+=(-e "helpers.$h"); done
          continue ;;
        conftest.py|*/conftest.py)
          git ls-files -co --exclude-standard -- "${p%conftest.py}" 2> /dev/null
          continue ;;
        tests/*test_*.py)
          [ -f "$p" ] || continue
          echo "$p"
          pats+=(-e "from ${base%.py} import" -e "import ${base%.py}")
          continue ;;
        docs/*|*.md)
          pats+=(-e "$base" -e "$p")
          case "$p" in docs/*/*) pats+=(-e "${p%/*}") ;; esac
          git ls-files -co --exclude-standard -- 'tests/*test_docs_current*.py' 2> /dev/null
          continue ;;
      esac
      mod=""
      # A package's __init__.py is named by its file: its package name would select every importer of the package.
      case "$p" in */__init__.py) ;; src/*.py) mod=$(printf '%s' "${p#src/}" | sed -e 's#/#.#g' -e 's#\.py$##') ;; esac
      case "$base" in
        *.py) pats+=(-e "$base" -e "import ${base%.py}" -e "from ${base%.py}" ${mod:+-e "$mod"}) ;;
        *) pats+=(-e "$base") ;;
      esac
      case "$mod" in *.*) parents+=("${mod%.*} ${mod##*.}") ;; esac
      # A script is loaded by its name as a loader's one string (_load("bench"), _script("bench")); the bare word is
      # too common.
      case "$p" in
        scripts/*.py)
          calls+=(-e "load(\"${base%.py}\")" -e "load('${base%.py}')" -e "script(\"${base%.py}\")" -e "script('${base%.py}')") ;;
      esac
    done
    # One search for every pattern: a quick run's time goes to its tests.
    # A line that is only a comment names nothing.
    [ "${#pats[@]}" -eq 0 ] || git grep --untracked -w -F "${pats[@]}" -- 'tests/*.py' 2> /dev/null |
      grep -v -E '^[^:]+:[[:space:]]*#' | cut -d: -f1
    # Not as a word: the call's own name runs into its parenthesis.
    [ "${#calls[@]}" -eq 0 ] || git grep --untracked -F "${calls[@]}" -- 'tests/*.py' 2> /dev/null |
      grep -v -E '^[^:]+:[[:space:]]*#' | cut -d: -f1
    for item in ${parents[@]+"${parents[@]}"}; do
      parent=${item% *}
      name=${item#* }
      git grep --untracked -l -F "from $parent import" -- 'tests/*.py' 2> /dev/null | while IFS= read -r f; do
        grep -v -E '^[[:space:]]*#' "$f" | grep -q -w -F -- "$name" && echo "$f"
      done
    done
  } | grep -E '(^|/)test_[^/]*\.py$' | awk '!seen[$0]++'
}

# Changed paths on stdin; on stdout the Python files under src/ and scripts/ that no test file names, which a quick run
# cannot check, less those this repository's NO_TEST_OK globs say are known to have none.
unnamed_sources() {
  local p glob skip
  local -a globs=()
  read -r -d "" -a globs <<< "${NO_TEST_OK:-} ${NO_TEST_OK_GLOBS:-}" || true
  while IFS= read -r p; do
    case "$p" in src/*.py|scripts/*.py) [ -f "$p" ] || continue ;; *) continue ;; esac
    skip=0
    for glob in ${globs[@]+"${globs[@]}"}; do
      # shellcheck disable=SC2254
      case "$p" in $glob) skip=1 ;; esac
    done
    [ "$skip" -eq 0 ] && [ -z "$(printf '%s\n' "$p" | quick_tests)" ] && echo "$p"
  done
  return 0
}

# Paths on stdin; on stdout those the glob $1 matches that no test file names.
unnamed_under() {
  local p
  while IFS= read -r p; do
    # shellcheck disable=SC2254
    case "$p" in $1) [ -z "$(printf '%s\n' "$p" | quick_tests)" ] && echo "$p" ;; esac
  done
  return 0
}

# The venv's packages and the contract's file list: a venv another checkout moved is not the one that ran green.
venv_packages() {
  local site
  for site in .venv/lib/python*/site-packages .venv/Lib/site-packages; do
    [ -d "$site" ] || continue
    # One order whatever the locale, so the key does not move with the shell's sorting.
    (cd "$site" && { LC_ALL=C ls -d -- *.dist-info; cat -- khaos_attribution-*.dist-info/RECORD; }) 2> /dev/null
  done
}

# One line when the venv's contract is not this checkout's pin: its tests then fail for the venv, not the change.
contract_note() {
  local file pin="" have
  for file in src/common/contract.py src/listening_space/contract.py; do
    [ -f "$file" ] && pin=$(sed -n 's/^CONTRACT_VERSION = "\(.*\)"$/\1/p' "$file") && break
  done
  have=$(venv_packages | sed -n 's/^khaos_attribution-\(.*\)\.dist-info$/\1/p' | tr '\n' ' ')
  have=${have% }
  if [ -n "$pin" ] && [ -n "$have" ] && [ "$have" != "$pin" ]; then
    case " $have " in
      *" $pin "*) echo "NOTE contract: the venv holds more than one khaos_attribution ($have), $file pins $pin; re-run the installer (never uv sync)" ;;
      *) echo "NOTE contract: the venv holds khaos_attribution $have, $file pins $pin; re-run the installer (never uv sync)" ;;
    esac
  fi
}

state_key() {
  {
    echo "$*"
    git rev-parse HEAD
    git diff HEAD --
    git ls-files --others --exclude-standard | while IFS= read -r f; do git hash-object -- "$f"; done
    venv_packages
  } 2> /dev/null | git hash-object --stdin
}

take_lock() {
  if ! mkdir "$LOCK" 2> /dev/null; then
    local pid made
    pid=$(cat "$LOCK/pid" 2> /dev/null)
    if [ -n "$pid" ]; then
      kill -0 "$pid" 2> /dev/null && return 1
    else
      # A taker writes its pid just after its mkdir: a lock without one, made in the last ten seconds, is held.
      made=$(stat -c %Y "$LOCK" 2> /dev/null || stat -f %m "$LOCK" 2> /dev/null || echo 0)
      [ $(( $(date +%s) - made )) -lt 10 ] && return 1
    fi
    rm -rf "${LOCK:?}"
    mkdir "$LOCK" 2> /dev/null || return 1
  fi
  echo $$ > "$LOCK/pid"
  HELD_LOCK=$LOCK
}

# Empty when this checkout runs on a venv of its own, a worktree's clone that names nothing of another venv or checkout;
# otherwise why not. Only such a run leaves the repository's lock to the runs that share a venv.
venv_own_why() {
  local main here
  here=$(pwd -P)
  main=$(main_checkout) && main=$(cd "$main" && pwd -P) || { echo "its main checkout was not found"; return; }
  [ "$here" = "$main" ] && { echo "this is the main checkout"; return; }
  [ -L .venv ] && { echo ".venv is a link to a shared venv"; return; }
  [ -x .venv/bin/python ] || { echo "it has no .venv/bin/python of its own"; return; }
  # -I without -S: site is what sets a venv's prefix.
  .venv/bin/python -I -c '
import glob, os, sys
venv_at, main_at, here_at = sys.argv[1], sys.argv[2], sys.argv[3]
venvs = {os.path.abspath(venv_at), os.path.realpath(venv_at)}
mains = {os.path.abspath(main_at), os.path.realpath(main_at)}
heres = {os.path.abspath(here_at), os.path.realpath(here_at)}
def under(path, roots):
    return any(path == r or path.startswith(r + os.sep) for r in roots)
if os.path.realpath(sys.prefix) not in venvs:
    sys.exit(print("its python runs in %s" % sys.prefix))
# Paths as written, never resolved: a venv'"'"'s bin/python is itself a link out of it. The worktree sits inside the
# main checkout, so a path under the worktree is its own.
def other(path):
    path = os.path.abspath(path)
    if under(path, heres):
        return False
    return under(path, mains) or (os.sep + ".venv" + os.sep in path + os.sep and not under(path, venvs))
bindir = os.path.join(venv_at, "bin")
for name in sorted(os.listdir(bindir)):
    full = os.path.join(bindir, name)
    if os.path.islink(full) or not os.path.isfile(full):
        continue
    with open(full, "rb") as handle:
        head = handle.read(4096)
    if not head.startswith(b"#!"):
        continue
    # The first line names the interpreter; for a long path uv writes #!/bin/sh and an exec line naming it.
    for line in head.split(b"\n")[:3]:
        for word in line.replace(b"\x27", b" ").replace(b"\x22", b" ").split():
            word = word.lstrip(b"#!").decode("utf-8", "replace")
            if word.startswith(os.sep) and "python" in os.path.basename(word) and other(word):
                sys.exit(print("%s still runs %s" % (os.path.join(".venv", "bin", name), word)))
for pth in glob.glob(os.path.join(venv_at, "lib", "python*", "site-packages", "*.pth")):
    for line in open(pth, encoding="utf-8", errors="replace"):
        line = line.strip()
        if line.startswith(os.sep) and other(line):
            sys.exit(print("%s names %s" % (os.path.basename(pth), line)))
' "$PWD/.venv" "$main" "$PWD" 2>&1
}

# The lock this run takes: its worktree's when it runs on a venv of its own, else the repository's.
choose_lock() {
  local why
  why=$(venv_own_why)
  if [ -z "$why" ]; then
    LOCK="$WORKTREE_GITDIR/khaos-gate.lock"
    LOCK_WORDS="this worktree's lock"
  elif [ -n "$IS_WORKTREE" ]; then
    echo "NOTE lock: this repository's, since $why"
  fi
}

# "<workers> <why>" for a gate in XDIST_GATES: 1 (one process) without pytest-xdist in the venv; else every
# performance core when no other gate on this machine holds a live lock, an even share of them when others do (half
# beside one), so gates together stay within the machine (more fails tests that time themselves); KHAOS_GATE_WORKERS
# sets the number, which still needs pytest-xdist.
suite_workers() {
  local cores others=0 lock pid made parent held=""
  case "${KHAOS_GATE_WORKERS:-}" in
    '') ;;
    *[!0-9]*) echo "1 KHAOS_GATE_WORKERS=$KHAOS_GATE_WORKERS is not a number"; return ;;
    0 | 1) echo "1 set by KHAOS_GATE_WORKERS"; return ;;
  esac
  "$VENV/python" -c 'import xdist' > /dev/null 2>&1 || { echo "1 pytest-xdist is not in this venv"; return; }
  [ -n "${KHAOS_GATE_WORKERS:-}" ] && { echo "$KHAOS_GATE_WORKERS set by KHAOS_GATE_WORKERS"; return; }
  # Apple silicon names its performance cores; elsewhere every core counts.
  cores=$(sysctl -n hw.perflevel0.logicalcpu 2> /dev/null || getconf _NPROCESSORS_ONLN 2> /dev/null || nproc 2> /dev/null ||
    echo 1)
  [ -n "$HELD_LOCK" ] && held=$(cd "$HELD_LOCK" 2> /dev/null && pwd -P)
  parent=$(main_checkout) && parent=$(dirname "$parent")
  # The four repositories beside this one, each with its worktrees: a lock whose pid is gone is no gate.
  for lock in "$parent"/*/.git/khaos-gate.lock "$parent"/*/.git/worktrees/*/khaos-gate.lock; do
    [ -d "$lock" ] || continue
    [ "$(cd "$lock" 2> /dev/null && pwd -P)" = "$held" ] && continue
    pid=$(cat "$lock/pid" 2> /dev/null)
    if [ -n "$pid" ]; then
      kill -0 "$pid" 2> /dev/null || continue
    else
      made=$(stat -c %Y "$lock" 2> /dev/null || stat -f %m "$lock" 2> /dev/null || echo 0)
      [ $(( $(date +%s) - made )) -lt 10 ] || continue
    fi
    others=$(( others + 1 ))
  done
  if [ "$others" -eq 0 ]; then
    echo "$cores every performance core, no other gate running"
  else
    echo "$(( (cores + others) / (others + 1) )) a share of $cores performance cores, $others other gate(s) running"
  fi
}

# Every test run in its own temp folder under the one it was given, removed when it ends: pytest's base temp,
# tempfile and numba's cache are then never another run's.
run_temp() {
  local base=${TMPDIR:-/tmp}
  base=${base%/}
  RUN_TMP=$(mktemp -d "$base/khaos-gate-run.XXXXXX") || { RUN_TMP=""; return 0; }
  export TMPDIR="$RUN_TMP"
}

# The contract checkout a room's tests read, by its HEAD: the one beside this worktree when there is one, else the one
# beside the main checkout. Nothing for the contract itself. A run during which it moved is never green.
contract_state() {
  local dir main
  main=$(main_checkout) || return 0
  [ "$(basename "$main")" = Khaos_Attribution ] && return 0
  dir=""
  if [ -e ../Khaos_Attribution/.git ]; then dir=$(cd ../Khaos_Attribution && pwd)
  elif [ -e "${main%/*}/Khaos_Attribution/.git" ]; then dir="${main%/*}/Khaos_Attribution"; fi
  [ -n "$dir" ] && printf '%s %s\n' "$dir" "$(git -C "$dir" rev-parse HEAD 2> /dev/null)"
}

# Empty when the contract checkout is where it was at $1; otherwise the line that says it moved.
contract_moved() {
  local now
  now=$(contract_state)
  [ "$now" = "$1" ] && return 0
  echo "the contract checkout ${1%% *} moved during the run (${1##* } to ${now##* }); run again"
}

# The changed paths, or those of the commits $TIER_RANGE names; a rename as both its paths, so a file moved out of a
# full-tier folder still counts.
tier_paths() {
  local base
  if [ -n "${TIER_RANGE:-}" ]; then git diff --no-renames --name-only "$TIER_RANGE" --; return; fi
  base=$(git merge-base HEAD origin/main 2>/dev/null) || base=HEAD
  { git diff --no-renames --name-only "$base" --; git ls-files --others --exclude-standard; } | sort -u
}

# The lines the change adds to the code files among the paths on stdin, each as "<path>: <line>".
added_lines() {
  local base p
  base=$(git merge-base HEAD origin/main 2>/dev/null) || base=HEAD
  code_paths | while IFS= read -r p; do
    if [ -n "${TIER_RANGE:-}" ]; then
      git diff -U0 "$TIER_RANGE" -- "$p" 2> /dev/null | grep -E '^\+' | grep -vE '^\+\+\+ ' | cut -c2-
    elif git ls-files --error-unmatch -- "$p" > /dev/null 2>&1; then
      git diff -U0 "$base" -- "$p" 2> /dev/null | grep -E '^\+' | grep -vE '^\+\+\+ ' | cut -c2-
    elif [ -f "$p" ] && grep -Iq '' -- "$p" 2> /dev/null; then
      # A new file is added whole; a binary one (bytecode, audio) adds no line.
      cat -- "$p"
    fi | LC_ALL=C sed "s#^#$p: #"
  done
}

# "<tier> <why>": the least tier this change needs. Full for a path in CORE_FULL_PATHS or this repository's FULL_PATHS,
# or an added line that removes, in product code; words when every path is under docs/ or a .md file other than CLAUDE.md and .claude/;
# ordinary otherwise.
tier_floor() {
  local paths p glob hit
  local -a globs=()
  paths=$(tier_paths | grep -v '^$')
  [ -z "$paths" ] && { echo "words nothing changed"; return; }
  # Read, never expanded: a glob here names changed paths, not files on disk.
  read -r -d "" -a globs <<< "$CORE_FULL_PATHS $FULL_PATHS" || true
  while IFS= read -r p; do
    for glob in ${globs[@]+"${globs[@]}"}; do
      # shellcheck disable=SC2254
      case "$p" in $glob) echo "full $p"; return ;; esac
    done
  done <<< "$paths"
  hit=$(printf '%s\n' "$paths" | grep -vE "$TEST_FILES_RE" | added_lines | LC_ALL=C grep -a -E -m1 -e "$REMOVAL_RE" |
    cut -c1-160)
  [ -n "$hit" ] && { echo "full a removal: $hit"; return; }
  while IFS= read -r p; do
    case "$p" in
      CLAUDE.md|*/CLAUDE.md|.claude/*) echo "ordinary $p"; return ;;
      docs/*|*.md) ;;
      *) echo "ordinary $p"; return ;;
    esac
  done <<< "$paths"
  echo "words only docs and .md files"
}

tier_rank() { case "$1" in words) echo 1 ;; full) echo 3 ;; *) echo 2 ;; esac; }

# Sets TIER to the declared tier raised to the change's floor, saying a raise and then the tier (not the tier with
# `quiet`); a linked worktree records a raise.
settle_tier() {
  local declared floor why
  declared=$(cat "$TIER_FILE" 2> /dev/null)
  case "$declared" in words|ordinary|full) ;; *) declared=ordinary ;; esac
  floor=$(tier_floor)
  why=${floor#* }
  floor=${floor%% *}
  TIER=$declared
  if [ "$(tier_rank "$floor")" -gt "$(tier_rank "$declared")" ]; then
    TIER=$floor
    echo "TIER raised to $floor: $why"
    [ -z "$IS_WORKTREE" ] || printf '%s\n' "$floor" > "$TIER_FILE"
  fi
  [ "${1:-}" = quiet ] || echo "TIER $TIER"
}

# The test files a quick run had to skip, those that still exist.
owed_tests() {
  local t
  [ -s "$OWED" ] && while IFS= read -r t; do [ -f "$t" ] && printf '%s\n' "$t"; done < "$OWED"
}

# Runs test files with $QUICK_PYTEST, one pytest process per top-level test folder: in one process a module name is
# imported once, so two folders' modules of the same name (a conftest.py, a helper imported by name) collide. Each
# red folder's FAILED and ERROR lines come again at the end, then the folders' counts summed; the exit is the highest
# red folder's (5, nothing collected, only when every folder has none). Output is held in variables: no temp file to leak.
pytest_by_folder() {
  local folder files out one worst=0 red=0 ran=0 counts="" failures=""
  for folder in $(printf '%s\n' "$@" | awk -F/ '{ print (NF > 2 ? $1 "/" $2 : $1) }' | awk '!seen[$0]++'); do
    files=$(printf '%s\n' "$@" | awk -F/ -v f="$folder" '(NF > 2 ? $1 "/" $2 : $1) == f' | tr '\n' ' ')
    out=$(bash -c "$QUICK_PYTEST $files" 2>&1)
    one=$?
    printf '%s\n' "$out"
    counts="$counts$(printf '%s\n' "$out" | grep -E '[0-9]+ (passed|failed|errors?|skipped)' | tail -1)
"
    case "$one" in
      0) ran=1 ;;
      5) ;;
      *)
        [ "$one" -eq 1 ] && red=1
        [ "$one" -gt "$worst" ] && worst=$one
        failures="$failures$folder (exit $one)
$(printf '%s\n' "$out" | grep -E '^(FAILED|ERROR) ' | head -20)
"
        ;;
    esac
  done
  [ -n "$failures" ] && printf 'red folders:\n%s' "$failures"
  printf '%s passed, %s failed, %s skipped, %s errors (one pytest per folder)\n' \
    "$(printf '%s' "$counts" | grep -oE '[0-9]+ passed' | awk '{ n += $1 } END { print n + 0 }')" \
    "$(printf '%s' "$counts" | grep -oE '[0-9]+ failed' | awk '{ n += $1 } END { print n + 0 }')" \
    "$(printf '%s' "$counts" | grep -oE '[0-9]+ skipped' | awk '{ n += $1 } END { print n + 0 }')" \
    "$(printf '%s' "$counts" | grep -oE '[0-9]+ errors?' | awk '{ n += $1 } END { print n + 0 }')"
  [ "$red" -eq 1 ] && return 1
  [ "$worst" -ne 0 ] && return "$worst"
  [ "$ran" -eq 1 ] && return 0
  return 5
}
export -f pytest_by_folder
export QUICK_PYTEST

# Runs them, a pytest per folder: only their own green run takes them off the list.
run_owed() {
  local tests log rc start
  tests=$(owed_tests | tr '\n' ' ')
  echo "== owed: $QUICK_PYTEST $tests"
  log=$(mktemp)
  start=$(date +%s)
  # shellcheck disable=SC2086
  pytest_by_folder $tests > "$log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ] || [ "$rc" -eq 5 ]; then
    echo "PASS owed ($(( $(date +%s) - start ))s): $(grep -E '[0-9]+ passed' "$log" | tail -1 | sed -E 's/=+//g; s/^ +//; s/ +$//')"
    rm -f "${OWED:?}"
    rc=0
  else
    echo "FAIL owed ($(( $(date +%s) - start ))s, exit $rc)"
    tail -60 "$log"
    rc=1
  fi
  rm -f "${log:?}"
  return "$rc"
}

# macOS has no timeout(1); perl runs the gate in its own process group so the whole group can be stopped.
with_timeout() {
  local secs=$1
  shift
  if [ "$secs" -le 0 ]; then "$@"; return; fi
  if command -v timeout > /dev/null; then timeout "$secs" "$@"; return; fi
  if command -v gtimeout > /dev/null; then gtimeout "$secs" "$@"; return; fi
  perl -e '$t = shift; $p = fork; if (!$p) { setpgrp(0, 0); exec @ARGV; exit 127 }
    $SIG{ALRM} = sub { kill "TERM", -$p; sleep 2; kill "KILL", -$p; exit 124 }; alarm $t;
    waitpid($p, 0); exit($? & 127 ? 128 + ($? & 127) : $? >> 8)' "$secs" "$@"
}

# Changed paths on stdin; on stdout those a pin could read: not archive/, docs/, reports/ or a .md file.
code_paths() {
  grep -vE '^(archive|docs|reports)/|\.md$'
}

# The file a checkout's SIBLING_PINS is read from: its gate.conf.sh, or the gate.sh of a checkout from before it.
pins_file() {
  if [ -f "$1/scripts/gate.conf.sh" ]; then echo "$1/scripts/gate.conf.sh"; else echo "$1/scripts/gate.sh"; fi
}

# The SIBLING_PINS entries the file at $1 declares, one per line: `<repo>[,<repo>]:<test file or id>`, and
# `!<repo>[,<repo>]:<test id>` for a test that repository's own gate keeps.
pins_declared() {
  [ -f "$1" ] && awk '/^SIBLING_PINS="/ { on = 1; sub(/^SIBLING_PINS="/, "") }
    on { last = sub(/"[[:space:]]*$/, ""); n = split($0, words, /[[:space:]]+/)
         for (i = 1; i <= n; i++) if (words[i] != "") print words[i]
         if (last) exit }' "$1"
}

# The main checkout of this one (itself when it is not a worktree), by its folder.
main_checkout() {
  local common
  common=$(git rev-parse --git-common-dir 2> /dev/null) || return 1
  (cd "$common/.." 2> /dev/null && pwd)
}

# Each repository holding a pin on this checkout, as its folder: those beside it, then those beside its main checkout
# under the main checkout's name (a worktree with no siblings linked beside it), each name once.
pin_holders() {
  local ws me main folder entry seen=" "
  main=$(main_checkout)
  for ws in "$(cd .. && pwd)" ${main:+"${main%/*}"}; do
    if [ "$ws" = "$(cd .. && pwd)" ]; then me=$(basename "$PWD"); else me=$(basename "$main"); fi
    case "$seen" in *" $ws/ "*) continue ;; esac
    seen="$seen$ws/ "
    for folder in "$ws"/*/; do
      folder=${folder%/}
      [ "$(basename "$folder")" = "$me" ] && continue
      case "$seen" in *" =$(basename "$folder") "*) continue ;; esac
      while IFS= read -r entry; do
        case "$entry" in '!'*) continue ;; esac
        case ",${entry%%:*}," in *",$me,"*) echo "$folder"; seen="$seen=$(basename "$folder") "; break ;; esac
      done < <(pins_declared "$(pins_file "$folder")")
    done
  done
}

# Sets PINS_SRC and PINS_ME for the holder at $1: the folder whose repositories its pins read beside this checkout,
# and the name this checkout has there.
pins_home() {
  local main
  PINS_SRC=$(cd .. && pwd)
  PINS_ME=$(basename "$PWD")
  [ "${1%/*}" = "$PINS_SRC" ] && return 0
  main=$(main_checkout)
  PINS_SRC=${main%/*}
  PINS_ME=$(basename "$main")
}

# True when a link made in the folder $1 is a link: where it would be a copy (Git Bash on Windows), a copy would hold
# a venv and every sibling.
links_work() {
  local ok=0
  mkdir "$1/.link-target" || return 1
  if ln -s "$1/.link-target" "$1/.link-probe" 2> /dev/null && [ -L "$1/.link-probe" ]; then ok=1; fi
  rm -rf "${1:?}/.link-probe" "${1:?}/.link-target"
  [ "$ok" -eq 1 ]
}

# A folder of links in which this checkout stands as $2 beside every other repository in $1, for pins found beside
# the main checkout; its path on stdout. Fails where links cannot be made.
linked_workspace() {
  local tmp sibling
  tmp=$(mktemp -d) || return 1
  if ! links_work "$tmp"; then
    rm -rf "${tmp:?}"
    return 1
  fi
  ln -s "$PWD" "$tmp/$2"
  for sibling in "$1"/*/; do
    sibling=${sibling%/}
    if [ "$(basename "$sibling")" != "$2" ] && [ -e "$sibling/.git" ]; then ln -s "$sibling" "$tmp/$(basename "$sibling")"; fi
  done
  echo "$tmp"
}

# Sets the lines of the record $1 for the holder $2 to the rest of the arguments, one line each; none clears them.
record_set() {
  local file=$1 holder=$2 item
  shift 2
  { grep -v "^$holder " "$file" 2> /dev/null; for item in "$@"; do printf '%s %s\n' "$holder" "$item"; done; } > "$file.tmp"
  mv "$file.tmp" "$file"
  [ -s "$file" ] || rm -f "${file:?}"
  # The branch a record belongs to, so the records of a branch that is gone can be found and cleared.
  if [ -s "$PINS_RED" ] || [ -s "$PINS_OWED" ]; then
    printf '%s\n' "$PINS_BRANCH" > "$PINS_RED.branch"
  else
    rm -f "${PINS_RED:?}.branch"
  fi
}

# The record $1's entries for the holder $2, one per line.
record_get() {
  grep "^$2 " "$1" 2> /dev/null | cut -d' ' -f2-
}

# Clears the records of a holder no longer beside this checkout, or holding no pin on it, saying so once.
pins_prune() {
  local holders holder named branch
  # Records of a branch that is gone, or of a detached HEAD left four whole days ago (-mtime +3), go with it.
  for named in "$QUICK".pins.*.branch; do
    [ -f "$named" ] && [ "$named" != "$PINS_RED.branch" ] || continue
    case "$named" in "${QUICK:?}".pins.*.branch) ;; *) continue ;; esac
    branch=$(cat "$named")
    case "$branch" in
      "HEAD "*) [ -n "$(find "$named" -mtime +3 2> /dev/null)" ] || continue ;;
      *) git show-ref --verify -q "refs/heads/$branch" && continue ;;
    esac
    rm -f "${named:?}" "${named%.branch}" "${named%.branch}.owed"
  done
  [ -s "$PINS_RED" ] || [ -s "$PINS_OWED" ] || return 0
  holders=$(pin_holders | while IFS= read -r holder; do basename "$holder"; done)
  for holder in $(cut -d' ' -f1 "$PINS_RED" "$PINS_OWED" 2> /dev/null | sort -u); do
    printf '%s\n' "$holders" | grep -qxF "$holder" && continue
    record_set "$PINS_RED" "$holder"
    record_set "$PINS_OWED" "$holder"
    echo "SKIP pins $holder: no longer beside this checkout holding pins on it; its record is cleared"
  done
}

# Each line of what the pins records still hold, as a stop names it.
pins_reminder() {
  local holder ids why
  pins_prune
  if [ -s "$PINS_RED" ]; then
    cut -d' ' -f1 "$PINS_RED" | sort -u | while IFS= read -r holder; do
      ids=$(record_get "$PINS_RED" "$holder" | tr '\n' ' ')
      echo "SKIP pins $holder: ${ids}red since an earlier run on this branch; scripts/gate.sh --changed shows it"
    done
  fi
  if [ -s "$PINS_OWED" ]; then
    while IFS=' ' read -r holder why; do
      echo "SKIP pins $holder: not run ($why); scripts/gate.sh --changed runs them"
    done < "$PINS_OWED"
  fi
}

# The test ids a pytest_by_folder run reported red, each once.
red_ids() {
  grep -E '^(FAILED|ERROR) ' | awk '{ print $2 }' | sort -u
}

# Of the pins $2 (test ids) the repository at $1 holds on this one, those red on this checkout's committed base too,
# run beside the same siblings (PINS_SRC, this checkout as PINS_ME) within $3 seconds (0: no limit). Fails when that
# run could not be made.
red_before() {
  local holder=$1 ids=$2 secs=$3 ws=$PINS_SRC me=$PINS_ME base tmp sibling out rc began
  base=$(git merge-base HEAD origin/main 2> /dev/null) || base=HEAD
  began=$(date +%s)
  tmp=$(mktemp -d) || return 1
  if ! links_work "$tmp"; then
    rm -rf "${tmp:?}"
    return 1
  fi
  mkdir "$tmp/$me"
  if with_timeout "$secs" bash -c 'git archive --format=tar "$1" | tar -x -C "$2"' _ "$base" "$tmp/$me"; then
    # The copy holds what git tracks; a pin may also read the venv beside it, which no change to the files moves.
    [ -e .venv ] && ln -s "$PWD/.venv" "$tmp/$me/.venv"
    if [ "$secs" -gt 0 ]; then
      secs=$(( secs - ($(date +%s) - began) ))
      [ "$secs" -lt 1 ] && secs=1
    fi
    for sibling in "$ws"/*/; do
      sibling=${sibling%/}
      if [ "$(basename "$sibling")" != "$me" ] && [ -e "$sibling/.git" ]; then ln -s "$sibling" "$tmp/$(basename "$sibling")"; fi
    done
    out=$(bash "$holder/scripts/gate.sh" --pins-for "$me" --workspace "$tmp" --only "$ids" --budget "$secs" < /dev/null 2>&1)
    rc=$?
  else
    rc=2
  fi
  rm -rf "${tmp:?}"
  case "$rc" in
    0|5) return 0 ;;
    1) printf '%s\n' "$out" | red_ids ;;
    *) return 1 ;;
  esac
}

run_gates() {
  local failed=0 skipped=0 start left cmd log rc g workers
  local deadline=$(( $(date +%s) + BUDGET ))
  for g in "$@"; do
    left=0
    if [ "$BUDGET" -gt 0 ]; then
      left=$(( deadline - $(date +%s) ))
      if [ "$left" -le 0 ]; then echo "SKIP $g: out of time"; skipped=1; continue; fi
    fi
    case "$g" in
      pins) cmd="bash $(printf %q "$SELF") --pins" ;;
      words) cmd="pytest_by_folder $WORDS_TESTS" ;;
      *) cmd=$(gate_cmd "$g") ;;
    esac
    case " $XDIST_GATES " in
      *" $g "*)
        workers=$(suite_workers)
        echo "NOTE workers ${workers%% *}: ${workers#* }"
        [ "${workers%% *}" -gt 1 ] 2> /dev/null && cmd="$cmd -n ${workers%% *}"
        ;;
    esac
    echo "== gate $g: $cmd"
    log=$(mktemp)
    start=$(date +%s)
    with_timeout "$left" bash -c "$cmd" > "$log" 2>&1
    rc=$?
    if [ "$rc" -eq 0 ]; then
      summary=$(grep -E '([0-9]+ passed|^Results:)' "$log" | tail -1 | sed -E 's/=+//g; s/^ +//; s/ +$//')
      echo "PASS $g ($(( $(date +%s) - start ))s)${summary:+: $summary}"
      grep -E '^[[:space:]]*SKIP:' "$log" | head -8 | sed -E 's/^[[:space:]]*SKIP: */  skipped inside: /'
      [ "$g" = pins ] && grep -E '^SKIP pins ' "$log" | head -8 | sed 's/^/  /'
    elif [ "$g" = pins ] && [ "$rc" -eq 3 ]; then
      echo "SKIP pins ($(( $(date +%s) - start ))s): a pin held on this repository did not run, or was red before this change"
      grep -E '^SKIP pins ' "$log" | head -8 | sed 's/^/  /'
      skipped=1
    else
      echo "FAIL $g ($(( $(date +%s) - start ))s, exit $rc)"
      tail -60 "$log"
      failed=1
    fi
    rm -f "${log:?}"
  done
  [ "$failed" -eq 1 ] && return 1
  [ "$skipped" -eq 1 ] && return 3
  return 0
}

MODE=names
BUDGET=0
PLAN_ONLY=""
STALE_ONLY=""
TARGET=""
TIER_RANGE=""
WORKSPACE=""
ONLY=""
NAMES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --changed) MODE=changed ;;
    --quick) MODE=quick ;;
    --hook) MODE=hook ;;
    --budget) BUDGET=${2:-0}; shift ;;
    --pins) MODE=pins ;;
    --plan) MODE=changed; PLAN_ONLY=1 ;;
    --unnamed) MODE=unnamed ;;
    --stale) MODE=unnamed; STALE_ONLY=1 ;;
    --pins-for) MODE=pins_for; TARGET=${2:-}; shift ;;
    --workspace) WORKSPACE=${2:-}; shift ;;
    --only) ONLY=${2:-}; shift ;;
    --tier-floor) MODE=tier_floor; case "${2:-}" in ''|-*) ;; *) TIER_RANGE=$2; shift ;; esac ;;
    -h|--help) usage; exit 0 ;;
    *) NAMES+=("$1") ;;
  esac
  shift
done

case "$MODE" in
  hook)
    input=$(cat)
    out=$(mktemp)
    bash "$SELF" --quick > "$out" 2>&1
    rc=$?
    red=0
    [ "$rc" -eq 1 ] && red=1
    hook_answer "$red" "$out" "$input"
    rm -f "${out:?}"
    exit 0 ;;
  quick)
    # The test files a quick run had to skip are owed: every later run counts them until they have run green.
    owe() { { cat "$OWED" 2> /dev/null; printf '%s\n' "$1"; } | grep -v '^$' | sort -u > "$OWED.tmp" && mv "$OWED.tmp" "$OWED"; }
    finish() {
      if [ -s "$OWED" ]; then
        owed_tests > "$OWED.tmp"
        mv "$OWED.tmp" "$OWED"
        owed=$(wc -l < "$OWED" | tr -d ' ')
        [ "$owed" -gt 0 ] && echo "SKIP quick: $owed test files were never run; scripts/gate.sh --changed runs them"
      fi
      [ "$pins_ran" -eq 0 ] && pins_reminder
      exit "$1"
    }
    # The pins siblings hold on this repository run after its own tests, inside the same seconds. Only a pin newly red
    # on this branch blocks, once; the pins run keeps the records later stops name.
    pins_then_finish() {
      local left out prc holder
      [ -z "$(printf '%s\n' "$fresh" | code_paths)" ] && finish "$1"
      if [ -z "$(pin_holders)" ]; then
        [ -z "$PINS_EXPECTED" ] || echo "SKIP pins: no repository beside this checkout holds a pin on it"
        finish "$1"
      fi
      left=$(( secs - ($(date +%s) - began) ))
      if [ "$left" -lt 3 ]; then
        echo "SKIP pins: the stop's seconds are spent; scripts/gate.sh --changed runs them"
        while IFS= read -r holder; do
          record_set "$PINS_OWED" "$(basename "$holder")" "no time left in a stop"
        done < <(pin_holders)
        finish "$1"
      fi
      out=$(bash "$SELF" --pins --budget "$left" < /dev/null 2>&1)
      prc=$?
      pins_ran=1
      [ -n "$out" ] && printf '%s\n' "$out"
      [ "$prc" -eq 1 ] && finish 1
      finish "$1"
    }
    pins_ran=0
    began=$(date +%s)
    secs=$QUICK_SECONDS
    [ "$BUDGET" -gt 0 ] && [ "$BUDGET" -lt "$secs" ] && secs=$BUDGET
    now=$(branch_files)
    fresh=$(comm -23 <(printf '%s\n' "$now" | sort -u) <(sort -u "$QUICK" 2> /dev/null) | cut -d' ' -f2-)
    [ -z "$fresh" ] || settle_tier quiet
    remember() { printf '%s\n' "$now" > "$QUICK.tmp" && mv "$QUICK.tmp" "$QUICK"; }
    if [ -z "$fresh" ]; then
      # A change undone counts for a pin it had turned red: the pins run again to see.
      undone=$(comm -13 <(printf '%s\n' "$now" | sort -u) <(sort -u "$QUICK" 2> /dev/null) | cut -d' ' -f2-)
      if { [ -s "$PINS_RED" ] || [ -s "$PINS_OWED" ]; } && [ -n "$undone" ]; then
        fresh=$undone
        remember
        pins_then_finish 0
      fi
      finish 0
    fi
    tests=$(printf '%s\n' "$fresh" | quick_tests)
    # At most fifty changed source files are looked up here; --changed looks them all up.
    sources=$(printf '%s\n' "$fresh" | grep -E '^(src|scripts)/.*\.py$' || true)
    n_sources=$(printf '%s' "$sources" | grep -c . || true)
    unnamed=$(printf '%s\n' "$sources" | head -50 | unnamed_sources)
    if [ "$n_sources" -gt 50 ]; then
      echo "SKIP quick: $((n_sources - 50)) more changed source files were not looked up for a test; gate.sh --changed looks them all up"
    fi
    if [ -n "$unnamed" ]; then
      n=$(printf '%s\n' "$unnamed" | wc -l | tr -d ' ')
      shown=$(printf '%s\n' "$unnamed" | head -5 | tr '\n' ' ')
      [ "$n" -gt 5 ] && shown="${shown}and $((n - 5)) more "
      echo "SKIP quick: no test file names ${shown% }; gate.sh --changed fails until a test names it"
    fi
    [ -z "$tests" ] && { remember; pins_then_finish 0; }
    count=$(printf '%s\n' "$tests" | wc -l | tr -d ' ')
    if [ "$count" -gt "$QUICK_MAX_FILES" ]; then
      # Over the cap the changed test files still run; the files that only import from them are owed.
      own=$(printf '%s\n' "$fresh" | grep -E '^tests/(.*/)?test_[^/]*\.py$' | while IFS= read -r t; do [ -f "$t" ] && echo "$t"; done)
      n_own=$(printf '%s' "$own" | grep -c . || true)
      if [ "$n_own" -eq 0 ] || [ "$n_own" -gt "$QUICK_MAX_FILES" ]; then
        echo "SKIP quick: $count test files name the change; gate.sh --changed checks it before the PR"
        remember
        owe "$tests"
        pins_then_finish 0
      fi
      echo "SKIP quick: $((count - n_own)) more test files name the change; gate.sh --changed checks them before the PR"
      owe "$(comm -23 <(printf '%s\n' "$tests" | sort -u) <(printf '%s\n' "$own" | sort -u))"
      tests=$own
      count=$n_own
    fi
    choose_lock
    take_lock || { echo "SKIP quick: another gate run holds $LOCK_WORDS"; finish 0; }
    run_temp
    contract_at=$(contract_state)
    echo "TIER $TIER"
    log=$(mktemp)
    start=$(date +%s)
    left=$(( secs - ($(date +%s) - began) ))
    [ "$left" -lt 1 ] && left=1
    with_timeout "$left" bash -c "pytest_by_folder $(printf '%s' "$tests" | tr '\n' ' ')" > "$log" 2>&1
    rc=$?
    took=$(( $(date +%s) - start ))
    moved=$(contract_moved "$contract_at")
    if [ -n "$moved" ]; then
      echo "SKIP quick: $moved"
      owe "$tests"
      rm -f "${log:?}"
      finish 0
    fi
    summary=$(grep -E '[0-9]+ (passed|failed)' "$log" | tail -1 | sed -E 's/=+//g; s/^ +//; s/ +$//')
    case "$rc" in
      0|5) echo "PASS quick (${took}s, $count test files)${summary:+: $summary}"; remember; rc=0 ;;
      124)
        echo "SKIP quick: over ${secs}s ($count test files); gate.sh --changed checks it before the PR"
        remember
        owe "$tests"
        rc=0 ;;
      *) echo "FAIL quick (${took}s, exit $rc): $(printf '%s' "$tests" | tr '\n' ' ')"; tail -60 "$log"; rc=1 ;;
    esac
    rm -f "${log:?}"
    [ "$rc" -eq 0 ] && pins_then_finish 0
    finish "$rc" ;;
  changed)
    unset NAMED_TESTS
    WORDS_TESTS=""
    plan_from <<< "$(changed_paths | gates_for)"
    gates=$PLAN
    settle_tier
    case "$TIER" in
      # Words: the tests that name the changed files, the docs tests among them, in place of the mapped gates.
      words)
        WORDS_TESTS=$(changed_paths | quick_tests | tr '\n' ' ')
        WORDS_TESTS=${WORDS_TESTS% }
        unset NAMED_TESTS
        gates=${WORDS_TESTS:+words} ;;
      # Full: the suite as well, which holds every named test.
      full)
        case " $gates " in
          *" $SUITE_GATE "*) ;;
          *) gates=$(printf '%s' " $gates " | sed 's/ named / /g; s/^ *//; s/ *$//'); gates="${gates:+$gates }$SUITE_GATE"; NAMED_TESTS="" ;;
        esac ;;
    esac
    owed=$(owed_tests)
    unnamed=$(changed_paths | unnamed_sources)
    if [ -n "$unnamed" ]; then
      # The suite holds every test; the named tests it would run again are dropped.
      case " $gates " in
        *" $SUITE_GATE "*) ;;
        *) gates=$(printf '%s' " $gates " | sed 's/ named / /g; s/^ *//; s/ *$//'); gates="${gates:+$gates }$SUITE_GATE"; NAMED_TESTS="" ;;
      esac
    fi
    pins=""
    pins_none=""
    if [ -n "$(changed_paths | code_paths)" ]; then
      if [ -n "$(pin_holders)" ]; then pins=pins; elif [ -n "$PINS_EXPECTED" ]; then pins_none=1; fi
    fi
    if [ -n "$PLAN_ONLY" ]; then
      echo "tier: $TIER"
      echo "gates: ${gates:-none}"
      echo "named: ${NAMED_TESTS:-none}${WORDS_TESTS:+ (words: $WORDS_TESTS)}"
      echo "owed: $(printf '%s' "$owed" | tr '\n' ' ')"
      echo "pins: ${pins:-none}"
      echo "unnamed: $(printf '%s' "$unnamed" | tr '\n' ' ')"
      exit 0
    fi
    contract_note
    [ -z "$pins_none" ] || echo "SKIP pins: no repository beside this checkout holds a pin on it"
    # A file no test names fails here, before any gate runs: write a test (NO_TEST_OK lists only files no test can
    # name yet, and it only shrinks).
    if [ -n "$unnamed" ]; then
      printf '%s\n' "$unnamed" | sed 's/^/FAIL changed: no test file names /; s/$/; write a test (NO_TEST_OK lists only files no test can name yet, and it only shrinks)/'
      exit 1
    fi
    if [ -z "$gates" ] && [ -z "$owed" ] && [ -z "$pins" ]; then
      echo "SKIP changed: no changed path maps to a gate or is named by a test; nothing to run"
      exit 0
    fi
    # A plan_from that sets NAMED_TESTS keys on it, even empty, as its green runs were keyed.
    key=$(state_key "$gates${NAMED_TESTS+ $NAMED_TESTS}${WORDS_TESTS:+ $WORDS_TESTS}")
    green=0
    if [ -n "$gates" ] && [ -f "$GREEN" ] && grep -qxF "$key" "$GREEN"; then
      echo "PASS $gates: unchanged since its last green run"
      green=1
      [ -z "$owed" ] && [ -z "$pins" ] && exit 0
    fi
    choose_lock
    take_lock || { echo "SKIP ${gates:-owed}: another gate run holds $LOCK_WORDS"; exit 3; }
    run_temp
    contract_at=$(contract_state)
    rc=0
    if [ -n "$gates" ] && [ "$green" -eq 0 ]; then
      # shellcheck disable=SC2086
      run_gates $gates
      rc=$?
      moved=$(contract_moved "$contract_at")
      if [ -n "$moved" ]; then
        echo "SKIP changed: $moved"
        [ "$rc" -eq 0 ] && rc=3
      fi
      if [ "$rc" -eq 0 ]; then
        # Its own temp name: another worktree's run may be writing the cache at the same moment.
        tmp=$(mktemp "$GREEN.XXXXXX") && { tail -49 "$GREEN" 2> /dev/null; echo "$key"; } > "$tmp" && mv "$tmp" "$GREEN"
      fi
    fi
    # What the quick check skipped is run itself, unless the suite gate covered it: another gate may not hold it.
    if [ "$rc" -eq 0 ] && [ -n "$owed" ]; then
      case " $gates " in *" $SUITE_GATE "*) rm -f "${OWED:?}" ;; *) run_owed; rc=$? ;; esac
    fi
    # The pins siblings hold on this repository read them too, so a green run of them is never remembered.
    if [ -n "$pins" ]; then
      run_gates pins
      prc=$?
      if [ "$prc" -eq 1 ]; then rc=1; elif [ "$prc" -ne 0 ] && [ "$rc" -eq 0 ]; then rc=3; fi
    fi
    exit "$rc" ;;
  pins)
    me=$(basename "$PWD")
    ws=$(cd .. && pwd)
    began=$(date +%s)
    rc=0
    worse() { [ "$rc" -eq 0 ] && rc=$1; }
    pins_prune
    while IFS= read -r holder; do
      name=$(basename "$holder")
      left=0
      if [ "$BUDGET" -gt 0 ]; then
        left=$(( BUDGET - ($(date +%s) - began) ))
        if [ "$left" -lt 2 ]; then
          echo "SKIP pins $name: no time left; scripts/gate.sh --changed runs them"
          record_set "$PINS_OWED" "$name" "no time left"
          worse 3
          continue
        fi
      fi
      pins_home "$holder"
      run_ws=$PINS_SRC
      linked=""
      if [ "$PINS_SRC" != "$ws" ]; then
        if ! linked=$(linked_workspace "$PINS_SRC" "$PINS_ME"); then
          echo "SKIP pins $name: this checkout could not be linked beside its main checkout's repositories"
          record_set "$PINS_OWED" "$name" "this checkout could not be linked beside its main checkout's repositories"
          worse 3
          continue
        fi
        run_ws=$linked
      fi
      start=$(date +%s)
      out=$(bash "$holder/scripts/gate.sh" --pins-for "$PINS_ME" --workspace "$run_ws" --budget "$left" < /dev/null 2>&1)
      hrc=$?
      [ -z "$linked" ] || rm -rf "${linked:?}"
      took=$(( $(date +%s) - start ))
      case "$hrc" in
        0|5)
          echo "PASS pins $name (${took}s): $(printf '%s\n' "$out" | tail -1)"
          record_set "$PINS_RED" "$name"
          record_set "$PINS_OWED" "$name" ;;
        1)
          ids=$(printf '%s\n' "$out" | red_ids)
          [ "$BUDGET" -gt 0 ] && left=$(( BUDGET - ($(date +%s) - began) ))
          if [ -z "$ids" ]; then
            echo "SKIP pins $name (${took}s): red without naming a test; scripts/gate.sh --changed shows it"
            printf '%s\n' "$out" | tail -30
            record_set "$PINS_OWED" "$name" "red without naming a test"
            worse 3
          elif [ "$BUDGET" -gt 0 ] && [ "$left" -lt 2 ]; then
            echo "SKIP pins $name (${took}s): red, unconfirmed: no time left to run them on this branch's base: $(printf '%s ' $ids)"
            record_set "$PINS_OWED" "$name" "red, unconfirmed against this branch's base"
            worse 3
          elif ! before=$(red_before "$holder" "$(printf '%s ' $ids)" "$left"); then
            echo "SKIP pins $name (${took}s): red, unconfirmed: they could not be run on this branch's base: $(printf '%s ' $ids)"
            record_set "$PINS_OWED" "$name" "red, unconfirmed against this branch's base"
            worse 3
          else
            new=$(comm -23 <(printf '%s\n' "$ids") <(printf '%s\n' "$before" | sort -u))
            added=$(comm -23 <(printf '%s\n' "$new") <(record_get "$PINS_RED" "$name" | sort -u))
            record_set "$PINS_OWED" "$name"
            # shellcheck disable=SC2086
            record_set "$PINS_RED" "$name" $new
            if [ -n "$added" ]; then
              echo "FAIL pins $name (${took}s): red since this change: $(printf '%s ' $added)"
              printf '%s\n' "$out" | tail -60
              rc=1
            elif [ -n "$new" ]; then
              echo "SKIP pins $name (${took}s): $(printf '%s ' $new)red since an earlier run on this branch; settled by a change here or in $name"
              worse 3
            else
              echo "SKIP pins $name (${took}s): red before this change too, so not this change's to fix: $(printf '%s ' $ids)"
              worse 3
            fi
          fi ;;
        3)
          printf '%s\n' "$out" | grep -E '^SKIP '
          record_set "$PINS_OWED" "$name" "$(printf '%s\n' "$out" | grep -E '^SKIP ' | head -1 | sed 's/^SKIP pins [^:]*: //')"
          worse 3 ;;
        124)
          echo "SKIP pins $name: ran past the time left; scripts/gate.sh --changed runs them"
          record_set "$PINS_OWED" "$name" "ran past the time left"
          worse 3 ;;
        *)
          echo "SKIP pins $name: its gate.sh could not run them (exit $hrc)"
          printf '%s\n' "$out" | tail -10
          record_set "$PINS_OWED" "$name" "its gate.sh could not run them (exit $hrc)"
          worse 3 ;;
      esac
    done < <(pin_holders)
    exit "$rc" ;;
  pins_for)
    [ -n "$TARGET" ] && [ -n "$WORKSPACE" ] || { usage; exit 2; }
    files=""
    drop=""
    while IFS= read -r entry; do
      case "$entry" in
        '!'*) entry=${entry#!}; case ",${entry%%:*}," in *",$TARGET,"*) drop="$drop --deselect ${entry#*:}" ;; esac ;;
        *) case ",${entry%%:*}," in *",$TARGET,"*) files="$files ${entry#*:}" ;; esac ;;
      esac
    done < <(pins_declared "$(pins_file "$PWD")")
    [ -n "$ONLY" ] && files=" $ONLY"
    [ -n "$files" ] || { echo "SKIP pins $(basename "$PWD"): it holds none on $TARGET"; exit 3; }
    # Pins take seconds: a busy holder is waited for, by its lock folder and pid, up to the run's budget or
    # KHAOS_PINS_WAIT seconds (120), whichever is less.
    waited=$(date +%s)
    wait_for=${KHAOS_PINS_WAIT:-120}
    [ "$BUDGET" -gt 0 ] && [ "$BUDGET" -lt "$wait_for" ] && wait_for=$BUDGET
    until take_lock; do
      if [ $(( $(date +%s) - waited )) -ge "$wait_for" ]; then
        echo "SKIP pins $(basename "$PWD"): another gate run holds its lock"
        exit 3
      fi
      sleep 2
    done
    if [ "$BUDGET" -gt 0 ]; then
      BUDGET=$(( BUDGET - ($(date +%s) - waited) ))
      [ "$BUDGET" -lt 1 ] && BUDGET=1
    fi
    run_temp
    # Every pin must be able to look, and looks at the workspace of the checkout it is run for.
    QUICK_PYTEST="KHAOS_WORKSPACE=$(printf %q "$WORKSPACE") KHAOS_REQUIRE_SIBLINGS=1 $QUICK_PYTEST$drop"
    export QUICK_PYTEST
    with_timeout "$BUDGET" bash -c "pytest_by_folder$files"
    exit $? ;;
  unnamed)
    # Every tracked Python file under src/ and scripts/ no test names (not with --stale), and each NO_TEST_OK glob that
    # no longer matches an unnamed file: the list only shrinks, so a stale glob fails and a new unnamed file is shown.
    [ -n "$STALE_ONLY" ] || git ls-files -- 'src/*.py' 'scripts/*.py' | unnamed_sources | sed 's/^/UNNAMED /'
    rc=0
    read -r -d "" -a globs <<< "${NO_TEST_OK:-}" || true
    for glob in ${globs[@]+"${globs[@]}"}; do
      case "$glob" in *[*?[]*) echo "STALE $glob: NO_TEST_OK takes exact paths; a glob would hide every new file it matches"; rc=1 ;; esac
    done
    read -r -d "" -a globs <<< "${NO_TEST_OK:-} ${NO_TEST_OK_GLOBS:-}" || true
    for glob in ${globs[@]+"${globs[@]}"}; do
      if [ -z "$(git ls-files -- 'src/*.py' 'scripts/*.py' | unnamed_under "$glob")" ]; then
        echo "STALE $glob: every file it matches has a test, or none is left"
        rc=1
      fi
    done
    exit "$rc" ;;
  tier_floor)
    # The least tier a change needs, as "<tier> <why>": this checkout's change, or the commits RANGE names.
    tier_floor
    exit 0 ;;
  names)
    [ ${#NAMES[@]} -eq 0 ] && { usage; exit 2; }
    expanded=()
    for g in "${NAMES[@]}"; do
      if [ "$g" = all ]; then read -r -a every <<< "$ALL_GATES"; expanded+=("${every[@]}"); else expanded+=("$g"); fi
    done
    NAMES=("${expanded[@]}")
    for g in "${NAMES[@]}"; do
      [ "$g" = pins ] || gate_cmd "$g" > /dev/null || { echo "no gate named $g"; usage; exit 2; }
    done
    contract_note
    choose_lock
    take_lock || { echo "another gate run holds $LOCK_WORDS"; exit 3; }
    run_temp
    contract_at=$(contract_state)
    run_gates "${NAMES[@]}"
    rc=$?
    moved=$(contract_moved "$contract_at")
    if [ -n "$moved" ]; then
      echo "SKIP ${NAMES[*]}: $moved"
      [ "$rc" -eq 0 ] && rc=3
    fi
    [ "$rc" -eq 0 ] && case " ${NAMES[*]} " in *" $SUITE_GATE "*) rm -f "${OWED:?}" ;; esac
    exit "$rc" ;;
esac
