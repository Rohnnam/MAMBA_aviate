#!/usr/bin/env bash
# P0 setup. Tasks P0.3 and P0.7, the data links for P1, and the first git step.
#
# Run from the repository root with the fleetstate conda environment active:
#
#     bash scripts/p0_setup.sh /path/to/PLAN.md /path/to/CONTEXT.md
#
# The two file arguments are optional when PLAN.md and CONTEXT.md are already in the repository.
# The script does not commit. It stages the files. You run the commit.
set -euo pipefail

say() { printf '%s\n' "$*"; }
die() { printf 'STOP: %s\n' "$*" >&2; exit 1; }

# ---- 1. Place check -------------------------------------------------------
[ -f pytest.ini ] && [ -d models ] && [ -f scripts/p0_setup.sh ] || die "run this from the repository root."
[ "$(basename "${CONDA_PREFIX:-none}")" = "fleetstate" ] || die "activate the fleetstate environment first (conda activate fleetstate)."
python - <<'EOF' || die "Python 3.11 is required (PLAN P0.4)."
import sys
sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)
EOF
say "ok: repository root, fleetstate environment, Python 3.11"

# ---- 2. P0.3 copy PLAN.md and CONTEXT.md ----------------------------------
copy_doc() {  # copy_doc <source or empty> <destination name>
  local src="$1" dst="$2"
  if [ -n "$src" ]; then
    [ -s "$src" ] || die "$src does not exist or is empty."
    if [ -e "$dst" ] && ! cmp -s "$src" "$dst"; then
      die "$dst exists and differs from $src. Compare them. The script does not overwrite."
    fi
    cp -n "$src" "$dst" 2>/dev/null || true
  fi
  [ -s "$dst" ] || die "$dst is not in the repository. Give its path as an argument."
  say "ok: $dst ($(wc -c < "$dst") bytes)"
}
copy_doc "${1:-}" PLAN.md
copy_doc "${2:-}" CONTEXT.md

# ---- 3. Big-data links (data/raw and data/cache subfolders) -----------------
DATA_ROOT="${FLEET_DATA_ROOT:-/opt/fleetstate-data}"
if ! mkdir -p "$DATA_ROOT"/{raw,cache}/{ngafid,ncmapss} 2>/dev/null; then
  say "creating $DATA_ROOT needs sudo"
  sudo mkdir -p "$DATA_ROOT"/{raw,cache}/{ngafid,ncmapss}
  sudo chown -R "$USER":"$(id -gn)" "$DATA_ROOT"
fi
for kind in raw cache; do
  for name in ngafid ncmapss; do
    link="data/$kind/$name"
    target="$DATA_ROOT/$kind/$name"
    mkdir -p "data/$kind"
    if [ -L "$link" ]; then
      [ "$(readlink "$link")" = "$target" ] || die "$link points to $(readlink "$link"), not $target."
    elif [ -e "$link" ]; then
      if [ -d "$link" ] && [ -z "$(ls -A "$link")" ]; then rmdir "$link"; ln -s "$target" "$link"
      else die "$link exists and is not an empty directory."; fi
    else
      ln -s "$target" "$link"
    fi
  done
done
say "ok: data links -> $DATA_ROOT"

# ---- 4. P0.7 requirements.lock ---------------------------------------------
# The script writes requirements.lock.new first. It moves the file into place only after the checks pass.
if [ -e requirements.lock ]; then
  say "keep: requirements.lock exists. The script does not overwrite it."
  CHECK=requirements.lock
else
  CHECK=requirements.lock.new
  MDB="$(dpkg-query -W -f='${Version}' mdbtools 2>/dev/null || echo unknown)"
  {
    echo "# requirements.lock. Written by scripts/p0_setup.sh (PLAN P0.7)."
    echo "# Date: $(date +%Y-%m-%d)"
    echo "# Python: $(python -c 'import platform; print(platform.python_version())')"
    echo "# System package mdbtools (P0.6): $MDB"
    echo "# Install order: torch (cu128 wheels), then mamba-ssm and causal-conv1d (prebuilt wheels),"
    echo "# then the rest. Use a pip constraint on torch and triton so pip cannot replace them."
    echo "# tsai is installed with --only-binary=:all: (an sktime source build fails). See DEC-01 in docs/decisions.md."
    echo "--extra-index-url https://download.pytorch.org/whl/cu128"
    python -m pip freeze --exclude-editable
  } > "$CHECK"
fi
missing=""
for pattern in '^torch==2\.10\.0' '^tsai==0\.2\.17' '^mamba[-_]ssm @ ' '^causal[-_]conv1d @ '; do
  grep -Eiq "$pattern" "$CHECK" || missing="$missing [$pattern]"
done
if [ -n "$missing" ]; then
  [ "$CHECK" = requirements.lock.new ] && rm -f "$CHECK"
  die "the pip environment has no line for:$missing. No requirements.lock was written."
fi
[ "$CHECK" = requirements.lock.new ] && mv "$CHECK" requirements.lock
say "ok: requirements.lock ($(grep -vc '^#' requirements.lock) lines)"
grep -Eiq '^(mamba[-_]ssm|causal[-_]conv1d) @ file:' requirements.lock \
  && say "WARNING: a mamba wheel is pinned to a local file path. Another machine cannot use that line."
grep -Ei '^(torch|triton|mamba[-_]ssm|causal[-_]conv1d|tsai)(==| @ )' requirements.lock | sed 's/^/    /'

# ---- 5. Git ------------------------------------------------------------------
if [ ! -d .git ]; then
  git init -q -b main
  say "ok: git init (branch main)"
fi
git add -A
say "ok: files staged. Nothing is committed."
[ -n "$(git config user.name || true)" ] && [ -n "$(git config user.email || true)" ] \
  || say "WARNING: git user.name or user.email is not set. Set them before you commit."

# ---- 6. Tests ----------------------------------------------------------------
say ""
say "Running pytest (G0.5). Read the skip reasons. A skipped gate has not passed."
set +e
python -m pytest -q -rs
status=$?
set -e
say ""
say "pytest exit code: $status"
exit "$status"
