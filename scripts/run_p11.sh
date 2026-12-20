#!/usr/bin/env bash
# P11.1 (DEC-88). The commands of the one-time HOLDOUT evaluation. Run from anywhere inside the repository.
#   bash scripts/run_p11.sh check    read-only checks (no flight is read)
#   bash scripts/run_p11.sh dry      the checks, then the whole job on 300 DEV flights. NOT a result. Writes runs/P11_dryrun/ only.
#   bash scripts/run_p11.sh real     the one real run on the HOLDOUT, after a typed confirmation; then the three result files and STATUS.md are committed by explicit path.
#   bash scripts/run_p11.sh commit   only the commit (if the run finished and the commit failed).
# A run that was cut off is finished by the same command. A finished run is never run again (R7, R8; a defect found afterwards is FB11.1).
set -uo pipefail
stop() { echo "STOP: $*"; exit 1; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
FILES="docs/results/P11_holdout.json docs/results/P11_holdout.md docs/results/P11_holdout_flights.csv STATUS.md"

do_commit() {
  [ -f docs/results/P11_holdout.json ] || stop "docs/results/P11_holdout.json does not exist: there is nothing to commit."
  "$PY" scripts/p11_record.py done || stop "STATUS.md could not be updated."
  git add -- $FILES
  bad=""
  for p in $(git diff --cached --name-only); do
    case " $FILES " in *" $p "*) ;; *) bad="$bad $p" ;; esac
  done
  [ -z "$bad" ] || { git reset -q; stop "files that do not belong to this commit are staged:$bad. Unstaged again. Send me the output."; }
  [ -n "$(git diff --cached --name-only)" ] || { echo "nothing to commit: the result files are committed already."; return 0; }
  MSG="$(mktemp)"
  cat > "$MSG" <<'EOF'
P11.1: HOLDOUT evaluation of the final F* and A0 (one time, DEC-88)

docs/results/P11_holdout.json, P11_holdout.md, P11_holdout_flights.csv, STATUS.md (P11.1 DONE, R11.1).
One seed, no spread (AMD-3). The HOLDOUT was opened once.

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
EOF
  git commit -q -F "$MSG" && git --no-pager log --oneline -1 || stop "the commit failed. The result files are on disk. Send me the output."
  rm -f "$MSG"
}

case "${1:-}" in
  check)
    "$PY" scripts/p11_holdout.py --check ;;
  dry)
    "$PY" scripts/p11_holdout.py --check || exit 1
    mkdir -p runs/P11_dryrun
    "$PY" scripts/p11_holdout.py --dry-run 2>&1 | tee runs/P11_dryrun/dry_run.log
    exit "${PIPESTATUS[0]}" ;;
  real)
    [ -z "$(git status --porcelain --untracked-files=no)" ] || stop "tracked files have changes. The result commit needs a clean tracked tree. Send me 'git --no-pager status --short'."
    if [ -f docs/results/P11_holdout.json ]; then
      stop "docs/results/P11_holdout.json exists: the HOLDOUT was evaluated already and is not opened again. If the result files are not committed yet, run: bash scripts/run_p11.sh commit"
    fi
    [ -f runs/P11_dryrun/dry_run.json ] || stop "runs/P11_dryrun/dry_run.json is missing. Run: bash scripts/run_p11.sh dry"
    echo "This opens the HOLDOUT. It is done once. The result is reported whatever it is (R7, R8)."
    if [ -f runs/P11_holdout/attempt.json ]; then echo "An attempt record exists: this finishes the run that was cut off."; fi
    printf 'Type OPEN to go on: '
    read -r ans < /dev/tty || stop "no terminal to read the confirmation from."
    [ "$ans" = "OPEN" ] || stop "not confirmed. Nothing was opened."
    mkdir -p runs/P11_holdout
    "$PY" scripts/p11_holdout.py --run --open-holdout-once 2>&1 | tee -a runs/P11_holdout/run.log
    rc="${PIPESTATUS[0]}"
    [ "$rc" -eq 0 ] || stop "the run did not finish (exit $rc). Nothing is committed. Send me the output; the caches are kept and the same command finishes the run."
    do_commit ;;
  commit)
    do_commit ;;
  *)
    sed -n '2,8p' "$0"; exit 1 ;;
esac
