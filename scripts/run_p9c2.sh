#!/usr/bin/env bash
# P9C-2 run: the NTSB event counts per issue class (DEC-71), R9.2. From the repository root:   bash scripts/run_p9c2.sh [--page-date YYYY-MM-DD]
#   1. checks (DEC-71 is in docs/decisions.md, the NTSB export and the issue map are there, P9 is not locked, free disk space).
#   2. python -m grounding.ntsb_counts: reads the four NTSB tables, applies the Cessna 172 rule and the ntsb_codes of grounding/issue_map.yaml,
#      writes grounding/ntsb_counts.json (event ids) and docs/results/P9_ntsb.json (counts, database date, sensitivity to the rule, unused nodes).
#   3. the record says ok, the hash in it is the hash of the counts file.
#   4. the two files are committed by explicit path. This is not the lock of P9.
# CPU only, no GPU, a few seconds to a minute. Reads data/raw/ntsb/tables/*.csv. Safe to run again: it is deterministic and stops with a note if the record is committed.
# --page-date is optional: the date that the NTSB download page showed for the file, as you read it. It is written to the record as typed.
set -uo pipefail
stop() { echo "STOP: $*"; exit 2; }
ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || stop "this is not a git repository. cd to the repository root first."
cd "$ROOT"
PY="${PY:-/opt/conda-envs/fleetstate/bin/python}"
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
OUTS="grounding/ntsb_counts.json docs/results/P9_ntsb.json"
MIN_FREE_GIB=1

for f in grounding/ntsb.py grounding/ntsb_explore.py grounding/ntsb_counts.py grounding/ntsb_codes_dec71.json grounding/issue_map.yaml; do
  [ -f "$f" ] || stop "$f is missing. Install package P9C-2 first."
done
git rev-parse -q --verify refs/tags/lock-P8b >/dev/null || stop "tag lock-P8b is missing."
if git rev-parse -q --verify refs/tags/lock-P9 >/dev/null; then stop "tag lock-P9 exists. grounding/ is locked."; fi
grep -q '^## DEC-71$' docs/decisions.md || stop "DEC-71 is not in docs/decisions.md. Install package P9C-2 first. (The counts are made only after DEC-71 is written: R8.)"
[ -f data/raw/ntsb/export_manifest.json ] || stop "data/raw/ntsb/export_manifest.json is missing. The export of P9A is needed (python -m grounding.ntsb export ...)."
for t in aircraft events Findings Events_Sequence; do
  [ -f "data/raw/ntsb/tables/$t.csv" ] || stop "data/raw/ntsb/tables/$t.csv is missing."
done
if git ls-files --error-unmatch -- docs/results/P9_ntsb.json >/dev/null 2>&1; then
  echo "The record docs/results/P9_ntsb.json is already committed. Not run again."
  exit 0
fi
free_kb="$(df -Pk . | awk 'NR==2{print $4}')"
[ "${free_kb:-0}" -ge $((MIN_FREE_GIB * 1024 * 1024)) ] || stop "less than $MIN_FREE_GIB GiB free on the disk of the repository (Ubuntu does not boot if / or /home is full). Nothing was written."

echo "== 1. counts  $(date -Iseconds)"
"$PY" -m grounding.ntsb_counts "$@" || stop "the counts command failed (exit $?). Nothing was committed. Send me the output above."
echo "== 2. the record says ok"
"$PY" - <<'PYEOF' || stop "the record does not say ok. Nothing was committed. Send me the output above."
import hashlib, json
r = json.load(open("docs/results/P9_ntsb.json", encoding="utf-8"))
c = open("grounding/ntsb_counts.json", "rb").read()
assert r["schema"] == "p9_ntsb/1" and r["ok"] is True, "the record does not say ok"
assert r["counts_file_sha256"] == hashlib.sha256(c).hexdigest(), "the hash of the counts file is not the one in the record"
cj = json.loads(c)
assert cj["schema"] == "ntsb_counts/1" and [x["target_class"] for x in cj["classes"]] == list(range(1, 20)), "the counts file does not hold the 19 classes in order"
assert [x["n_events"] for x in cj["classes"]] == [len(x["event_ids"]) for x in cj["classes"]], "n_events is not the number of event ids"
assert [x["n_events"] for x in r["classes"]] == [x["n_events"] for x in cj["classes"]], "the record and the counts file disagree"
assert r["database"]["zip_member_date"] and r["rule"]["n_events"] > 0, "no database date or no event selected"
print("record ok: 19 classes,", r["rule"]["n_events"], "events selected, database dated", r["database"]["zip_member_date"], "| codes that differ from DEC-71:", r["codes_differ_from_dec71"])
PYEOF
echo
echo "== 3. commit"
for f in $OUTS; do [ -f "$f" ] || stop "$f was not made. Nothing was committed."; done
git add -f -- $OUTS || stop "git add failed."
if git diff --cached --quiet -- $OUTS; then
  echo "records already committed."
else
  git commit -q -F - -- $OUTS <<MSG || stop "git commit failed."
P9.C2: NTSB event counts per issue class (Cessna 172 rule and codes of DEC-71), database date, sensitivity to the rule (R9.2)

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_017kdTdkSfid2YzhtokecZti
MSG
  git --no-pager log --oneline -1
fi
echo
echo "P9C-2 DONE. Paste back all of the text above. This is not the lock of P9."
