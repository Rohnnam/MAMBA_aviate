"""Frozen copy of the decision records at lock-P9 (DEC-73).

docs/decisions.md must start with the bytes of docs/decisions_P9_frozen.md (DEC-01 to DEC-73). That file must start with the bytes of
docs/decisions_P8b_frozen.md (DEC-01 to DEC-67). New records go at the end of docs/decisions.md (from DEC-74). An old record changes only by the unlock procedure (PLAN 5.3).
When locks/P9.sha256 exists it must list the PLAN's files of the P9 lock and no binary file. The numbers that DEC-73 quotes must be those of the records.
The header comments of the two yaml files must be the rewritten ones (DEC-73 (c)). The self-tests show that the check sees a changed record.
"""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "docs" / "decisions.md"
FROZEN_P8B = ROOT / "docs" / "decisions_P8b_frozen.md"
FROZEN_P9 = ROOT / "docs" / "decisions_P9_frozen.md"
LOCK = ROOT / "locks" / "P9.sha256"
G1 = ROOT / "docs" / "results" / "G1.md"
CONF = ROOT / "docs" / "results" / "P9_conformal.json"
NTSB = ROOT / "docs" / "results" / "P9_ntsb.json"
G91 = ROOT / "docs" / "results" / "P9_g91.json"
SCORES = ROOT / "docs" / "results" / "P9_issue_scores.json"
CAL = ROOT / "grounding" / "calibration.json"
MAP = ROOT / "grounding" / "issue_map.yaml"
ENV = ROOT / "grounding" / "envelopes_c172s.yaml"
REAL_RULE = "cessna172_fixed_gear_family/1"


def starts_with_frozen(live: bytes, frozen: bytes) -> bool:
    return len(frozen) > 0 and live.startswith(frozen)


def record_numbers(text: str):
    return [int(n) for n in re.findall(r"^## DEC-(\d+)\s*$", text, flags=re.M)]


def locked_paths(text: str):
    out = []
    for line in text.splitlines():
        m = re.match(r"^[0-9a-fA-F]{64}[ \t]+\*?(.+)$", line.strip())
        if m:
            out.append(m.group(1).strip())
    return out


def record(text: str, number: int) -> str:
    start = text.index(f"## DEC-{number}\n")
    nxt = re.search(r"^## DEC-\d+\s*$", text[start + 5:], flags=re.M)
    return text[start:] if nxt is None else text[start:start + 5 + nxt.start()]


def f4(x):
    return f"{x:.4f}"


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


def _is_real_run() -> bool:
    """True where the records are those of the real P9 runs (the stand-in repository of the rehearsal has made-up ones)."""
    try:
        return json.loads(NTSB.read_text(encoding="utf-8"))["rule"]["id"] == REAL_RULE
    except Exception:
        return False


REAL = _is_real_run()
needs_real = pytest.mark.skipif(not REAL, reason="the records of the real P9 runs are not here")


def dec73() -> str:
    return record(FROZEN_P9.read_text(encoding="utf-8"), 73)


def test_live_decisions_start_with_the_p9_frozen_text():
    assert starts_with_frozen(LIVE.read_bytes(), FROZEN_P9.read_bytes())


def test_p9_frozen_text_starts_with_the_p8b_frozen_text():
    assert starts_with_frozen(FROZEN_P9.read_bytes(), FROZEN_P8B.read_bytes())


def test_p9_frozen_text_ends_with_the_records_dec_68_to_dec_73_once_each():
    numbers = record_numbers(FROZEN_P9.read_text(encoding="utf-8"))
    assert numbers[-6:] == [68, 69, 70, 71, 72, 73]
    assert all(numbers.count(n) == 1 for n in range(68, 74))


def test_p9_frozen_text_ends_with_a_newline():
    assert FROZEN_P9.read_bytes().endswith(b"\n")


def test_dec_73_records_the_lock_the_reading_and_the_header_comments():
    rec = dec73()
    for s in ("lock-P9", "docs/results/G1.md", "It changes no window, class code, rule or number", "(c) The header comments of two files", "Only comment lines are rewritten",
              "the only lines of G1.md that change are the two file hashes in its section 9", "P9.3, P9.4:", "docs/decisions_P9_frozen.md", "tests/test_p9_lock.py",
              "The user was told and may overrule", "`verified: true` means that the user looked at the POH page named in the entry and found the system of the class on it",
              "were not validated", "classes 13 and 14 have no code", "145 VAL cycles", "not HOLDOUT numbers"):
        assert s in rec, s


def test_dec_73_names_the_scripts_that_must_not_run_again():
    rec = dec73()
    for s in ("(e) Do not run after the lock", "bash scripts/run_p9b.sh", "bash scripts/run_p9c2.sh", "python -m grounding.g91", "python -m grounding.issue_scores",
              "python -m grounding.calibrate", "python -m grounding.ntsb_counts", "python -m grounding.g1 without --check", "python -m grounding.g1 --check", "sha256sum -c locks/P9.sha256"):
        assert s in rec, s


def test_the_numbers_that_dec_73_quotes_from_the_conformal_record_are_those_of_the_record():
    rec = dec73()
    c = json.loads(CONF.read_text(encoding="utf-8"))
    r = c["ncmapss_eval_R9_1"]
    ng = c["ngafid_leave_one_fold_out_dev"]
    lac, aps = ng["lac_binary"], ng["aps_issue"]
    by = {p["class"]: p for p in aps["per_class"]}
    toks = [f4(r["coverage_eval"]), f3(r["target_coverage"]), str(r["n_eval"]), f3(r["mean_interval_width"]), "units " + ", ".join(str(u) for u in r["eval_units"])]
    toks += [f4(u["coverage"]) for u in r["per_unit"]]
    toks += [f4(min(u["coverage"] for u in r["per_unit"])) + " to " + f4(max(u["coverage"] for u in r["per_unit"]))]
    toks += [f4(lac["pooled"]["coverage"]), pct(lac["pooled"]["both_rate"]), f4(aps["pooled"]["coverage"]), f3(aps["pooled"]["mean_size"])]
    toks += [f4(min(p["coverage"] for p in lac["per_fold"])) + " to " + f4(max(p["coverage"] for p in lac["per_fold"])),
             f4(min(p["coverage"] for p in aps["per_fold"])) + " to " + f4(max(p["coverage"] for p in aps["per_fold"]))]
    toks += [f"class 6 {f4(by[6]['coverage'])}", f"class 10 {f4(by[10]['coverage'])}", f"{f3(by[10]['n'] / aps['pooled']['n'])} ({by[10]['n']} of {aps['pooled']['n']})"]
    for tok in toks:
        assert tok in rec, tok


@needs_real
def test_the_numbers_that_dec_73_quotes_from_the_ntsb_record_are_those_of_the_record():
    rec = dec73()
    nt = json.loads(NTSB.read_text(encoding="utf-8"))
    rule, db = nt["rule"], nt["database"]
    assert f"{rule['n_aircraft_records']} aircraft records in {rule['n_events']} events" in rec
    assert rule["id"] in rec and str(db["zip_member_date"])[:10] in rec and str(db["downloaded"])[:10] in rec
    assert f"events {db['event_years_in_file'][0]} to {db['event_years_in_file'][1]}" in rec
    per_class = [c["n_events"] for c in sorted(nt["classes"], key=lambda c: c["target_class"])]
    assert "events per class 1 to 19: " + ", ".join(str(n) for n in per_class) in rec
    # the classes whose count changes under another reading of the rule: 2, 3, 4, 6 and 8, and no other class
    rows = [per_class] + [list(s["events_per_class"]) for s in nt["sensitivity_to_the_rule"].values()]
    changed = [k for k in range(len(per_class)) if len({row[k] for row in rows}) > 1]
    assert [k + 1 for k in changed] == [2, 3, 4, 6, 8], [k + 1 for k in changed]
    assert "classes 2, 3, 4, 6 and 8 change and no other class changes" in rec


@needs_real
def test_the_gate_numbers_and_the_head_accuracy_that_dec_73_quotes_are_those_of_the_records():
    rec = dec73()
    cells = json.loads(G91.read_text(encoding="utf-8"))["cells"]
    cov = [c["mean_coverage"] for c in cells]
    assert f"{len(cells)} cells, mean coverage {f4(min(cov))} to {f4(max(cov))}" in rec
    tops = [p["issue_head_on_before_flights"]["top1_accuracy"] for p in json.loads(SCORES.read_text(encoding="utf-8"))["per_fold"]]
    assert f"top-1 accuracy on the before-flights is {min(tops):.2f} to {max(tops):.2f} by fold" in rec
    assert json.loads(CAL.read_text(encoding="utf-8"))["ncmapss_rul"]["n_cal"] == 145
    assert "G9.4 PASS: 26 passed" in rec and "26 passed" in G1.read_text(encoding="utf-8")


def test_the_header_comments_of_the_two_yaml_files_are_the_rewritten_ones():
    m, e = MAP.read_text(encoding="utf-8"), ENV.read_text(encoding="utf-8")
    assert "P9.3 is done (DEC-72, DEC-73)" in m and "STATUS OF THIS FILE: DRAFT" not in m and "Every entry has `verified: false`" not in m
    assert "DEC-72, DEC-73" in e and "This file holds NO limit values yet" not in e and "Claude does not enter or" not in e


@pytest.mark.skipif(not LOCK.is_file(), reason="locks/P9.sha256 is written by the lock commit; this test is part of the commit before it")
def test_lock_file_lists_the_plan_files_and_no_binary_file():
    paths = locked_paths(LOCK.read_text(encoding="utf-8"))
    for p in ("docs/results/G1.md", "grounding/issue_map.yaml", "grounding/envelopes_c172s.yaml", "grounding/conformal.py", "grounding/g1.py", "grounding/ntsb_counts.json",
              "grounding/calibration.json", "docs/results/P9_conformal.json", "docs/results/P9_ntsb.json", "docs/results/P9_g91.json", "docs/results/P9_issue_scores.json",
              "docs/results/P9_issue_scores.sha256", "scripts/run_p9b.sh", "scripts/run_p9c2.sh", "docs/decisions_P9_frozen.md", "tests/test_p9_lock.py", "tests/test_p9d_g1.py"):
        assert p in paths, p
    assert not [p for p in paths if p.endswith((".pt", ".npz"))]
    assert len(paths) == len(set(paths))


# ---- self-tests: the check must see a change ----


def test_self_appended_record_is_accepted():
    frozen = b"## DEC-1\nA\n\n## DEC-2\nB\n"
    assert starts_with_frozen(frozen + b"\n## DEC-3\nC\n", frozen)


def test_self_changed_old_record_is_refused():
    frozen = b"## DEC-1\nA\n\n## DEC-2\nB\n"
    assert not starts_with_frozen(b"## DEC-1\nA changed\n\n## DEC-2\nB\n\n## DEC-3\nC\n", frozen)


def test_self_an_empty_frozen_file_is_refused():
    assert not starts_with_frozen(b"## DEC-1\nA\n", b"")


def test_self_record_numbers_and_cut():
    text = "## DEC-1\nA\n\n## DEC-2\nB\n\n## DEC-3\nC\n"
    assert record_numbers(text) == [1, 2, 3]
    assert record(text, 2) == "## DEC-2\nB\n\n"


def test_self_locked_paths_reads_sha256sum_lines():
    text = "a" * 64 + "  grounding/x.py\n" + "b" * 64 + " *tests/y.py\nnot a line\n"
    assert locked_paths(text) == ["grounding/x.py", "tests/y.py"]
