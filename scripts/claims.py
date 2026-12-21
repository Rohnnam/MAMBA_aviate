#!/usr/bin/env python
"""P11.4 (DEC-89). Sets the status of each claim from Table P11-A of the PLAN, from the records of the phases. Run in the repository root:

    python scripts/claims.py [--root DIR] [--write PATH] [--check README.md]

The table P11-A, as in the PLAN:
  1 Probe bench:        SUPPORTED if G6.1 passed; NOT SUPPORTED if FB6.1 applied.
  2 Collateral erasure: SUPPORTED if CR and CE are defined for 3 or more variants; PARTIAL for 1 or 2; NOT SUPPORTED for 0.
  3 Real-data audit:    SUPPORTED if recall >= CLAIM3_RECALL_MIN and false alarm <= CLAIM3_FALSE_ALARM_MAX (R8.1); PARTIAL if one of the two; NOT SUPPORTED if none, or FB8.1 applied.
  4 Service:            SUPPORTED if G10.4 passed; NOT SUPPORTED if it failed.
The value of Rule C1 is a finding and does not change Claim 1.

--check README.md: the README has a block between the lines '<!-- claims:begin -->' and '<!-- claims:end -->' with one table row per claim,
'| 1 | name | STATUS |'. G11.2 passes if the four statuses equal the ones computed here. Exit codes: 0 ok, 1 a stop or a difference.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

STATUSES = ("SUPPORTED", "PARTIAL", "NOT SUPPORTED")
NAMES = {1: "Probe bench", 2: "Collateral erasure", 3: "Real-data audit", 4: "Service"}
DEFAULT_RECALL_MIN, DEFAULT_FALSE_ALARM_MAX = 0.75, 0.25
BEGIN, END = "<!-- claims:begin -->", "<!-- claims:end -->"
ROW = re.compile(r"^\|\s*([1-4])\s*\|[^|]*\|\s*(NOT SUPPORTED|SUPPORTED|PARTIAL)\s*\|\s*$")


class Stop(Exception):
    pass


def load(root, rel):
    p = Path(root) / rel
    if not p.is_file():
        raise Stop(f"{rel} is missing.")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        raise Stop(f"{rel} is not JSON ({e}).")


def need(d, rel, *keys):
    v = d
    for k in keys:
        if not isinstance(v, dict) or k not in v:
            raise Stop(f"{rel} has no key {'.'.join(keys)}.")
        v = v[k]
    return v


def find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, key)
            if r is not None:
                return r
    return None


def constants(root):
    """CLAIM3_RECALL_MIN and CLAIM3_FALSE_ALARM_MAX from the first configs/*.yaml that holds both; else the PLAN values (0.75 and 0.25)."""
    rec, fa, src = DEFAULT_RECALL_MIN, DEFAULT_FALSE_ALARM_MAX, "the PLAN values"
    try:
        import yaml
    except ImportError:
        return rec, fa, src
    for p in sorted((Path(root) / "configs").glob("*.yaml")):
        try:
            y = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        r, f = find_key(y, "CLAIM3_RECALL_MIN"), find_key(y, "CLAIM3_FALSE_ALARM_MAX")
        if isinstance(r, (int, float)) and isinstance(f, (int, float)):
            return float(r), float(f), f"configs/{p.name}"
    return rec, fa, src


def claim1(root):
    rel = "docs/results/PB_checks.json"
    d = load(root, rel)
    g61 = need(d, rel, "g61", "pass")
    if g61 is True:
        return "SUPPORTED", "G6.1 passed (S1 to S4 gave the expected results)", [rel]
    return "NOT SUPPORTED", "G6.1 did not pass, so FB6.1 applies", [rel]


def claim2(root):
    rel = "docs/results/ER1.json"
    d = load(root, rel)
    n_rows = need(d, rel, "claim2", "n_rows")
    n_def = need(d, rel, "claim2", "n_cr_and_ce_defined")
    written = need(d, rel, "claim2", "status_table_p11a_as_written")
    st = "SUPPORTED" if n_def >= 3 else ("PARTIAL" if n_def >= 1 else "NOT SUPPORTED")
    if written != st:
        raise Stop(f"{rel} says claim 2 is {written!r} for {n_def} variants; Table P11-A gives {st!r}.")
    return st, f"CR and CE are defined for {n_def} of {n_rows} variants (Table P11-A as written; the added CR_null and CE_null columns are not used)", [rel]


def claim3(root):
    rel = "docs/results/R8_1.json"
    d = load(root, rel)
    w = need(d, rel, "widened")
    n_inst = need(d, rel, "n_instances")
    excluded = need(w, rel + " widened", "excluded")
    included = n_inst - len(excluded)
    rec_min, fa_max, src = constants(root)
    if included < 2 or w.get("calibrated") is not True:
        return "NOT SUPPORTED", f"FB8.1 applies ({included} instances included, calibrated {w.get('calibrated')})", [rel]
    rec, fa = w.get("recall_shortcut"), w.get("false_alarm_rate_genuine")
    ok_rec = rec is not None and rec >= rec_min
    ok_fa = fa is not None and fa <= fa_max
    st = "SUPPORTED" if (ok_rec and ok_fa) else ("PARTIAL" if (ok_rec or ok_fa) else "NOT SUPPORTED")
    fmt = lambda x: "none" if x is None else f"{x:g}"
    why = (f"recall {fmt(rec)} on the shortcut instances ({'meets' if ok_rec else 'is below'} the minimum {rec_min:g}); "
           f"false alarm {fmt(fa)} on the genuine instances ({'meets' if ok_fa else 'is above'} the maximum {fa_max:g}); {included} of {n_inst} instances included, locked (widened) grids; limits from {src}")
    return st, why, [rel]


def claim4(root):
    rel = "docs/results/P10E_e2e_cpu.json"
    d = load(root, rel)
    ok = (need(d, rel, "passed") is True and need(d, rel, "git", "tracked_files_clean") is True and need(d, rel, "git", "git_dir") is True
          and need(d, rel, "variant") == "cpu" and need(d, rel, "mode") == "compose")
    n = len(d.get("checks", []))
    extra = ""
    rel2 = "docs/results/P10I_e2e_cpu.json"
    if (Path(root) / rel2).is_file():
        d2 = load(root, rel2)
        extra = f"; a later run ({rel2}, {len(d2.get('checks', []))} checks) {'passed' if d2.get('passed') is True else 'did NOT pass'}"
    srcs = [rel]
    status_row = None
    sp = Path(root) / "STATUS.md"
    if sp.is_file():
        for ln in sp.read_text(encoding="utf-8").split("\n"):
            if ln.startswith("| G10.4 |"):
                status_row = [c.strip() for c in ln.strip().strip("|").split("|")]
        if status_row and len(status_row) > 2 and status_row[2] != "PASS" and ok:
            raise Stop(f"{rel} passed but the row G10.4 of STATUS.md says {status_row[2]!r}.")
    if ok:
        return "SUPPORTED", f"G10.4 passed: the end-to-end check, CPU variant, compose, fresh git clone, tracked files clean, {n} checks passed{extra}; G10.5 (GPU image) is not part of this and is recorded as skipped", srcs
    return "NOT SUPPORTED", f"G10.4 did not pass ({rel}: passed {d.get('passed')})", srcs


def compute(root="."):
    out = []
    for n, f in ((1, claim1), (2, claim2), (3, claim3), (4, claim4)):
        st, why, srcs = f(root)
        out.append({"claim": n, "name": NAMES[n], "status": st, "reason": why, "sources": srcs})
    return out


def table(claims):
    rows = ["| Claim | Name | Status |", "|---|---|---|"] + [f"| {c['claim']} | {c['name']} | {c['status']} |" for c in claims]
    return "\n".join(rows)


def readme_statuses(text):
    if BEGIN not in text or END not in text or text.index(BEGIN) > text.index(END):
        raise Stop(f"the README has no block between {BEGIN} and {END}.")
    block = text[text.index(BEGIN) + len(BEGIN):text.index(END)]
    got = {}
    for ln in block.split("\n"):
        m = ROW.match(ln.strip())
        if m:
            n = int(m.group(1))
            if n in got:
                raise Stop(f"the README block has two rows for claim {n}.")
            got[n] = m.group(2)
    if sorted(got) != [1, 2, 3, 4]:
        raise Stop(f"the README block has rows for claims {sorted(got)}, expected 1, 2, 3, 4.")
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--write", default=None)
    ap.add_argument("--check", default=None, help="the README to compare with")
    a = ap.parse_args(argv)
    try:
        claims = compute(a.root)
    except Stop as e:
        print(f"STOP: {e}")
        return 1
    print(table(claims))
    for c in claims:
        print(f"claim {c['claim']} {c['status']}: {c['reason']}")
    if a.write:
        Path(a.write).write_text(json.dumps({"schema": "p11_claims/1", "decision": "DEC-89", "claims": claims}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if a.check:
        try:
            got = readme_statuses(Path(a.check).read_text(encoding="utf-8"))
        except (Stop, OSError) as e:
            print(f"G11.2 FAIL: {e}")
            return 1
        diff = [f"claim {c['claim']}: README {got[c['claim']]}, claims.py {c['status']}" for c in claims if got[c["claim"]] != c["status"]]
        for d in diff:
            print(f"FAIL: {d}")
        print("G11.2 " + ("PASS" if not diff else "FAIL"))
        return 0 if not diff else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
