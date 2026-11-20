"""P9.6, second part (first step): read-only look at the NTSB tables that the export made, to draft the NTSB codes of the 19 issue classes.  (DEC-70 (b).)

    python -m grounding.ntsb_explore                  # prints, and also writes data/raw/ntsb/explore.txt (this package does not commit it)
    python -m grounding.ntsb_explore --min-events 3 --top-models 80 --top-occ 60

It reads aircraft, events, Findings and Events_Sequence from data/raw/ntsb/tables/ (written by python -m grounding.ntsb export) and prints COUNTS only:
  A  the model strings that contain "172" (any make), with the number of aircraft records, so that the rule "keep Cessna 172 models" (PLAN P9.6 step 3) can be
     written from what the file really holds (spelling variants, other makes, the retractable-gear model, and so on),
  B  the size of the EXPLORATION selection (make contains CESSNA, model contains 172; it is NOT the final rule) and the years of its events,
  C  how often each finding of the NTSB finding tree (category, subcategory, section, subsection, modifier) occurs in those events, with its numeric codes,
  D  the most common occurrence descriptions of those events.
It prints no name, address, registration, narrative or pilot detail, and it keeps none of the owner, operator or crew columns. It changes nothing in the repository.
It does not know any class of the issue map: the counts per class (R9.2) are made in the next package, after the user has read this output.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from grounding import ntsb

OUT_NAME = "explore.txt"
MAKE_WORD = "CESSNA"
MODEL_WORD = "172"
MARKER = re.compile(r"\s-\s([CF])$")
NEED = {
    "aircraft": ["ev_id", "Aircraft_Key", "acft_make", "acft_model"],
    "events": ["ev_id", "ev_year"],
    "Findings": ["ev_id", "Aircraft_Key", "finding_code", "finding_description", "category_no", "subcategory_no", "section_no", "subsection_no", "modifier_no"],
    "Events_Sequence": ["ev_id", "Aircraft_Key", "Occurrence_No", "Occurrence_Code", "Occurrence_Description"],
}
OPTIONAL = {"aircraft": ["acft_series"]}   # used when the table has it (the model may be written in acft_series and not in acft_model)
SKIP_SUB = "oper/perf/capability"     # the pilot-performance subtree of the Aircraft category: shown to level 2 only


def rows(path, cols):
    """Yield dicts with only the wanted columns (nothing else is kept). `cols` must all be in the header."""
    csv.field_size_limit(1 << 30)
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rd = csv.reader(f)
        head = next(rd)
        idx = {}
        for c in cols:
            if c not in head:
                raise ntsb.Stop(f"{Path(path).name} has no column {c!r}")
            idx[c] = head.index(c)
        for r in rd:
            yield {c: (r[i].strip() if i < len(r) else "") for c, i in idx.items()}


def table_path(man, out, name):
    t = ntsb._table(man, name)
    return Path(out) / t["file"]


def parse_description(desc):
    """(pieces, marker): the finding text split into its levels, and C, F or '' (the marker the NTSB prints after the last level)."""
    d = desc.strip()
    m = MARKER.search(d)
    mark = m.group(1) if m else ""
    if m:
        d = d[: m.start()]
    return tuple(p.strip() for p in d.split("-")), mark


def is_selected(make, model):
    """The EXPLORATION rule (not the final rule): the make contains CESSNA and the model contains 172, upper case, trimmed."""
    return MAKE_WORD in make.strip().upper() and MODEL_WORD in model.strip().upper()


def collect(man, out, top_models=60, top_occ=40, min_events=2):
    """Everything that is printed, as plain Python values."""
    for name, cols in NEED.items():
        have = ntsb._table(man, name)["columns"]
        miss = [c for c in cols if c not in have]
        if miss:
            raise ntsb.Stop(f"table {name!r} lacks the columns {miss}")
    res = {}
    # A and B: aircraft
    models = Counter()
    makes_of_172 = Counter()
    series_only = Counter()      # make contains CESSNA, "172" only in acft_series (not in acft_model): not in the exploration selection
    sel = set()
    n_air = 0
    have = ntsb._table(man, "aircraft")["columns"]
    acols = NEED["aircraft"] + [c for c in OPTIONAL["aircraft"] if c in have]
    res["has_series"] = "acft_series" in acols
    for r in rows(table_path(man, out, "aircraft"), acols):
        n_air += 1
        mk, md = r["acft_make"].upper(), r["acft_model"].upper()
        if MODEL_WORD in md:
            models[(mk, md)] += 1
            makes_of_172[mk] += 1
        elif res["has_series"] and MAKE_WORD in mk and MODEL_WORD in r["acft_series"].upper():
            series_only[(mk, md, r["acft_series"].upper())] += 1
        if is_selected(mk, md):
            sel.add((r["ev_id"], r["Aircraft_Key"]))
    res["n_aircraft_records"] = n_air
    res["models"] = models
    res["series_only"] = series_only
    res["makes_of_172"] = makes_of_172
    res["n_selected_aircraft"] = len(sel)
    sel_events = {k[0] for k in sel}
    res["n_selected_events"] = len(sel_events)
    years = Counter()
    for r in rows(table_path(man, out, "events"), NEED["events"]):
        if r["ev_id"] in sel_events:
            years[r["ev_year"]] += 1
    res["years"] = years
    # C: findings
    prefix_events = defaultdict(set)       # pieces[:L] -> set of (ev_id, Aircraft_Key)
    prefix_codes = {}                       # pieces[:L] -> numeric codes of the first row seen
    marker_rows = Counter()
    n_find = 0
    n_irregular = 0
    irregular = Counter()                   # finding texts that do not split into 5 levels (a hyphen inside a level, or a short path)
    sel_with_finding = set()
    for r in rows(table_path(man, out, "Findings"), NEED["Findings"]):
        k = (r["ev_id"], r["Aircraft_Key"])
        if k not in sel:
            continue
        n_find += 1
        pieces, mark = parse_description(r["finding_description"])
        marker_rows[mark or "(none)"] += 1
        if len(pieces) != 5:
            n_irregular += 1
            irregular[r["finding_description"]] += 1
        sel_with_finding.add(k)
        nums = [r["category_no"], r["subcategory_no"], r["section_no"], r["subsection_no"], r["modifier_no"]]
        for L in range(1, len(pieces) + 1):
            p = pieces[:L]
            prefix_events[p].add(k)
            prefix_codes.setdefault(p, ".".join(nums[:L]))
    res["n_findings_rows"] = n_find
    res["n_irregular"] = n_irregular
    res["irregular"] = irregular
    res["n_selected_with_finding"] = len(sel_with_finding)
    res["marker_rows"] = marker_rows
    res["prefix_counts"] = {p: len(s) for p, s in prefix_events.items()}
    res["prefix_codes"] = prefix_codes
    # D: occurrences
    occ = Counter()
    for r in rows(table_path(man, out, "Events_Sequence"), NEED["Events_Sequence"]):
        if (r["ev_id"], r["Aircraft_Key"]) in sel:
            occ[(r["Occurrence_Code"], r["Occurrence_Description"])] += 1
    res["occurrences"] = occ
    res["params"] = {"top_models": top_models, "top_occ": top_occ, "min_events": min_events}
    return res


def render(man, res):
    p = res["params"]
    L = []
    s = man["source"]
    L.append(f"NTSB export: {s['file']} ({s['bytes']} bytes, sha256 {s['sha256'][:16]}), downloaded {man['downloaded']}, zip member {s.get('zip_member')} dated {s.get('zip_member_date_time')}")
    L.append(f"aircraft records in the file: {res['n_aircraft_records']}")
    L.append("")
    L.append(f"A. model strings that contain {MODEL_WORD!r} (any make), upper-cased and trimmed: {sum(res['models'].values())} aircraft records, {len(res['models'])} distinct (make, model) pairs")
    L.append("   makes of these records: " + ", ".join(f"{m!r}: {n}" for m, n in res["makes_of_172"].most_common(15)))
    L.append(f"   the {min(p['top_models'], len(res['models']))} most common (make, model) pairs:")
    for (mk, md), n in res["models"].most_common(p["top_models"]):
        L.append(f"     {n:5d}  {md!r}  make {mk!r}  {'<- in the exploration selection' if is_selected(mk, md) else ''}".rstrip())
    shown = res["models"].most_common(p["top_models"])
    hidden = len(res["models"]) - len(shown)
    if hidden > 0:
        L.append(f"   not shown: the {hidden} rarest pairs, {sum(res['models'].values()) - sum(n for _, n in shown)} records (--top-models shows more)")
    if res["has_series"]:
        L.append(f"   Cessna records whose acft_model has no {MODEL_WORD!r} but whose acft_series has: {sum(res['series_only'].values())} records, {len(res['series_only'])} distinct (make, model, series); these are NOT in the selection below. The {min(p['top_models'], len(res['series_only']))} most common:")
        for (mk, md, se), n in res["series_only"].most_common(p["top_models"]):
            L.append(f"     {n:5d}  model {md!r}  series {se!r}  make {mk!r}")
    else:
        L.append("   (the aircraft table has no acft_series column, so records that carry the 172 only there cannot be looked at)")
    L.append("")
    L.append(f"B. EXPLORATION selection (make contains {MAKE_WORD}, model contains {MODEL_WORD}; NOT the final rule): {res['n_selected_aircraft']} aircraft records in {res['n_selected_events']} events")
    L.append("   events per year: " + ", ".join(f"{y}: {n}" for y, n in sorted(res["years"].items())))
    L.append("")
    L.append(f"C. finding tree of the selection: {res['n_findings_rows']} finding rows in {res['n_selected_with_finding']} aircraft records; {res['n_irregular']} rows whose text does not split into 5 levels")
    for d, n in res["irregular"].most_common(10):
        L.append(f"     irregular text ({n} rows): {d!r}")
    L.append("   marker after the last level (C = cause, F = factor, none): " + ", ".join(f"{m}: {n}" for m, n in res["marker_rows"].most_common()))
    L.append(f"   each line: level, text of the levels, events = number of aircraft records, codes = category.subcategory.section.subsection.modifier as far as the level goes. Lines with fewer than {p['min_events']} records are left out (levels 1 are all shown).")
    pc, codes = res["prefix_counts"], res["prefix_codes"]
    cats = sorted({k[0] for k in pc if len(k) == 1})
    for c in cats:
        L.append(f"   L1 {c}   events={pc[(c,)]}   codes={codes[(c,)]}")
    for k in sorted(k for k in pc if len(k) == 2):
        if pc[k] >= p["min_events"]:
            L.append(f"   L2   {' | '.join(k)}   events={pc[k]}   codes={codes[k]}")
    L.append("   the Aircraft category in detail (levels 3 to 5; the subtree " + repr(SKIP_SUB) + " is left at level 2):")
    for k in sorted(k for k in pc if len(k) >= 3 and k[0] == "Aircraft" and SKIP_SUB not in k[1]):
        if pc[k] >= p["min_events"]:
            L.append(f"   L{len(k)}   {' | '.join(k)}   events={pc[k]}   codes={codes[k]}")
    L.append("")
    L.append(f"D. occurrence descriptions of the selection (rows; the {min(p['top_occ'], len(res['occurrences']))} most common of {len(res['occurrences'])}):")
    for (code, desc), n in res["occurrences"].most_common(p["top_occ"]):
        L.append(f"     {n:5d}  {code}  {desc!r}")
    return L


def explore(out=ntsb.DEFAULT_OUT, top_models=60, top_occ=40, min_events=2, file=None, write=True):
    out = Path(out)
    man = ntsb.load_manifest(out)
    res = collect(man, out, top_models, top_occ, min_events)
    lines = render(man, res)
    text = "\n".join(lines) + "\n"
    print(text, end="", file=file or sys.stdout)
    if write:
        (out / OUT_NAME).write_text(text, encoding="utf-8")
        print(f"written: {out / OUT_NAME} (not committed)", file=file or sys.stdout)
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m grounding.ntsb_explore", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ntsb.DEFAULT_OUT))
    ap.add_argument("--top-models", type=int, default=60)
    ap.add_argument("--top-occ", type=int, default=40)
    ap.add_argument("--min-events", type=int, default=2)
    a = ap.parse_args(argv)
    try:
        explore(a.out, a.top_models, a.top_occ, a.min_events)
    except ntsb.Stop as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
