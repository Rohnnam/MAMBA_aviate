"""P9.6 steps 3 to 5 and R9.2: how many Cessna 172 events in the NTSB file involve the same system as each issue class.  (DEC-71.)

    python -m grounding.ntsb_counts                       # writes grounding/ntsb_counts.json and docs/results/P9_ntsb.json (does not commit)
    python -m grounding.ntsb_counts --page-date 2026-11-01   # optional: the date the NTSB page shows for the file, recorded as typed

What it does (all read-only on the tables of data/raw/ntsb; the codes of each class are read from grounding/issue_map.yaml):
  1. keeps the aircraft records that the Cessna 172 rule of DEC-71 (a) selects (make and model strings; not the first-guess rule of the explore command);
  2. for each of the 19 classes, counts the distinct events (ev_id) of those records that have a finding row or an occurrence row matching one of the codes
     of the class: "F:<prefix>" is a prefix of the numeric finding code category.subcategory.section.subsection.modifier (for example F:01.05.85.30),
     "O:<nnn>" is the occurrence number, the last 3 digits of Occurrence_Code (for example O:340). A class with no code has the count 0 (DEC-71 (c));
  3. writes the counts WITH the database date (the .mdb date inside avall.zip, the download date, and the page date if you give it) and the years that the
     file covers; the event ids go to grounding/ntsb_counts.json (CONTEXT 10.3), the counts, the sensitivity to the rule and the nodes that no class uses go to
     docs/results/P9_ntsb.json (R9.2).
The counts say how many events involve the same NTSB system node. They do not say how often that part issue happened, and classes that share a node
share the count. NTSB precedent is context for a flag, not evidence for it (CONTEXT 10.3).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from grounding import issue_map as im
from grounding import ntsb
from grounding.ntsb_explore import rows, table_path

ROOT = Path(__file__).resolve().parents[1]
COUNTS_FILE = "grounding/ntsb_counts.json"
RECORD_FILE = "docs/results/P9_ntsb.json"
CODES_FILE = "grounding/ntsb_codes_dec71.json"
MAP_FILE = "grounding/issue_map.yaml"
SCHEMA_COUNTS = "ntsb_counts/1"
SCHEMA_RECORD = "p9_ntsb/1"
RULE_ID = "cessna172_fixed_gear_family/1"
LABEL = "NTSB precedent is context for the flag, not evidence for it (CONTEXT 10.3). A count says how many Cessna 172 events involve the same NTSB system node."
NEED = {
    "aircraft": ["ev_id", "Aircraft_Key", "acft_make", "acft_model"],
    "events": ["ev_id", "ev_year"],
    "Findings": ["ev_id", "Aircraft_Key", "finding_description", "category_no", "subcategory_no", "section_no", "subsection_no", "modifier_no"],
    "Events_Sequence": ["ev_id", "Aircraft_Key", "Occurrence_Code"],
}
FINDING_CODE = re.compile(r"^F:\d{2}(?:\.\d{2}){0,4}$")
OCC_CODE = re.compile(r"^O:\d{3}$")

# ---- the Cessna 172 rule of DEC-71 (a) and the variants that are only reported -------------------------------------------------------------------------
PRIMARY_MODEL = re.compile(r"(?:C|CE)?F?172(?:SP|[A-Z])?")                  # 172, 172A..172S, 172SP, F172, F172N, C172, CE172M
WIDE_MODEL = re.compile(r"(?:C|CE)?(?:FR|F|R|P)?172(?:[A-Z]{1,2})?")        # everything that is named 172: adds 172RG, 172XP, R172K, FR172, P172D
RG_MODEL = re.compile(r"(?:C|CE)?172RG")


def norm_model(model):
    """Upper case, the word CESSNA taken out, spaces and hyphens taken out: '172 - S' -> '172S', 'CE-172M' -> 'CE172M'."""
    return re.sub(r"[\s\-]", "", str(model).upper().replace("CESSNA", ""))


def make_ok(make, model, textron=True):
    mk = str(make).strip().upper()
    return "CESSNA" in mk or "CESSNA" in str(model).upper() or (textron and mk.startswith("TEXTRON AVIATION"))


def sel_first_guess(make, model):
    """The exploration rule of the explore command (not used for the counts): make contains CESSNA and the model contains 172."""
    return "CESSNA" in str(make).strip().upper() and "172" in str(model).strip().upper()


def sel_primary(make, model):
    return make_ok(make, model) and PRIMARY_MODEL.fullmatch(norm_model(model)) is not None


VARIANTS = {
    "primary": ("DEC-71 (a): the fixed-gear 172 family, Cessna, Cessna Aircraft and Textron Aviation makes", sel_primary),
    "without_textron": ("primary, but not the Textron Aviation makes",
                        lambda mk, md: make_ok(mk, md, textron=False) and PRIMARY_MODEL.fullmatch(norm_model(md)) is not None),
    "plus_reims": ("primary and the REIMS-make F172 and F172N models (Reims-built; the make text does not say Cessna)",
                   lambda mk, md: sel_primary(mk, md) or (str(mk).strip().upper().startswith("REIMS") and PRIMARY_MODEL.fullmatch(norm_model(md)) is not None)),
    "plus_172RG": ("primary and the retractable-gear 172RG",
                   lambda mk, md: make_ok(mk, md) and (PRIMARY_MODEL.fullmatch(norm_model(md)) is not None or RG_MODEL.fullmatch(norm_model(md)) is not None)),
    "all_named_172": ("every model named 172: primary and 172RG, 172XP, R172, R172K, FR172, P172D",
                      lambda mk, md: make_ok(mk, md) and WIDE_MODEL.fullmatch(norm_model(md)) is not None),
    "first_guess": ("the exploration rule: make contains CESSNA and the model contains 172", sel_first_guess),
}


# ---- reading --------------------------------------------------------------------------------------------------------------------------------------------
def finding_code(r):
    parts = [r["category_no"], r["subcategory_no"], r["section_no"], r["subsection_no"], r["modifier_no"]]
    while parts and parts[-1] == "":
        parts.pop()
    return ".".join(parts)


def load(man, out):
    """The four tables as plain Python values (only the columns of NEED are kept)."""
    for name, cols in NEED.items():
        have = ntsb._table(man, name)["columns"]
        miss = [c for c in cols if c not in have]
        if miss:
            raise ntsb.Stop(f"table {name!r} lacks the columns {miss}")
    t = {"aircraft": [], "years": {}, "findings": [], "occ": []}
    for r in rows(table_path(man, out, "aircraft"), NEED["aircraft"]):
        t["aircraft"].append((r["ev_id"], r["Aircraft_Key"], r["acft_make"], r["acft_model"]))
    for r in rows(table_path(man, out, "events"), NEED["events"]):
        t["years"][r["ev_id"]] = r["ev_year"]
    for r in rows(table_path(man, out, "Findings"), NEED["Findings"]):
        t["findings"].append((r["ev_id"], r["Aircraft_Key"], finding_code(r), r["finding_description"]))
    for r in rows(table_path(man, out, "Events_Sequence"), NEED["Events_Sequence"]):
        t["occ"].append((r["ev_id"], r["Aircraft_Key"], r["Occurrence_Code"].strip()))
    return t


# ---- counting -------------------------------------------------------------------------------------------------------------------------------------------
def check_codes(entries):
    """Every code is 'F:' + a numeric finding prefix or 'O:' + 3 digits. Raises Stop on anything else."""
    for i, e in enumerate(entries, start=1):
        for c in e["ntsb_codes"]:
            if not (FINDING_CODE.match(c) or OCC_CODE.match(c)):
                raise ntsb.Stop(f"entry {i} ({e['class']!r}): the code {c!r} is neither 'F:' plus a finding prefix (for example F:01.05.85.30) nor 'O:' plus 3 digits")


def code_matches(code, prefix):
    return code == prefix or code.startswith(prefix + ".")


def select(aircraft, fn):
    return {(ev, key) for ev, key, mk, md in aircraft if fn(mk, md)}


def class_events(entries, sel, findings, occ):
    """[(set of ev_id)] per class, in class order."""
    fcodes = [[c[2:] for c in e["ntsb_codes"] if c.startswith("F:")] for e in entries]
    ocodes = [{c[2:] for c in e["ntsb_codes"] if c.startswith("O:")} for e in entries]
    res = [set() for _ in entries]
    for ev, key, code, _ in findings:
        if (ev, key) not in sel:
            continue
        for k, pref in enumerate(fcodes):
            if any(code_matches(code, p) for p in pref):
                res[k].add(ev)
    for ev, key, oc in occ:
        if (ev, key) not in sel:
            continue
        num = oc[-3:]
        for k, nums in enumerate(ocodes):
            if num in nums:
                res[k].add(ev)
    return res


def unmapped_nodes(entries, sel, findings, roots=("01.04", "01.05")):
    """Finding rows under the propeller and power plant categories that no class code covers, grouped by their node (the first 4 parts of the code, or all
    of them if there are fewer): {node: [n aircraft records, one example text]}, largest first."""
    prefixes = [c[2:] for e in entries for c in e["ntsb_codes"] if c.startswith("F:")]
    seen = defaultdict(set)
    ex = {}
    for ev, key, code, desc in findings:
        if (ev, key) not in sel or not any(code_matches(code, r) for r in roots):
            continue
        if any(code_matches(code, p) for p in prefixes):
            continue
        node = ".".join(code.split(".")[:4])
        seen[node].add((ev, key))
        ex.setdefault(node, desc)
    return {n: [len(s), ex[n]] for n, s in sorted(seen.items(), key=lambda kv: (-len(kv[1]), kv[0]))}


def occurrence_code_shape(occ):
    """How many occurrence codes are not 6 digits (the 'last 3 digits = occurrence number' reading needs 6)."""
    return sum(1 for _, _, oc in occ if not re.fullmatch(r"\d{6}", oc))


def years(t, events):
    ys = sorted(int(t["years"][e]) for e in events if str(t["years"].get(e, "")).isdigit())
    return [ys[0], ys[-1]] if ys else [None, None]


def database(man, page_date):
    s = man["source"]
    zdt = s.get("zip_member_date_time")
    zdate = dt.date(*zdt[:3]).isoformat() if zdt and len(zdt) >= 3 else None
    return {"file": s["file"], "bytes": s["bytes"], "sha256": s["sha256"], "zip_member": s.get("zip_member"), "zip_member_date": zdate,
            "zip_member_date_time": zdt, "downloaded": man.get("downloaded"), "page_date": page_date,
            "note": "database_date = the date of the .mdb inside the zip (zip_member_date); page_date is only what the user typed"}


def load_dec71_codes(path):
    """{class name: [codes]} of grounding/ntsb_codes_dec71.json (the codes of DEC-71 (c))."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != "ntsb_codes_dec71/1" or not isinstance(d.get("codes"), dict):
        raise ntsb.Stop(f"{path} is not a ntsb_codes_dec71/1 file")
    return d["codes"]


def build(man, out, entries, page_date=None, t=None, dec71=None):
    """Returns (counts_doc, record_doc). `t` = load(man, out) when the caller has it already."""
    if len(entries) != im.N_CLASSES:
        raise ntsb.Stop(f"grounding/issue_map.yaml has {len(entries)} entries, expected {im.N_CLASSES}")
    check_codes(entries)
    t = t or load(man, out)
    all_years = [int(y) for y in t["years"].values() if str(y).isdigit()]
    sel = select(t["aircraft"], sel_primary)
    sel_ev = {e for e, _ in sel}
    ev = class_events(entries, sel, t["findings"], t["occ"])
    db = database(man, page_date)
    db["event_years_in_file"] = [min(all_years), max(all_years)] if all_years else [None, None]
    rule = {"id": RULE_ID, "text": VARIANTS["primary"][0], "model_pattern": PRIMARY_MODEL.pattern,
            "model_normalisation": "upper case, the word CESSNA, spaces and hyphens taken out", "make_rule": "make or model contains CESSNA, or the make starts with TEXTRON AVIATION",
            "n_aircraft_records": len(sel), "n_events": len(sel_ev), "event_years": years(t, sel_ev)}
    classes = []
    for k, (e, s) in enumerate(zip(entries, ev), start=1):
        classes.append({"target_class": k, "class": e["class"], "ntsb_codes": list(e["ntsb_codes"]), "n_events": len(s), "event_ids": sorted(s)})
    counts = {"schema": SCHEMA_COUNTS, "task": "P9.6", "label": LABEL, "database": db, "rule": rule, "classes": classes}
    sens = {}
    for name, (text, fn) in VARIANTS.items():
        sv = select(t["aircraft"], fn)
        evs = class_events(entries, sv, t["findings"], t["occ"])
        sens[name] = {"text": text, "n_aircraft_records": len(sv), "n_events": len({e2 for e2, _ in sv}), "events_per_class": [len(s) for s in evs]}
    nodes = unmapped_nodes(entries, sel, t["findings"])
    record = {"schema": SCHEMA_RECORD, "task": "P9.6, R9.2", "ok": True, "label": LABEL, "database": db, "rule": rule,
              "classes": [{"target_class": c["target_class"], "class": c["class"], "ntsb_codes": c["ntsb_codes"], "n_events": c["n_events"]} for c in classes],
              "sensitivity_to_the_rule": sens,
              "unmapped_power_plant_and_propeller_nodes": {"what": "finding rows under 01.04 (propeller) and 01.05 (power plant) that no class code covers, grouped by the first 4 parts of the code",
                                                           "nodes": {n: {"n_aircraft_records": v[0], "example_text": v[1]} for n, v in nodes.items()}},
              "occurrence_codes_not_6_digits": occurrence_code_shape(t["occ"]),
              "codes_differ_from_dec71": None if dec71 is None else [e["class"] for e in entries if list(e["ntsb_codes"]) != list(dec71.get(e["class"], []))],
              "counts_file": COUNTS_FILE, "counts_file_sha256": None,
              "reading": "A count is the number of distinct events of the selected aircraft records that have a finding or occurrence matching a code of the class. "
                         "It says how many events involve the same NTSB system node, not how often that part issue happened. Classes with the same codes have the same count. "
                         "A class without codes has the count 0. The codes were fixed in DEC-71 before any count (R8)."}
    return counts, record


# ---- the codes into grounding/issue_map.yaml (used once, by the installer) ------------------------------------------------------------------------------
CLASS_RE = re.compile(r'class:\s*"([^"]+)"')
CODES_RE = re.compile(r'ntsb_codes:\s*\[([^\]]*)\]')


def apply_codes(text, codes):
    """Return `text` with the `ntsb_codes` list of each class line set to codes[class]. Only a list that is empty is changed; a list that already equals the
    new codes stays; any other list raises Stop (the user's own edit is never overwritten). Every class of `codes` must be found exactly once."""
    out, found = [], Counter()
    for line in text.splitlines(keepends=True):
        m = CLASS_RE.search(line)
        if m and m.group(1) in codes:
            name = m.group(1)
            found[name] += 1
            c = CODES_RE.search(line)
            if not c:
                raise ntsb.Stop(f"the line of class {name!r} has no 'ntsb_codes: [...]' list in one line")
            have = [x.strip().strip('"').strip("'") for x in c.group(1).split(",") if x.strip()]
            want = list(codes[name])
            if have == want:
                out.append(line)
                continue
            if have:
                raise ntsb.Stop(f"class {name!r} already has ntsb_codes {have}; the installer does not overwrite them")
            new = "ntsb_codes: [" + ", ".join(f'"{x}"' for x in want) + "]"
            out.append(line[:c.start()] + new + line[c.end():])
        else:
            out.append(line)
    bad = [n for n in codes if found[n] != 1]
    if bad:
        raise ntsb.Stop(f"these classes were not found exactly once in the issue map: {bad}")
    return "".join(out)


def write_codes(root=ROOT, log=print):
    """Installer step: set the empty `ntsb_codes` lists of grounding/issue_map.yaml from grounding/ntsb_codes_dec71.json. Returns how many lines changed."""
    root = Path(root)
    codes = load_dec71_codes(root / CODES_FILE)
    p = root / MAP_FILE
    old = p.read_text(encoding="utf-8")
    new = apply_codes(old, codes)
    n = sum(1 for a, b in zip(old.splitlines(), new.splitlines()) if a != b)
    if new != old:
        p.write_text(new, encoding="utf-8")
    log(f"{MAP_FILE}: {n} lines set from {CODES_FILE}" if n else f"{MAP_FILE}: the codes are already as in {CODES_FILE}")
    return n


def dumps(doc):
    return json.dumps(doc, indent=2, sort_keys=False, ensure_ascii=False) + "\n"


def run(root=ROOT, out=None, page_date=None, log=print):
    root = Path(root)
    out = Path(out) if out else root / "data" / "raw" / "ntsb"
    man = ntsb.load_manifest(out)
    entries = im.load(root / MAP_FILE)
    cf = root / CODES_FILE
    dec71 = load_dec71_codes(cf) if cf.is_file() else None
    counts, record = build(man, out, entries, page_date, dec71=dec71)
    text = dumps(counts)
    record["counts_file_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    (root / "grounding").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "results").mkdir(parents=True, exist_ok=True)
    (root / COUNTS_FILE).write_text(text, encoding="utf-8")
    (root / RECORD_FILE).write_text(dumps(record), encoding="utf-8")
    log(f"database: {counts['database']['file']} sha256 {counts['database']['sha256'][:16]}, .mdb dated {counts['database']['zip_member_date']}, downloaded {counts['database']['downloaded']}, "
        f"events {counts['database']['event_years_in_file'][0]} to {counts['database']['event_years_in_file'][1]}")
    r = counts["rule"]
    log(f"rule {r['id']}: {r['n_aircraft_records']} aircraft records in {r['n_events']} events, years {r['event_years'][0]} to {r['event_years'][1]}")
    if record["codes_differ_from_dec71"]:
        log(f"NOTE: other codes than in DEC-71 ({CODES_FILE}) are in {MAP_FILE} for {len(record['codes_differ_from_dec71'])} of the 19 classes: {record['codes_differ_from_dec71']}. "
            "Say so, and I write a decision for it (R8).")
    log("events per class (codes in brackets):")
    for c in counts["classes"]:
        log(f"  {c['target_class']:2d} {c['n_events']:4d}  {c['class']}  [{', '.join(c['ntsb_codes']) or 'no code'}]")
    log("sensitivity to the rule (events per class, class 1 to 19):")
    for name, s in record["sensitivity_to_the_rule"].items():
        log(f"  {name:16s} {s['n_aircraft_records']:5d} records {s['n_events']:5d} events | " + " ".join(f"{n}" for n in s["events_per_class"]))
    un = record["unmapped_power_plant_and_propeller_nodes"]["nodes"]
    log(f"nodes under 01.04 and 01.05 that no class uses: {len(un)}")
    for n, v in list(un.items())[:40]:
        log(f"  {n}  {v['n_aircraft_records']:3d}  {v['example_text']}")
    if record["occurrence_codes_not_6_digits"]:
        log(f"WARNING: {record['occurrence_codes_not_6_digits']} occurrence codes are not 6 digits")
    log(f"written: {COUNTS_FILE}, {RECORD_FILE} (not committed here)")
    return counts, record


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m grounding.ntsb_counts", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="folder of the export (default data/raw/ntsb)")
    ap.add_argument("--page-date", default=None, help="the date the NTSB page shows for the file, YYYY-MM-DD, recorded as typed")
    ap.add_argument("--write-codes", action="store_true", help="installer only: set the empty ntsb_codes lists of the issue map from grounding/ntsb_codes_dec71.json, then stop")
    a = ap.parse_args(argv)
    if a.write_codes:
        try:
            write_codes(ROOT)
        except (ntsb.Stop, ValueError, OSError) as e:
            print(f"STOP: {e}", file=sys.stderr)
            return 1
        return 0
    if a.page_date is not None:
        try:
            dt.date.fromisoformat(a.page_date)
        except ValueError:
            print("STOP: --page-date must be YYYY-MM-DD", file=sys.stderr)
            return 1
    try:
        run(ROOT, a.out, a.page_date)
    except (ntsb.Stop, ValueError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
