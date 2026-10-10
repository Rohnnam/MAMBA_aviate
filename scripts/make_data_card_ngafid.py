#!/usr/bin/env python
"""P1.19, NGAFID half. Write docs/data_card_ngafid.md.

Inputs (the only sources of any number in the card):
    docs/inspect_ngafid.json         P1.5
    data/splits/ngafid_splits.json   P1.13
    configs/channels_ngafid.yaml     P1.18  (channel groups and units)

The card has one section for each item of the CONTEXT 4.1 day-one checklist (G1.2):
    1  flight_header.csv columns, and six named columns to look for
    2  label encoding: before / after / same-day
    3  channel names and units
    4  flight-length distribution
    5  missingness per channel
Section 0 is a summary. Section 6 lists what the JSON files do not contain.
Section 7 lists what published sources say. It is text, not measured, and no number above it uses it.

The output is a pure function of the three inputs. It has no date and no host name.
The script does not overwrite a different existing card without --force.
--check writes nothing. It exits with 1 if the card on disk differs from the regenerated card.

Run from the repository root:

    python scripts/make_data_card_ngafid.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

CARD_REL = "docs/data_card_ngafid.md"
QUANTILE_KEYS = ["0.01", "0.05", "0.25", "0.5", "0.75", "0.95", "0.99"]
HEADER_CHECKS = ("date_diff", "flight_length", "number_flights_before")
SAMPLE_HZ_NOTE = "1 row = 1 s. The NGAFID paper states that the sensors record every second (section 7). The JSON has no timestamp column to confirm it."
CONTEXT_MEDIAN_H = 1.0  # CONTEXT 4.1 checklist item 4: "expected about 1 h median at 1 Hz"
CONTEXT_NAN_PCT = 1.0  # CONTEXT 4.1 checklist item 5: "about 1 % NaN reported"

# Section 7. Statements of published sources. They are not measured here and no number in sections 0 to 5 uses them.
# Read in October 2026 with a fetch tool. Wording is paraphrased. Section numbers are left out because they are unchecked.
PAPER = "Yang & Desell, arXiv 2210.07317"
MC_PAPER = "Yang, LaBella & Desell, arXiv 2110.03757"
README = "github.com/hyang0129/NGAFIDDATASET, README"
ZENODO = "Zenodo record 10.5281/zenodo.6624956"
G1000_SRC = "GPSBabel garmin_g1000.style, https://github.com/GPSBabel/gpsbabel/blob/master/style/garmin_g1000.style"
PUBLISHED = [
    ("Sampling rate", "The 23 sensors record data every second.", f"{PAPER}; {MC_PAPER}"),
    ("Units", "Not stated: not in the channel table of the paper, the README, or the Zenodo page. The G1000 log format lists a unit for each of the 23 column names (section 3).", f"{PAPER}; {README}; {ZENODO}; {G1000_SRC}"),
    ("Benchmark subset", "All flights within two days of the maintenance period, without the flights during the maintenance period, for issue classes with at least 50 flights.", PAPER),
    ("Labels", "A flight is labelled before or after maintenance from the date of the flight and the date of the maintenance. Some flights fall on the day of maintenance.", PAPER),
    ("Missing values", "About 1 % of all data points are NaN. The full dataset keeps them.", PAPER),
    ("Issue types", "The logbook entries were clustered into 36 maintenance issue types, and the paper also describes five groups (engine, baffle, oil, cylinder, other). No source names the parquet column `cluster` or the header column `hierarchy`.", PAPER),
    ("Normalization", "The minimum and maximum of each channel were calculated over all of the data. No source names `stats.csv`.", PAPER),
    ("Folds", "The paper uses 5-fold cross-validation and does not say how the folds were formed. The second paper says its validation flights come from tail numbers that are not in its training data. No source says that the released `fold` column is disjoint in aircraft.", f"{PAPER}; {MC_PAPER}"),
    ("date_diff", "Not defined in the paper, the README, or the Zenodo page.", f"{PAPER}; {README}; {ZENODO}"),
    ("Aircraft and engine", "All flights were flown with Cessna 172 aircraft. The second paper names the 172S. Neither paper names the engine. A reference work lists the 172S with a four-cylinder Lycoming IO-360-L2A, which matches the four CHT and four EGT channels.", f"{PAPER}; {MC_PAPER}; Wikipedia, Cessna 172 (not a primary source)"),
    ("Row order", "In the flight data, timestep 0 is the first step. Sort the rows of a flight by timestep.", README),
]


def die(msg: str) -> None:
    print(f"STOP: {msg}", file=sys.stderr)
    sys.exit(1)


def _load_tokens():
    """The Table P1-A token lists live in make_splits_ngafid.py. Use them, so that there is one list."""
    path = Path(__file__).resolve().parent / "make_splits_ngafid.py"
    spec = importlib.util.spec_from_file_location("_make_splits_ngafid", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.AIRCRAFT_TOKENS, mod.EVENT_TOKENS, mod.SPLIT_TOKENS


# --------------------------------------------------------------------------- formatting


def num(x) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return str(int(x)) if x.is_integer() else f"{x:.6g}"
    return str(x)


def pct(rate) -> str:
    return "n/a" if rate is None else f"{100.0 * rate:.3f}"


def hours(seconds) -> str:
    return "n/a" if seconds is None else f"{seconds / 3600.0:.2f}"


def code(x) -> str:
    return f"`{x}`"


def table(head: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def counts_text(vc: dict | None, limit: int = 12) -> str:
    if vc is None:
        return "not listed (more than 100 distinct values)"
    items = [f"{k}: {v}" for k, v in vc.items()]
    if len(items) > limit:
        items = items[:limit] + [f"... {len(vc)} values in all"]
    return ", ".join(items)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- reading the inputs


def load_inputs(inspect_p: Path, splits_p: Path, channels_p: Path) -> dict:
    for p in (inspect_p, splits_p, channels_p):
        if not p.is_file():
            die(f"{p} not found")
    insp = json.loads(inspect_p.read_text())
    for key in ("header", "parquet", "cross_checks", "two_days"):
        if insp.get(key) is None:
            die(f"{inspect_p} has no usable '{key}'. Run scripts/inspect_ngafid.py with the 2days folder present.")
    if insp["two_days"].get("header") is None:
        die(f"{inspect_p} has no 2days header")
    chans = yaml.safe_load(channels_p.read_text())
    need = ("document", "url", "where", "read", "match", "not_established")
    if not isinstance(chans.get("units_source"), dict) or any(k not in chans["units_source"] for k in need):
        die(f"{channels_p} needs a 'units_source' block with the keys {list(need)}")
    if not chans.get("units_status"):
        die(f"{channels_p} has no 'units_status'")
    bad = [c.get("name") for c in chans.get("channels", []) if not c.get("g1000_unit")]
    if bad:
        die(f"{channels_p}: channels without 'g1000_unit': {bad}")
    return {
        "insp": insp,
        "splits": json.loads(splits_p.read_text()),
        "channels": chans,
        "digests": {
            "docs/inspect_ngafid.json": sha256_of(inspect_p),
            "data/splits/ngafid_splits.json": sha256_of(splits_p),
            "configs/channels_ngafid.yaml": sha256_of(channels_p),
        },
    }


def by_name(columns: list[dict]) -> dict:
    return {c["name"]: c for c in columns}


def token_hits(names, tokens) -> list[str]:
    return [n for n in names if any(t in str(n).lower() for t in tokens)]


# --------------------------------------------------------------------------- sections


def section_summary(d: dict) -> list[str]:
    insp, sp = d["insp"], d["splits"]
    h, two, par, cc = insp["header"], insp["two_days"]["header"], insp["parquet"], insp["cross_checks"]
    labels = by_name(h["columns"]).get("label", {})
    eq = cc.get("parquet_rows_minus_header_flight_length") or {}
    c = sp["counts"]
    rows = [
        ["Source", insp.get("source", "n/a")],
        ["Flights in the all_flights header", num(h["n_rows"])],
        ["Flights in the parquet files", f"{num(par['flights'].get('n_flights'))} ({num(par['n_rows'])} rows, {num(par['n_parts'])} parts, {num(par['total_bytes'])} bytes)"],
        ["Distinct issue labels in the all_flights header", num(labels.get("n_unique"))],
        ["Header ids found in the parquet files", f"{num(cc.get('n_in_both'))} of {num(cc.get('n_header_ids'))} (header only: {num(cc.get('n_header_only'))}, parquet only: {num(cc.get('n_parquet_only'))})"],
        ["Parquet rows equal to header flight_length", f"{num(eq.get('n_equal'))} of {num(eq.get('n_compared'))} flights"],
        ["Benchmark subset (2days): flights in the header", num(two["n_rows"])],
        ["Benchmark subset: flights in the splits file", num(sp["source"]["n_flights"])],
        ["Benchmark subset: issue classes (class 0 not counted)", num(len(sp["class_names"]))],
        ["Group key", f"{sp['group_key']} ({sp['plan_rule']})"],
        ["HOLDOUT flights", num(c["holdout"])],
        ["DEV flights", num(c["dev"])],
        ["DEV fold VAL sizes (fold: flights)", ", ".join(f"{k}: {v}" for k, v in c["dev_folds"].items())],
        ["RANDOM fold VAL sizes (fold: flights)", ", ".join(f"{k}: {v}" for k, v in c["random_folds"].items())],
    ]
    return ["## 0. Summary", "", *table(["Item", "Value"], rows), ""]


def header_table(h: dict) -> list[str]:
    rows = []
    for c in h["columns"]:
        st = c.get("stats") or {}
        rows.append([code(c["name"]), c["dtype"], num(c["n_unique"]), num(c["n_null"]), num(st.get("min")), num(st.get("max"))])
    return table(["Column", "dtype", "Unique", "Null", "Min", "Max"], rows)


def check_cell(h: dict, name: str, with_counts: bool) -> str:
    c = by_name(h["columns"]).get(name)
    if c is None:
        return "absent"
    st = c.get("stats") or {}
    text = f"present. min {num(st.get('min'))}, max {num(st.get('max'))}, null {num(c['n_null'])}"
    vc = h["value_counts"].get(name)
    if with_counts and vc is not None:
        text += f". values {counts_text(vc)}"
    return text


def section_header(d: dict) -> list[str]:
    insp = d["insp"]
    h_all, h_two = insp["header"], insp["two_days"]["header"]
    air_t, evt_t, spl_t = _load_tokens()
    names_all = [c["name"] for c in h_all["columns"]]
    names_two = [c["name"] for c in h_two["columns"]]

    def hits_cell(names, tokens):
        hits = token_hits(names, tokens)
        return "none" if not hits else "present: " + ", ".join(code(x) for x in hits)

    row = 4
    for r, tokens in ((1, air_t), (2, evt_t), (3, spl_t)):
        if token_hits(names_two, tokens):
            row = r
            break

    spl = token_hits(names_two, spl_t)
    spl_extra = ""
    if spl:
        vc = h_two["value_counts"].get(spl[0])
        spl_extra = f". values {counts_text(vc)}"

    checks = [
        ["Anonymized aircraft ID column", hits_cell(names_all, air_t), hits_cell(names_two, air_t)],
        ["Maintenance-event ID column", hits_cell(names_all, evt_t), hits_cell(names_two, evt_t)],
        ["Predefined split or fold column", hits_cell(names_all, spl_t), hits_cell(names_two, spl_t) + spl_extra],
    ]
    for name in HEADER_CHECKS:
        checks.append([code(name), check_cell(h_all, name, False), check_cell(h_two, name, True)])

    return [
        "## 1. Item 1: flight_header.csv columns",
        "",
        "### all_flights header",
        "",
        f"Rows: {num(h_all['n_rows'])}. Id column: {code(h_all['id_column'])}. Duplicate ids: {num(h_all['n_duplicate_ids'])}.",
        "",
        *header_table(h_all),
        "",
        "### 2days header (the benchmark subset)",
        "",
        f"Rows: {num(h_two['n_rows'])}. Id column: {code(h_two['id_column'])}. Duplicate ids: {num(h_two['n_duplicate_ids'])}.",
        "",
        *header_table(h_two),
        "",
        "### Named columns",
        "",
        "Column names are matched on the token lists of `scripts/make_splits_ngafid.py` (Table P1-A).",
        "",
        *table(["Look for", "all_flights header", "2days header"], checks),
        "",
        f"Table P1-A applied to the 2days header: row {row}.",
        "",
    ]


def label_mapping(rel: dict) -> tuple[list[list], list[str]]:
    """Rows (2days value, all_flights label, flights) from the cross-tabulation, and the labels no 2days flight carries."""
    rows, used = [], set()
    for v2, inner in rel.items():
        nz = {k: n for k, n in inner.items() if n}
        for k, n in nz.items():
            used.add(k)
        text = ", ".join(f"{k}: {n}" for k, n in nz.items()) if nz else "none"
        rows.append([code(v2), text])
    return rows, sorted(used)


def section_labels(d: dict) -> list[str]:
    insp, sp = d["insp"], d["splits"]
    h_all, h_two = insp["header"], insp["two_days"]["header"]
    rel = insp["two_days"]["relation_to_all_flights"]
    ba_all, ba_two = h_all["value_counts"].get("before_after"), h_two["value_counts"].get("before_after")
    dt_all = by_name(h_all["columns"]).get("before_after", {})
    dt_two = by_name(h_two["columns"]).get("before_after", {})

    out = [
        "## 2. Item 2: label encoding (before / after / same-day)",
        "",
        "### before_after",
        "",
        *table(
            ["Header", "dtype", "Values (flights)"],
            [
                ["all_flights", dt_all.get("dtype", "n/a"), counts_text(ba_all)],
                ["2days", dt_two.get("dtype", "n/a"), counts_text(ba_two)],
            ],
        ),
        "",
    ]
    cross = rel.get("before_after_2days_by_all_flights")
    if cross:
        rows, used = label_mapping(cross)
        not_in_two = sorted(set((ba_all or {}).keys()) - set(used))
        out += [
            "Each 2days value, matched on `Master Index` to the all_flights label of the same flight:",
            "",
            *table(["2days value", "all_flights label (flights)"], rows),
            "",
            f"All_flights labels that no 2days flight carries: {', '.join(code(x) for x in not_in_two) if not_in_two else 'none'}.",
            "",
        ]
    else:
        out += ["The JSON has no cross-tabulation of the 2days values against the all_flights labels.", ""]

    # label x before_after in all_flights (36 issue types)
    ct = h_all["crosstabs"].get("label_by_before_after")
    if ct:
        cols = sorted({k for inner in ct.values() for k in inner})
        out += [
            "### Issue label by before_after, all_flights header",
            "",
            *table(["label", *cols, "Total"], [[k, *[num(inner.get(c, 0)) for c in cols], num(sum(inner.values()))] for k, inner in ct.items()]),
            "",
        ]

    # target_class / class in the 2days header
    vc_t = h_two["value_counts"].get("target_class")
    names = {int(k): v for k, v in sp["class_names"].items()}
    out += ["### Flight class in the 2days header", ""]
    if vc_t is not None:
        zero = vc_t.get("0")
        after = (ba_two or {}).get("0")
        agree = "yes" if (zero is not None and zero == after) else "no"
        out += [
            f"`target_class` is the flight class ID. Value 0: {num(zero)} flights. `before_after` = 0: {num(after)} flights. Equal: {agree}.",
            "",
            *table(
                ["target_class", "Issue name (`label`)", "Flights"],
                [["0", "after maintenance (no issue)", num(zero)]]
                + [[str(k), names[k], num(vc_t.get(str(k)))] for k in sorted(names)],
            ),
            "",
        ]
    else:
        out += ["The JSON lists no value counts for `target_class`.", ""]
    ct_fold = h_two["crosstabs"].get("fold_by_before_after")
    if ct_fold:
        cols = sorted({k for inner in ct_fold.values() for k in inner})
        out += [
            "### Predefined fold by before_after, 2days header",
            "",
            *table(["fold", *[f"before_after = {c}" for c in cols], "Total"], [[k, *[num(inner.get(c, 0)) for c in cols], num(sum(inner.values()))] for k, inner in ct_fold.items()]),
            "",
        ]
    return out


def section_channels(d: dict) -> list[str]:
    insp, ch = d["insp"], d["channels"]
    par = insp["parquet"]
    pcols = by_name(par["columns"])
    chans, excl = ch["channels"], ch["excluded_columns"]
    groups = {}
    for c in chans:
        groups.setdefault(c["group"], []).append(c["name"])
    mapped = {c["name"] for c in chans}
    skipped = {e["name"] for e in excl}
    unmapped = [n for n in pcols if n not in mapped and n not in skipped]
    missing = [n for n in list(mapped) + list(skipped) if n not in pcols]

    rows = []
    for i, c in enumerate(chans):
        p = pcols.get(c["name"], {})
        rows.append([i, code(c["name"]), c["group"], p.get("arrow_type", "absent"), c["unit"], c["g1000_unit"], c.get("note", "")])
    ex_rows = [[code(e["name"]), pcols.get(e["name"], {}).get("arrow_type", "absent"), e["reason"].strip()] for e in excl]
    us = ch["units_source"]
    meta_units = par.get("units_in_metadata")
    units_in_meta = "none" if not meta_units else json.dumps(meta_units, sort_keys=True)

    out = [
        "## 3. Item 3: channel names and units",
        "",
        f"Parquet columns: {len(pcols)}. Mapped channels: {len(mapped)}. Excluded columns: {len(skipped)}. "
        f"Columns neither mapped nor excluded: {len(unmapped)}{(' (' + ', '.join(unmapped) + ')') if unmapped else ''}. "
        f"Mapped or excluded names that are not parquet columns: {len(missing)}{(' (' + ', '.join(missing) + ')') if missing else ''}.",
        "",
        "Group sizes: " + ", ".join(f"{g} {len(v)}" for g, v in groups.items()) + ".",
        "",
        "### Channels, in model input order",
        "",
        *table(["#", "Channel", "Group", "Parquet type", "Unit", "G1000 unit row", "Note"], rows),
        "",
        "### Excluded columns",
        "",
        *table(["Column", "Parquet type", "Reason"], ex_rows),
        "",
        "### Units",
        "",
        f"- Units in the parquet metadata: {units_in_meta}. The inspect script reports: \"{par.get('units_note', 'n/a')}\".",
        f"- Parquet schema metadata keys: {', '.join(par.get('schema_metadata_keys') or []) or 'none'}.",
        f"- Status of the units in `configs/channels_ngafid.yaml`: **{ch['units_status']}**",
        f"- Source of the units: {us['document']} ({us['url']}), read {us['read']}. Matched on: {us['where']}. {us['match']}",
        f"- Not established: {' '.join(str(us['not_established']).split())}",
        "",
    ]
    cl = pcols.get("cluster")
    if cl is not None and "unique_values" in cl:
        out += [
            "### The cluster column",
            "",
            f"`cluster` has {num(cl.get('n_unique_values'))} distinct values. "
            f"The most distinct values within one flight: {num(cl.get('max_distinct_values_within_one_flight'))}. "
            f"The all_flights header has {num(by_name(insp['header']['columns']).get('label', {}).get('n_unique'))} distinct labels. "
            "The JSON has no cross-tabulation of `cluster` against `label`.",
            "",
        ]
    return out


def describe_row(name: str, s: dict | None) -> list:
    if not s or not s.get("n"):
        return [name] + ["n/a"] * 12
    q = s["quantiles"]
    return [name, num(s["n"]), num(s["mean"]), num(s.get("std")), num(s["min"])] + [num(q[k]) for k in QUANTILE_KEYS] + [num(s["max"])]


def section_length(d: dict) -> list[str]:
    insp = d["insp"]
    srcs = [
        ("all_flights header `flight_length`", insp["header"].get("flight_length_header")),
        ("parquet rows per flight (all flights)", insp["parquet"]["flights"].get("rows_per_flight")),
        ("2days header `flight_length`", insp["two_days"]["header"].get("flight_length_header")),
    ]
    head = ["Source", "n", "mean", "std", "min", *[f"q{k}" for k in QUANTILE_KEYS], "max"]
    med_rows = []
    for name, s in srcs:
        med = None if not s or not s.get("n") else s["quantiles"]["0.5"]
        med_rows.append([name, num(med), hours(med), f"{med / 3600.0 / CONTEXT_MEDIAN_H:.2f}" if med is not None else "n/a"])
    return [
        "## 4. Item 4: flight-length distribution",
        "",
        "Lengths are in rows. " + SAMPLE_HZ_NOTE,
        "",
        *table(head, [describe_row(n, s) for n, s in srcs]),
        "",
        "### Median",
        "",
        *table(["Source", "Median (rows)", "Median (h)", f"Median / {num(CONTEXT_MEDIAN_H)} h (CONTEXT 4.1 expectation)"], med_rows),
        "",
    ]


def section_missing(d: dict) -> list[str]:
    insp, ch = d["insp"], d["channels"]
    pcols = by_name(insp["parquet"]["columns"])
    rows, bad, cells, over = [], 0, 0, []
    for c in ch["channels"]:
        p = pcols.get(c["name"])
        if p is None:
            rows.append([code(c["name"]), "absent", "absent", "absent"])
            continue
        # The JSON rounds nan_rate to 6 decimals. The two counts are exact, so the rate is computed from them.
        rate = p["n_nan_or_null"] / p["n_rows"] if p["n_rows"] else p["nan_rate"]
        rows.append([code(c["name"]), num(p["n_rows"]), num(p["n_nan_or_null"]), pct(rate)])
        bad += p["n_nan_or_null"]
        cells += p["n_rows"]
        if rate is not None and 100.0 * rate > CONTEXT_NAN_PCT:
            over.append(f"{c['name']} ({pct(rate)} %)")
    overall = None if not cells else bad / cells
    return [
        "## 5. Item 5: missingness per channel",
        "",
        "Counted over the parquet rows of all flights (not only the 2days flights). A value counts as missing when it is NaN or null.",
        "",
        *table(["Channel", "Rows", "NaN or null", "Rate (%) = NaN or null / Rows"], rows),
        "",
        f"All mapped channels together: {num(bad)} of {num(cells)} values, {pct(overall)} %. CONTEXT 4.1 reports about {num(CONTEXT_NAN_PCT)} %.",
        "",
        "Channels above " + num(CONTEXT_NAN_PCT) + " %: " + (", ".join(over) if over else "none") + ".",
        "",
    ]


def section_limits(d: dict) -> list[str]:
    insp = d["insp"]
    h_all, h_two = insp["header"], insp["two_days"]["header"]
    air_t, evt_t, _ = _load_tokens()
    names_two = [c["name"] for c in h_two["columns"]]
    items = []
    if not token_hits(names_two, air_t) and not token_hits(names_two, evt_t):
        items.append(
            "The 2days header has no aircraft ID and no maintenance-event ID column. Whether the predefined folds are disjoint "
            "in aircraft or in maintenance events cannot be checked from these files. The P3 leakage gap measures it (DEC-05)."
        )
    items.append("The units come from the G1000 log format, not from NGAFID. No NGAFID document states them (sections 3 and 7).")
    if "date_diff_by_before_after" not in h_all["crosstabs"] and "date_diff_by_before_after" not in h_two["crosstabs"]:
        items.append("The JSON has no cross-tabulation of `date_diff` against `before_after`. The card does not state the sign of `date_diff`.")
    items.append("The JSON has no per-flight pattern of missing values. The rates in section 5 are totals.")
    items.append(SAMPLE_HZ_NOTE)
    return ["## 6. What the JSON files do not contain", "", *[f"- {x}" for x in items], ""]


def section_published(d: dict) -> list[str]:
    return [
        "## 7. Published descriptions checked",
        "",
        "These statements were read from the cited pages in October 2026 with a fetch tool. The wording is a paraphrase.",
        "They are not measured here. No number in sections 0 to 5 uses them.",
        "",
        *table(["Item", "What the sources say", "Source"], [[a, b, c] for a, b, c in PUBLISHED]),
        "",
    ]


# --------------------------------------------------------------------------- the card


def render(d: dict) -> str:
    dg = d["digests"]
    out = [
        "# Data card: NGAFID Aviation Maintenance Dataset",
        "",
        "Written by `scripts/make_data_card_ngafid.py` (PLAN P1.19). Do not edit by hand.",
        "Every measured number comes from the three files below. Figures marked CONTEXT 4.1 are the expectations stated there.",
        "The sections follow the CONTEXT 4.1 day-one checklist.",
        "",
        *table(["Input", "SHA-256 (first 16)"], [[code(k), v[:16]] for k, v in dg.items()]),
        "",
        *section_summary(d),
        *section_header(d),
        *section_labels(d),
        *section_channels(d),
        *section_length(d),
        *section_missing(d),
        *section_limits(d),
        *section_published(d),
    ]
    return "\n".join(out).rstrip("\n") + "\n"


def write_guarded(path: Path, text: str, force: bool) -> str:
    if path.exists() and path.stat().st_size > 0:
        old = path.read_text()
        if old == text:
            return "unchanged"
        if not force:
            die(f"{path} exists and differs from the new card. Nothing written. Use --force only if you intend to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return "written"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", default=str(ROOT / "docs/inspect_ngafid.json"))
    ap.add_argument("--splits", default=str(ROOT / "data/splits/ngafid_splits.json"))
    ap.add_argument("--channels", default=str(ROOT / "configs/channels_ngafid.yaml"))
    ap.add_argument("--out", default=str(ROOT / CARD_REL))
    ap.add_argument("--force", action="store_true", help="replace an existing card that differs")
    ap.add_argument("--check", action="store_true", help="write nothing. Exit 1 if the card on disk differs")
    a = ap.parse_args()

    text = render(load_inputs(Path(a.inspect), Path(a.splits), Path(a.channels)))
    out = Path(a.out)
    if a.check:
        if not out.is_file() or out.read_text() != text:
            print(f"{out} differs from the regenerated card", file=sys.stderr)
            sys.exit(1)
        print(f"{out} matches the regenerated card")
        return
    print(f"{out}: {write_guarded(out, text, a.force)} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
