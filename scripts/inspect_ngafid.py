#!/usr/bin/env python
"""P1.5. Inspect the NGAFID dataset (Zenodo DOI 10.5281/zenodo.6624956).

Reads    <root>/flight_header.csv   and   <root>/one_parq/*.parquet      (all_flights)
         <two-days>/flight_header.csv, stats.csv                          (2days, if present)
Writes   docs/inspect_ngafid.json   (and prints a short summary)

The script reads the data files. It does not change them. It never opens flight_data.pkl.

Run from the repository root:

    python scripts/inspect_ngafid.py
    python scripts/inspect_ngafid.py --root data/raw/ngafid/all_flights --out docs/inspect_ngafid.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

QUANTILES = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
MAX_VALUE_COUNTS = 100  # list value counts only for columns with at most this many unique values
STRING_UNIQUE_CAP = 200  # list the values of a string parquet column only up to this many
ID_NAMES = {"masterindex", "flightid", "flight_id"}
CROSSTABS = (("label", "before_after"), ("fold", "before_after"), ("target_class", "fold"))


def die(msg: str) -> None:
    print(f"STOP: {msg}", file=sys.stderr)
    sys.exit(1)


def clean(x):
    """Make x safe for JSON. Numpy scalars become Python values. NaN and inf become null."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else round(x, 6)
    return x


def norm(x):
    """One form for an identifier, so that 5, 5.0 and numpy 5 compare equal."""
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def describe(values) -> dict:
    v = np.asarray(values, dtype="float64")
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"n": 0}
    q = np.quantile(v, QUANTILES)
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else None,
        "min": float(v.min()),
        "max": float(v.max()),
        "quantiles": {str(p): float(x) for p, x in zip(QUANTILES, q)},
    }


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def table_to_dict(t: pd.DataFrame) -> dict:
    return {str(i): {str(j): int(t.loc[i, j]) for j in t.columns} for i in t.index}


# ---------------------------------------------------------------- header files
def inspect_header(path: Path):
    df = pd.read_csv(path)
    id_col = "Master Index" if "Master Index" in df.columns else None
    columns = []
    for c in df.columns:
        s = df[c]
        info = {
            "name": c,
            "dtype": str(s.dtype),
            "n_unique": int(s.nunique(dropna=True)),
            "n_null": int(s.isna().sum()),
        }
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info["stats"] = describe(s.astype("float64").to_numpy())
        columns.append(info)

    value_counts, skipped = {}, []
    for info in columns:
        if info["name"] == id_col:
            continue
        if info["n_unique"] <= MAX_VALUE_COUNTS:
            vc = df[info["name"]].value_counts(dropna=False).sort_index()
            value_counts[info["name"]] = {str(k): int(v) for k, v in vc.items()}
        else:
            skipped.append(info["name"])

    crosstabs = {}
    for a, b in CROSSTABS:
        if a in df.columns and b in df.columns:
            crosstabs[f"{a}_by_{b}"] = table_to_dict(pd.crosstab(df[a], df[b]))

    out = {
        "path": str(path),
        "n_rows": int(len(df)),
        "id_column": id_col,
        "n_duplicate_ids": int(df[id_col].duplicated().sum()) if id_col else None,
        "columns": columns,
        "value_counts": value_counts,
        "value_counts_skipped_columns": skipped,
        "crosstabs": crosstabs,
        "flight_length_header": describe(df["flight_length"].astype("float64").to_numpy())
        if "flight_length" in df.columns
        else None,
    }
    return out, df


# --------------------------------------------------------------- parquet parts
def detect_id(names, index_cols, forced):
    if forced:
        return forced if forced in names else None
    if "Master Index" in names:
        return "Master Index"
    for c in index_cols:
        if isinstance(c, str) and c in names:
            return c
    for n in names:
        if n.lower().replace(" ", "") in ID_NAMES:
            return n
    return None


def inspect_parquet(parts, forced_id):
    sch0 = pq.ParquetFile(parts[0]).schema_arrow
    meta_keys, index_cols = [], []
    if sch0.metadata:
        meta_keys = sorted(k.decode("utf-8", "replace") for k in sch0.metadata)
        if b"pandas" in sch0.metadata:
            try:
                index_cols = json.loads(sch0.metadata[b"pandas"]).get("index_columns", [])
            except ValueError:
                index_cols = []
    units = {}
    for fld in sch0:
        if fld.metadata:
            for k, v in fld.metadata.items():
                if b"unit" in k.lower():
                    units[fld.name] = v.decode("utf-8", "replace")
    id_col = detect_id(sch0.names, index_cols, forced_id)

    sigs, sig_first = Counter(), {}
    rows_by_col, bad_by_col = Counter(), Counter()
    str_values, str_overflow, max_distinct = {}, set(), {}
    flight_rows, split_ids = {}, set()
    n_rows = n_null_id = total_bytes = 0

    for k, f in enumerate(parts):
        pf = pq.ParquetFile(f)
        sch = pf.schema_arrow
        sig = tuple((n, str(t)) for n, t in zip(sch.names, sch.types))
        sigs[sig] += 1
        sig_first.setdefault(sig, f.name)
        tbl = pf.read()
        n = tbl.num_rows
        n_rows += n
        total_bytes += f.stat().st_size
        have_id = id_col is not None and id_col in tbl.column_names
        for name in tbl.column_names:
            col = tbl.column(name)
            bad = col.null_count
            if pa.types.is_floating(col.type):
                bad += pc.sum(pc.is_nan(col)).as_py() or 0
            rows_by_col[name] += n
            bad_by_col[name] += bad
            if name != id_col and (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
                vals = str_values.setdefault(name, set())
                if len(vals) <= STRING_UNIQUE_CAP:
                    vals.update(v for v in pc.unique(col).to_pylist() if v is not None)
                if len(vals) > STRING_UNIQUE_CAP:
                    str_overflow.add(name)
                if have_id:
                    g = tbl.select([id_col, name]).group_by(id_col).aggregate([(name, "count_distinct")])
                    m = pc.max(g.column(f"{name}_count_distinct")).as_py() or 0
                    max_distinct[name] = max(max_distinct.get(name, 0), int(m))
        if have_id:
            ids = tbl.column(id_col)
            n_null_id += ids.null_count
            u, c = np.unique(pc.drop_null(ids).to_numpy(), return_counts=True)
            for uid, cnt in zip(u.tolist(), c.tolist()):
                if uid in flight_rows:
                    split_ids.add(uid)
                flight_rows[uid] = flight_rows.get(uid, 0) + cnt
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(parts)} parts read", file=sys.stderr)

    columns = []
    for name, t in zip(sch0.names, sch0.types):
        r, bad = rows_by_col[name], bad_by_col[name]
        entry = {
            "name": name,
            "arrow_type": str(t),
            "is_id": name == id_col,
            "n_rows": int(r),
            "n_nan_or_null": int(bad),
            "nan_rate": (bad / r) if r else None,
        }
        if name in str_values:
            overflow = name in str_overflow
            entry["unique_values"] = None if overflow else sorted(str_values[name])
            entry["n_unique_values"] = f"more than {STRING_UNIQUE_CAP}" if overflow else len(str_values[name])
            entry["max_distinct_values_within_one_flight"] = max_distinct.get(name)
        columns.append(entry)

    main_sig = sigs.most_common(1)[0][0]
    variants = [
        {"first_part": sig_first[s], "n_parts": int(c), "columns": [list(x) for x in s]}
        for s, c in sigs.items()
        if s != main_sig
    ]
    if id_col is not None:
        lengths = np.array(list(flight_rows.values()))
        flights = {
            "id_column": id_col,
            "n_flights": len(flight_rows),
            "n_flights_split_across_parts": len(split_ids),
            "n_null_ids": int(n_null_id),
            "rows_per_flight": describe(lengths),
        }
    else:
        flights = {"id_column": None, "note": "no flight identifier column found in the parquet parts"}

    out = {
        "n_parts": len(parts),
        "total_bytes": int(total_bytes),
        "n_rows": int(n_rows),
        "schema_consistent": len(sigs) == 1,
        "schema_variants_other_than_main": variants,
        "id_column": id_col,
        "schema_metadata_keys": meta_keys,
        "pandas_index_columns": [c if isinstance(c, str) else str(c) for c in index_cols],
        "units_in_metadata": units,
        "units_note": "units found in parquet field metadata" if units else "no units found in the parquet field metadata",
        "columns": columns,
        "flights": flights,
    }
    return out, flight_rows


# ------------------------------------------------------- header against parquet
def cross_check(df, flight_rows):
    if "Master Index" not in df.columns or not flight_rows:
        return None
    h_len = {}
    if "flight_length" in df.columns:
        for i, v in zip(df["Master Index"].tolist(), df["flight_length"].tolist()):
            h_len.setdefault(norm(i), v)
    h_ids = {norm(i) for i in df["Master Index"].tolist()}
    p_ids = {norm(i) for i in flight_rows}
    both = h_ids & p_ids
    out = {
        "n_header_ids": len(h_ids),
        "n_parquet_ids": len(p_ids),
        "n_in_both": len(both),
        "n_header_only": len(h_ids - p_ids),
        "n_parquet_only": len(p_ids - h_ids),
    }
    if h_len:
        diffs = np.array([flight_rows[i] - h_len[i] for i in both if i in h_len], dtype="float64")
        out["parquet_rows_minus_header_flight_length"] = {
            "n_compared": int(diffs.size),
            "n_equal": int((diffs == 0).sum()),
            "n_different": int((diffs != 0).sum()),
            "stats": describe(diffs) if diffs.size else None,
        }
    return out


# ----------------------------------------------------------------------- 2days
def inspect_two_days(d: Path, all_df: pd.DataFrame, flight_rows: dict):
    header = d / "flight_header.csv"
    if not header.is_file():
        return None
    out = {"dir": str(d), "files_bytes": {p.name: p.stat().st_size for p in sorted(d.iterdir()) if p.is_file()}}
    hinfo, df2 = inspect_header(header)
    out["header"] = hinfo

    stats = d / "stats.csv"
    if stats.is_file():
        s = pd.read_csv(stats)
        out["stats_csv"] = {
            "n_rows": int(len(s)),
            "columns": [str(c) for c in s.columns],
            "first_column": [str(v) for v in s.iloc[:, 0].tolist()][:10],
        }

    rel = {}
    if "Master Index" in df2.columns:
        ids2 = {norm(i) for i in df2["Master Index"].tolist()}
        rel["n_2days_flights"] = len(ids2)
        rel["n_in_parquet_flights"] = len(ids2 & {norm(i) for i in flight_rows})
        if "Master Index" in all_df.columns:
            m = df2.merge(all_df, on="Master Index", how="left", suffixes=("_2days", "_all"), indicator=True)
            both = m[m["_merge"] == "both"]
            rel["n_in_all_flights_header"] = int(len(both))
            for c in ("label", "flight_length", "date_diff", "hierarchy"):
                a, b = f"{c}_2days", f"{c}_all"
                if a in both.columns and b in both.columns:
                    same = (both[a] == both[b]) | (both[a].isna() & both[b].isna())
                    rel[f"{c}_equal_in_both_headers"] = {"n_equal": int(same.sum()), "n_different": int((~same).sum())}
            if "before_after_2days" in both.columns and "before_after_all" in both.columns:
                rel["before_after_2days_by_all_flights"] = table_to_dict(
                    pd.crosstab(both["before_after_2days"], both["before_after_all"])
                )
    out["relation_to_all_flights"] = rel
    return out


# ------------------------------------------------------------- console summary
def print_header(h: dict) -> None:
    print(f"rows: {h['n_rows']}   id column: {h['id_column']}   duplicate ids: {h['n_duplicate_ids']}")
    for c in h["columns"]:
        extra = ""
        s = c.get("stats")
        if s and s.get("n"):
            extra = f"  min={s['min']:.6g} median={s['quantiles']['0.5']:.6g} max={s['max']:.6g}"
        print(f"  {c['name']:<26}{c['dtype']:<9} unique={c['n_unique']:<7} null={c['n_null']}{extra}")
    for name, vc in h["value_counts"].items():
        if name == "label":
            continue
        print(f"value counts of {name} ({len(vc)} values): " + ", ".join(f"{k}:{v}" for k, v in list(vc.items())[:40]))
    if h["value_counts_skipped_columns"]:
        print("value counts skipped (more than %d unique): %s" % (MAX_VALUE_COUNTS, h["value_counts_skipped_columns"]))
    for name, tab in h["crosstabs"].items():
        print(f"{name} (rows = first name):")
        for key, d in tab.items():
            print(f"  {key:>6}  " + "  ".join(f"{k}:{v}" for k, v in d.items()))


def summarize(r: dict) -> None:
    p, x = r["parquet"], r["cross_checks"]
    print("\n=== all_flights/flight_header.csv ===")
    print_header(r["header"])

    print("\n=== all_flights parquet parts ===")
    print(
        f"parts: {p['n_parts']}   rows: {p['n_rows']}   size on disk: {p['total_bytes'] / 2**30:.2f} GiB   "
        f"schema consistent: {p['schema_consistent']}"
    )
    print(f"flight id column: {p['id_column']}   pandas index columns: {p['pandas_index_columns']}")
    print(f"metadata keys: {p['schema_metadata_keys']}   {p['units_note']}")
    for c in p["columns"]:
        rate = c["nan_rate"]
        line = f"  {c['name']:<24}{c['arrow_type']:<12} nan/null: {100 * rate:7.3f}%" if rate is not None else f"  {c['name']}"
        if "n_unique_values" in c:
            vals = c["unique_values"]
            shown = "" if vals is None else "  values=" + str(vals[:12]) + (" ..." if len(vals) > 12 else "")
            line += f"  unique={c['n_unique_values']}  max within one flight={c['max_distinct_values_within_one_flight']}{shown}"
        print(line)
    f = p["flights"]
    if f.get("id_column"):
        s = f["rows_per_flight"]
        print(
            f"flights: {f['n_flights']}   split across parts: {f['n_flights_split_across_parts']}   "
            f"rows per flight: min={s['min']:.0f} median={s['quantiles']['0.5']:.0f} mean={s['mean']:.0f} max={s['max']:.0f}"
        )
    else:
        print(f["note"])
    if x:
        print("\n=== all_flights header against parquet ===")
        print({k: v for k, v in x.items() if k != "parquet_rows_minus_header_flight_length"})
        d = x.get("parquet_rows_minus_header_flight_length")
        if d:
            st = d["stats"] or {}
            print(
                f"flight_length: compared={d['n_compared']} equal={d['n_equal']} different={d['n_different']}"
                + (f"  diff min={st['min']:.6g} median={st['quantiles']['0.5']:.6g} max={st['max']:.6g}" if st.get("n") else "")
            )

    t = r.get("two_days")
    print("\n=== 2days ===")
    if not t:
        print("no 2days/flight_header.csv found. The 2days part of the inspection was skipped.")
        return
    print(f"files (bytes): {t['files_bytes']}")
    print_header(t["header"])
    if "stats_csv" in t:
        s = t["stats_csv"]
        print(f"stats.csv: {s['n_rows']} rows, {len(s['columns'])} columns")
        print(f"  columns: {s['columns']}")
        print(f"  first column: {s['first_column']}")
    print("relation to all_flights:")
    for k, v in t["relation_to_all_flights"].items():
        print(f"  {k}: {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description="P1.5: inspect the NGAFID dataset.")
    ap.add_argument("--root", default="data/raw/ngafid/all_flights", help="folder with flight_header.csv and one_parq/")
    ap.add_argument("--two-days", default=None, help="folder with the 2days files (default: <root>/../2days)")
    ap.add_argument("--out", default="docs/inspect_ngafid.json")
    ap.add_argument("--id-col", default=None, help="name of the flight identifier column in the parquet parts (default: detect)")
    args = ap.parse_args()

    root = Path(args.root)
    header = root / "flight_header.csv"
    parts = sorted((root / "one_parq").glob("*.parquet"), key=natural_key)
    if not header.is_file():
        die(f"{header} does not exist.")
    if not parts:
        die(f"no *.parquet files in {root / 'one_parq'}.")

    print(f"reading {header}", file=sys.stderr)
    hinfo, df = inspect_header(header)
    print(f"reading {len(parts)} parquet parts", file=sys.stderr)
    pinfo, flight_rows = inspect_parquet(parts, args.id_col)
    two_dir = Path(args.two_days) if args.two_days else root.parent / "2days"
    print(f"reading {two_dir}", file=sys.stderr)

    report = {
        "task": "P1.5",
        "source": "NGAFID, Zenodo DOI 10.5281/zenodo.6624956, files all_flight.tar.gz and 2days.tar.gz",
        "root": args.root,
        "env": {"python": sys.version.split()[0], "pandas": pd.__version__, "pyarrow": pa.__version__, "numpy": np.__version__},
        "header": hinfo,
        "parquet": pinfo,
        "cross_checks": cross_check(df, flight_rows),
        "two_days": inspect_two_days(two_dir, df, flight_rows),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(clean(report), indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size} bytes)", file=sys.stderr)
    summarize(clean(report))


if __name__ == "__main__":
    main()
