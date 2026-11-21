"""P10C: serve/ingest.py (P10.5): reading an uploaded flight and checking its channels (DEC-77 (d))."""
import io

import numpy as np
import pandas as pd
import pytest

import p10c_toy as T
from serve import ingest

NAMES, _ = T.load_channels()


def frame(t=30, seed=0):
    return pd.DataFrame(T.synth_flight(seed, t=t, missing=False), columns=NAMES)


def csv_bytes(df, **kw):
    return df.to_csv(index=False, **kw).encode("utf-8")


def parquet_bytes(df):
    buf = io.BytesIO()
    df.to_parquet(buf)
    return buf.getvalue()


def test_csv_gives_float32_in_channel_order():
    df = frame()
    x = ingest.read_flight(csv_bytes(df[NAMES[::-1]]), "f.csv", NAMES)  # the columns come in another order
    assert x.dtype == np.float32 and x.shape == (30, len(NAMES))
    assert np.array_equal(x, df[NAMES].to_numpy(dtype=np.float64).astype(np.float32))


def test_parquet_and_csv_agree():
    df = frame()
    a = ingest.read_flight(csv_bytes(df), "f.csv", NAMES)
    b = ingest.read_flight(parquet_bytes(df), "f.parquet", NAMES)
    assert np.array_equal(a, b)


def test_format_by_suffix_then_by_magic_bytes():
    df = frame()
    pq = parquet_bytes(df)
    assert ingest.detect_format(pq, "x.csv") == "csv" and ingest.detect_format(b"a,b\n1,2\n", "x.parquet") == "parquet" and ingest.detect_format(b"a,b\n", "x.pq") == "parquet"
    assert ingest.detect_format(pq, "noname") == "parquet" and ingest.detect_format(pq, None) == "parquet"
    assert ingest.detect_format(b"a,b\n1,2\n", "noname") == "csv"
    assert np.array_equal(ingest.read_flight(pq, "upload.bin", NAMES), ingest.read_flight(csv_bytes(df), "upload.bin", NAMES))


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_missing_channels_are_listed_in_channel_file_order(fmt):
    df = frame().drop(columns=["E1 OilT", "volt1", "IAS"])
    data = csv_bytes(df) if fmt == "csv" else parquet_bytes(df)
    with pytest.raises(ingest.IngestError) as e:
        ingest.read_flight(data, f"f.{fmt}", NAMES)
    assert e.value.missing_channels == [c for c in NAMES if c in ("E1 OilT", "volt1", "IAS")]
    d = e.value.detail()
    assert d["missing_channels"] == e.value.missing_channels and "3 of 23" in d["message"]


def test_other_columns_are_ignored():
    df = frame()
    df["notes"] = "x"
    df["extra"] = 1.0
    assert ingest.read_flight(csv_bytes(df), "f.csv", NAMES).shape == (30, 23)


def test_missing_tokens_and_infinities_become_nan():
    df = frame().astype(object)
    df.loc[0, "OAT"] = ""
    df.loc[1, "OAT"] = "NaN"
    df.loc[2, "OAT"] = "NA"
    df.loc[3, "OAT"] = "n/a"
    df.loc[4, "OAT"] = "null"
    df.loc[5, "OAT"] = "None"
    df.loc[6, "OAT"] = " nan "
    df.loc[7, "OAT"] = "inf"
    df.loc[8, "OAT"] = "-Infinity"
    df.loc[9, "OAT"] = "1e999"
    x = ingest.read_flight(csv_bytes(df), "f.csv", NAMES)
    j = NAMES.index("OAT")
    assert np.isnan(x[:10, j]).all() and np.isfinite(x[10:, j]).all()
    assert not np.isinf(x).any()


def test_parquet_nulls_and_infinities_become_nan():
    df = frame()
    df.loc[3, "OAT"] = np.nan
    df.loc[4, "OAT"] = np.inf
    x = ingest.read_flight(parquet_bytes(df), "f.parquet", NAMES)
    j = NAMES.index("OAT")
    assert np.isnan(x[3, j]) and np.isnan(x[4, j]) and np.isfinite(x[5:, j]).all()


def test_text_that_is_not_a_number_is_refused_with_its_place():
    df = frame().astype(object)
    df.loc[4, "IAS"] = "fast"
    with pytest.raises(ingest.IngestError, match=r"'IAS', row 5"):
        ingest.read_flight(csv_bytes(df), "f.csv", NAMES)


def test_parquet_text_column_and_bool_column_are_refused():
    df = frame()
    df["IAS"] = "x"
    with pytest.raises(ingest.IngestError, match="not numeric"):
        ingest.read_flight(parquet_bytes(df), "f.parquet", NAMES)
    df = frame()
    df["IAS"] = True
    with pytest.raises(ingest.IngestError, match="not numeric"):
        ingest.read_flight(parquet_bytes(df), "f.parquet", NAMES)


def test_duplicate_column_names_are_refused():
    text = ",".join(NAMES + ["IAS"]) + "\n" + ",".join(["1"] * (len(NAMES) + 1)) + "\n"
    with pytest.raises(ingest.IngestError, match="duplicate"):
        ingest.read_flight(text.encode(), "f.csv", NAMES)


def test_empty_file_no_rows_and_bad_bytes_are_refused():
    for data in (b"", bytearray()):
        with pytest.raises(ingest.IngestError, match="empty"):
            ingest.read_flight(data, "f.csv", NAMES)
    with pytest.raises(ingest.IngestError, match="no rows"):
        ingest.read_flight((",".join(NAMES) + "\n").encode(), "f.csv", NAMES)
    with pytest.raises(ingest.IngestError, match="UTF-8"):
        ingest.read_flight(b"\xff\xfe\x00\x01", "f.csv", NAMES)
    with pytest.raises(ingest.IngestError, match="parquet"):
        ingest.read_flight(b"PAR1 this is not a parquet file", "f.parquet", NAMES)


def test_row_and_size_limits():
    df = frame(t=12)
    with pytest.raises(ingest.IngestError, match="12 rows; the limit is 10"):
        ingest.read_flight(csv_bytes(df), "f.csv", NAMES, max_rows=10)
    assert ingest.read_flight(csv_bytes(df), "f.csv", NAMES, max_rows=12).shape[0] == 12
    with pytest.raises(ingest.IngestError, match="11 rows; the limit is 10"):  # one row over the limit
        ingest.read_flight(csv_bytes(frame(t=11)), "f.csv", NAMES, max_rows=10)
    assert ingest.read_flight(csv_bytes(frame(t=10)), "f.csv", NAMES, max_rows=10).shape[0] == 10
    data = csv_bytes(df)
    with pytest.raises(ingest.IngestError, match="the limit is"):
        ingest.read_flight(data, "f.csv", NAMES, max_bytes=len(data) - 1)
    assert ingest.MAX_FLIGHT_ROWS == 50000 and ingest.MAX_UPLOAD_BYTES == 64 * 1024 * 1024


def test_timestep_sorts_the_rows_stably_and_is_not_a_channel():
    df = frame(t=8)
    order = [3, 1, 0, 2, 7, 5, 4, 6]
    shuffled = df.iloc[order].copy()
    shuffled["timestep"] = order
    x = ingest.read_flight(csv_bytes(shuffled), "f.csv", NAMES)
    assert np.array_equal(x, df[NAMES].to_numpy().astype(np.float32))
    tie = df.copy()
    tie["timestep"] = [0, 0, 1, 1, 2, 2, 3, 3]  # equal timesteps keep the file order
    assert np.array_equal(ingest.read_flight(csv_bytes(tie), "f.csv", NAMES), df[NAMES].to_numpy().astype(np.float32))
    bad = df.copy()
    bad["timestep"] = [0, 1, 2, np.nan, 4, 5, 6, 7]
    with pytest.raises(ingest.IngestError, match="timestep"):
        ingest.read_flight(csv_bytes(bad), "f.csv", NAMES)


def test_default_flight_id():
    data = b"abc"
    assert ingest.default_flight_id(data, "my_flight-7.csv") == "my_flight-7"
    assert ingest.default_flight_id(data, "dir/sub/F1.parquet") == "F1"
    assert ingest.default_flight_id(data, "C:\\x\\F2.PQ") == "F2"
    import hashlib

    h = hashlib.sha256(data).hexdigest()[:16]
    assert ingest.default_flight_id(data, "bad name.csv") == h and ingest.default_flight_id(data, None) == h and ingest.default_flight_id(data, "") == h
    assert ingest.default_flight_id(data, "x" * 70 + ".csv") == h  # longer than the id pattern allows


def test_utf8_bom_and_spaces_after_commas():
    df = frame(t=5)
    data = b"\xef\xbb\xbf" + csv_bytes(df)
    assert ingest.read_flight(data, "f.csv", NAMES).shape == (5, 23)
    text = ", ".join(NAMES) + "\n" + "\n".join(", ".join(str(v) for v in row) for row in df[NAMES].to_numpy()) + "\n"
    assert np.array_equal(ingest.read_flight(text.encode(), "f.csv", NAMES), df[NAMES].to_numpy().astype(np.float32))
