"""P10.3. serve/state_store.py and serve/constants.py (DEC-76 (g)). Real SQLite files in tmp_path; the reports are made by grounding.report.assemble from made-up numbers."""
import datetime as dt
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from grounding import report as rp
from serve import constants as sc
from serve import state_store as ss
from serve.state_store import BadValue, Duplicate, NotFound, StateStore, StoreError

ROOT = Path(__file__).resolve().parents[1]
VERSION = "cd" * 32
ENT = [{"class": f"Issue {k}", "ata_chapter": "79", "poh_section": "7.1", "poh_page": "7-1", "expected_channels": ["E1 OilT"], "ntsb_codes": [f"F:{k}"], "verified": True} for k in range(1, 20)]


def rep(aircraft="N1", flight="F1", p=0.9, lac=(False, True), **kw):
    a = dict(flight_id=flight, aircraft_id=aircraft, model_version=VERSION, p_before=p, lac_set=lac, coverage_target=0.9, empirical_coverage=0.9,
             issue_set=[0], class_audit={"z": 10.0, "matched_pair_delta": 0.0, "r_eff": 12.0, "loudness_ratio": 0.5, "n_before": 300},
             attribution={"monitoring": 0.5, "mixed": 0.3, "operational": 0.2, "top_channels": ["E1 OilT"]}, envelope_violations=[],
             phases=[{"phase": "taxi", "start_s": 0, "end_s": 60}], issue_entries=ENT, ntsb_counts=None,
             thresholds={"Z_STAR": 2560, "REFF_STAR": 5, "LOUD_STAR": 0.001953125, "DELTA_STAR": 0.02, "TAU_STAR": 0.7}, constants={"MIN_CLASS_FLIGHTS": 50, "ATTR_BAND": 0.05})
    a.update(kw)
    return rp.assemble(**a)


@pytest.fixture
def store(tmp_path):
    return StateStore(tmp_path / "state.db", embed_fifo=3)


def raw(store, sql, args=()):
    con = sqlite3.connect(str(store.path))
    try:
        cur = con.execute(sql, args)
        con.commit()
        return cur.fetchall()
    finally:
        con.close()


# ---------------------------------------------------------------------------------------------- constants and the file
def test_service_constants_are_the_plan_values():
    assert sc.service_constants() == {"CONFORMAL_ALPHA": 0.1, "EMBED_FIFO": 50, "WS_SCORE_INTERVAL_S": 10}


def test_service_constants_refuse_a_changed_or_missing_value(tmp_path):
    import yaml
    good = {"service": dict(sc.PLAN_SERVICE)}
    def put(d):
        p = tmp_path / "c.yaml"
        p.write_text(yaml.safe_dump(d))
        return p
    assert sc.service_constants(put(good)) == sc.PLAN_SERVICE
    for key, val in (("EMBED_FIFO", 49), ("CONFORMAL_ALPHA", 0.05), ("WS_SCORE_INTERVAL_S", 5)):
        bad = {"service": {**sc.PLAN_SERVICE, key: val}}
        with pytest.raises(ValueError, match=key):
            sc.service_constants(put(bad))
    for key in sc.PLAN_SERVICE:
        missing = {"service": {k: v for k, v in sc.PLAN_SERVICE.items() if k != key}}
        with pytest.raises(ValueError, match=key):
            sc.service_constants(put(missing))
    with pytest.raises(ValueError, match="section service"):
        sc.service_constants(put({"other": {}}))


def test_the_default_fifo_is_the_plan_constant(tmp_path):
    assert StateStore(tmp_path / "a.db").embed_fifo == 50


def test_schema_and_pragmas(store):
    names = {r[0] for r in raw(store, "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    assert names == set(ss.TABLES)
    assert raw(store, "PRAGMA user_version")[0][0] == ss.SCHEMA_VERSION
    assert raw(store, "PRAGMA journal_mode")[0][0].lower() == "wal"
    assert store.integrity_ok()


def test_reopening_keeps_the_data(tmp_path):
    a = StateStore(tmp_path / "s.db", embed_fifo=3)
    a.add_report(rep())
    b = StateStore(tmp_path / "s.db", embed_fifo=3)
    assert b.get_report("N1", "F1") == rep() and b.list_aircraft() == ["N1"]


def test_a_file_that_is_not_a_store_is_refused(tmp_path):
    (tmp_path / "x.db").write_bytes(b"this is not a sqlite file" * 100)
    with pytest.raises(StoreError):
        StateStore(tmp_path / "x.db")
    other = tmp_path / "o.db"
    con = sqlite3.connect(str(other)); con.execute("CREATE TABLE t(a)"); con.commit(); con.close()
    with pytest.raises(StoreError, match="not a FleetState store"):
        StateStore(other)
    wrong = tmp_path / "w.db"
    StateStore(wrong)
    con = sqlite3.connect(str(wrong)); con.execute("PRAGMA user_version=2"); con.commit(); con.close()
    with pytest.raises(StoreError, match="schema"):
        StateStore(wrong)
    with pytest.raises(BadValue):
        StateStore(":memory:")


def test_an_empty_file_with_another_schema_version_is_refused(tmp_path):
    p = tmp_path / "v.db"
    con = sqlite3.connect(str(p)); con.execute("PRAGMA user_version=5"); con.commit(); con.close()
    with pytest.raises(StoreError, match="schema"):
        StateStore(p)


def test_the_connections_of_the_store_enforce_foreign_keys(store):
    con = store._connect()
    try:
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("INSERT INTO maintenance(aircraft_id, event_time, description, recorded_at, cleared_live_state) VALUES ('ghost', '2026-01-01', '', 'x', 0)")
        with pytest.raises(sqlite3.IntegrityError):
            con.execute("INSERT INTO live_state(aircraft_id, flight_id, bundle, step_count, meta_json, updated_at) VALUES ('ghost', 'f', x'00', 0, '{}', 'x')")
    finally:
        con.close()
    assert store.list_aircraft() == []


def test_the_folder_is_made(tmp_path):
    s = StateStore(tmp_path / "a" / "b" / "s.db")
    assert s.list_aircraft() == [] and (tmp_path / "a" / "b" / "s.db").is_file()


def test_the_clock_is_injectable_and_times_are_utc(tmp_path):
    t = dt.datetime(2026, 11, 21, 12, 0, 5, tzinfo=dt.timezone(dt.timedelta(hours=5, minutes=30)))
    s = StateStore(tmp_path / "s.db", clock=lambda: t)
    s.add_report(rep())
    assert s.state_info("N1")["created_at"] == "2026-11-21T06:30:05Z" and s.state_info("N1")["last_report_at"] == "2026-11-21T06:30:05Z"


# ---------------------------------------------------------------------------------------------- ids
@pytest.mark.parametrize("bad", ["", "a b", "a/b", "../x", "x" * 65, "é", None, 5, "a;b", "a\nb"])
def test_bad_ids_are_refused_everywhere(store, bad):
    for call in (lambda: store.ensure_aircraft(bad), lambda: store.aircraft_exists(bad), lambda: store.get_live(bad), lambda: store.clear_live(bad),
                 lambda: store.state_info(bad), lambda: store.list_reports(bad), lambda: store.push_embedding(bad, "f", [1.0]), lambda: store.push_embedding("a", bad, [1.0]),
                 lambda: store.put_live(bad, "f", b"x", 1), lambda: store.put_live("a", bad, b"x", 1), lambda: store.record_maintenance(bad, "2026-01-01"), lambda: store.get_report("a", bad)):
        with pytest.raises(BadValue):
            call()
    assert store.list_aircraft() == []


def test_good_ids(store):
    for good in ("N172SP", "a.b_c-1", "x" * 64, "0"):
        assert store.ensure_aircraft(good) is True
        assert store.ensure_aircraft(good) is False
    assert store.aircraft_exists("N172SP") and not store.aircraft_exists("other")


def test_unknown_aircraft_is_not_found(store):
    for call in (lambda: store.get_live("zz"), lambda: store.clear_live("zz"), lambda: store.state_info("zz"), lambda: store.list_reports("zz"), lambda: store.count_reports("zz"),
                 lambda: store.get_embeddings("zz"), lambda: store.get_report("zz", "f"), lambda: store.list_maintenance("zz")):
        with pytest.raises(NotFound):
            call()


# ---------------------------------------------------------------------------------------------- reports
def test_report_round_trip_and_implicit_aircraft(store):
    r = rep()
    seq = store.add_report(r)
    assert seq == 1 and store.list_aircraft() == ["N1"]
    assert store.get_report("N1", "F1") == r and store.count_reports("N1") == 1
    assert json.loads(raw(store, "SELECT report_json FROM flights")[0][0]) == r.to_dict()


def test_reports_are_written_once(store):
    store.add_report(rep())
    with pytest.raises(Duplicate):
        store.add_report(rep(p=0.1))
    assert store.get_report("N1", "F1").maintenance_score == 0.9 and store.count_reports("N1") == 1


def test_the_same_flight_id_on_two_aircraft_is_fine(store):
    store.add_report(rep("N1", "F1"))
    store.add_report(rep("N2", "F1", p=0.2))
    assert store.get_report("N1", "F1").maintenance_score == 0.9 and store.get_report("N2", "F1").maintenance_score == 0.2


def test_missing_flight_is_not_found(store):
    store.ensure_aircraft("N1")
    with pytest.raises(NotFound):
        store.get_report("N1", "nope")
    with pytest.raises(BadValue):
        store.get_report("N1", "no pe")


def test_only_a_flight_report_is_stored(store):
    with pytest.raises(BadValue):
        store.add_report(rep().to_dict())
    assert store.list_aircraft() == []


def test_list_reports_order_and_paging(store):
    for i in range(5):
        store.add_report(rep(flight=f"F{i}"))
    assert [r.flight_id for r in store.list_reports("N1")] == ["F4", "F3", "F2", "F1", "F0"]
    assert [r.flight_id for r in store.list_reports("N1", newest_first=False)] == ["F0", "F1", "F2", "F3", "F4"]
    assert [r.flight_id for r in store.list_reports("N1", limit=2, offset=1)] == ["F3", "F2"]
    assert store.list_reports("N1", offset=9) == []
    for kw in (dict(limit=0), dict(limit=ss.MAX_PAGE + 1), dict(offset=-1), dict(limit="5"), dict(limit=True)):
        with pytest.raises(BadValue):
            store.list_reports("N1", **kw)


def test_a_stored_report_that_breaks_the_schema_is_not_returned(store):
    store.add_report(rep())
    raw(store, "UPDATE flights SET report_json=?", (json.dumps({"flight_id": "F1"}),))
    with pytest.raises(StoreError, match="FlightReport schema"):
        store.get_report("N1", "F1")
    with pytest.raises(StoreError):
        store.list_reports("N1")


# ---------------------------------------------------------------------------------------------- live state
def test_live_state_round_trip_and_replace(store):
    assert store.ensure_aircraft("N1") and store.get_live("N1") is None
    store.put_live("N1", "F1", b"\x00\x01\x02", 10, {"carry": {"a": 1.5}})
    live = store.get_live("N1")
    assert live["flight_id"] == "F1" and live["bundle"] == b"\x00\x01\x02" and live["step_count"] == 10 and live["meta"] == {"carry": {"a": 1.5}} and isinstance(live["bundle"], bytes)
    store.put_live("N1", "F2", bytearray(b"zz"), 0)
    live = store.get_live("N1")
    assert (live["flight_id"], live["bundle"], live["step_count"], live["meta"]) == ("F2", b"zz", 0, {})
    assert raw(store, "SELECT COUNT(*) FROM live_state")[0][0] == 1
    assert store.clear_live("N1") is True and store.clear_live("N1") is False and store.get_live("N1") is None


@pytest.mark.parametrize("kw", [dict(bundle=b""), dict(bundle="text"), dict(bundle=None), dict(bundle=b"x" * (ss.MAX_BUNDLE_BYTES + 1)), dict(step_count=-1), dict(step_count=1.5),
                                dict(step_count=True), dict(meta={"x": float("nan")}), dict(meta={"x": object()}), dict(meta={"x": float("inf")})])
def test_bad_live_state_is_refused(store, kw):
    args = dict(bundle=b"x", step_count=1, meta=None)
    args.update(kw)
    with pytest.raises(BadValue):
        store.put_live("N1", "F1", args["bundle"], args["step_count"], args["meta"])
    assert store.list_aircraft() == []


# ---------------------------------------------------------------------------------------------- the FIFO of representations
def test_fifo_keeps_the_newest_and_drops_the_oldest(store):
    for i in range(5):
        kept = store.push_embedding("N1", f"F{i}", [float(i), 0.0])
        assert kept == min(i + 1, 3)
    ids, arr = store.get_embeddings("N1")
    assert ids == ["F2", "F3", "F4"] and arr.shape == (3, 2) and arr.dtype == np.float32 and arr[:, 0].tolist() == [2.0, 3.0, 4.0]


def test_fifo_is_per_aircraft(store):
    for i in range(4):
        store.push_embedding("N1", f"F{i}", [1.0])
    store.push_embedding("N2", "F0", [2.0])
    assert len(store.get_embeddings("N1")[0]) == 3 and store.get_embeddings("N2")[0] == ["F0"]


def test_empty_fifo(store):
    store.ensure_aircraft("N1")
    ids, arr = store.get_embeddings("N1")
    assert ids == [] and arr.shape == (0, 0)


def test_values_are_stored_as_float32(store):
    store.push_embedding("N1", "F0", np.array([1, 2, 3], dtype=np.int64))
    store.push_embedding("N1", "F1", np.array([0.1, 0.2, 0.3], dtype=np.float64))
    _, arr = store.get_embeddings("N1")
    assert arr.dtype == np.float32 and np.allclose(arr[1], [0.1, 0.2, 0.3], atol=1e-7) and arr[0].tolist() == [1.0, 2.0, 3.0]


@pytest.mark.parametrize("bad", [[], [[1.0, 2.0]], [float("nan")], [float("inf")], ["a", "b"], 5, np.zeros(ss.MAX_EMBED_DIM + 1), np.array([True, False])])
def test_bad_embeddings_are_refused(store, bad):
    with pytest.raises(BadValue):
        store.push_embedding("N1", "F0", bad)
    assert store.list_aircraft() == []  # the failed write made no aircraft


def test_dimension_must_not_change(store):
    store.push_embedding("N1", "F0", [1.0, 2.0])
    with pytest.raises(BadValue, match="2"):
        store.push_embedding("N1", "F1", [1.0, 2.0, 3.0])
    assert store.get_embeddings("N1")[0] == ["F0"]


def test_a_flight_has_one_representation(store):
    store.push_embedding("N1", "F0", [1.0])
    with pytest.raises(Duplicate):
        store.push_embedding("N1", "F0", [2.0])
    assert store.get_embeddings("N1")[1].tolist() == [[1.0]]


def test_embed_fifo_must_be_positive(tmp_path):
    with pytest.raises(BadValue):
        StateStore(tmp_path / "a.db", embed_fifo=0)


# ---------------------------------------------------------------------------------------------- the end of a flight, all or nothing
def test_finish_flight_does_all_three(store):
    store.put_live("N1", "F1", b"bundle", 5)
    out = store.finish_flight(rep(), [0.5, 0.25])
    assert out == {"seq": 1, "n_embeddings": 1, "ended_live_state": True}
    assert store.get_live("N1") is None and store.get_report("N1", "F1") == rep() and store.get_embeddings("N1")[0] == ["F1"]


def test_finish_flight_keeps_the_live_state_of_another_flight(store):
    store.put_live("N1", "F2", b"other", 5)
    assert store.finish_flight(rep(flight="F1"), [1.0])["ended_live_state"] is False
    assert store.get_live("N1")["flight_id"] == "F2"


def test_finish_flight_with_no_live_state_still_works(store):
    assert store.finish_flight(rep(), [1.0])["ended_live_state"] is False and store.count_reports("N1") == 1


def test_finish_flight_fifo_trim(store):
    for i in range(5):
        out = store.finish_flight(rep(flight=f"F{i}"), [float(i)])
    assert out["n_embeddings"] == 3 and store.count_reports("N1") == 5 and store.get_embeddings("N1")[0] == ["F2", "F3", "F4"]


def snapshot(store):
    return {t: raw(store, f"SELECT * FROM {t} ORDER BY 1") for t in ss.TABLES}


def test_a_duplicate_report_changes_nothing(store):
    store.finish_flight(rep(), [1.0])
    store.put_live("N1", "F1", b"live", 3)
    before = snapshot(store)
    with pytest.raises(Duplicate):
        store.finish_flight(rep(p=0.2), [9.0])
    assert snapshot(store) == before


def test_a_bad_vector_rolls_the_report_back(store):
    store.put_live("N1", "F1", b"live", 3)
    store.push_embedding("N1", "F0", [1.0, 2.0, 3.0])
    before = snapshot(store)
    for bad in ([1.0], [float("nan"), 1.0, 1.0], []):
        with pytest.raises(BadValue):
            store.finish_flight(rep(), bad)
        assert snapshot(store) == before


def test_a_bad_vector_for_a_new_aircraft_leaves_no_aircraft(store):
    with pytest.raises(BadValue):
        store.finish_flight(rep("N9"), [float("nan")])
    assert not store.aircraft_exists("N9") and store.list_aircraft() == []


def test_an_existing_representation_rolls_the_report_back(store):
    store.push_embedding("N1", "F1", [1.0])
    before = snapshot(store)
    with pytest.raises(Duplicate):
        store.finish_flight(rep(), [2.0])
    assert snapshot(store) == before and store.count_reports("N1") == 0 if store.aircraft_exists("N1") else True


# ---------------------------------------------------------------------------------------------- maintenance (P10.7, D1, D2)
def test_maintenance_clears_live_state_and_keeps_the_rest(store):
    store.finish_flight(rep(flight="F0"), [1.0])
    store.put_live("N1", "F1", b"live", 7)
    out = store.record_maintenance("N1", "2026-11-01T08:30:00+00:00", "  oil change \n")
    assert out["cleared_live_state"] is True and out["description"] == "oil change" and out["event_time"] == "2026-11-01T08:30:00+00:00" and out["id"] == 1
    assert store.get_live("N1") is None and store.count_reports("N1") == 1 and store.get_embeddings("N1")[0] == ["F0"]
    again = store.record_maintenance("N1", "2026-11-02")
    assert again["cleared_live_state"] is False and again["id"] == 2
    assert [m["event_time"] for m in store.list_maintenance("N1")] == ["2026-11-01T08:30:00+00:00", "2026-11-02"]
    assert store.list_maintenance("N1")[0]["description"] == "oil change" and raw(store, "SELECT description FROM maintenance ORDER BY id")[0][0] == "oil change"
    assert store.list_maintenance("N1")[0]["cleared_live_state"] is True


def test_maintenance_for_a_new_aircraft_makes_it(store):
    store.record_maintenance("N7", "2026-11-01")
    assert store.aircraft_exists("N7")


def test_maintenance_leaves_other_aircraft_alone(store):
    store.put_live("N1", "F1", b"a", 1)
    store.put_live("N2", "F1", b"b", 1)
    store.record_maintenance("N1", "2026-11-01")
    assert store.get_live("N1") is None and store.get_live("N2")["bundle"] == b"b"


@pytest.mark.parametrize("when", ["", "yesterday", "2026-13-01", "2026-11-31", None, 20261101, "01/11/2026", "   "])
def test_a_bad_event_time_is_refused_and_changes_nothing(store, when):
    store.put_live("N1", "F1", b"live", 1)
    with pytest.raises(BadValue):
        store.record_maintenance("N1", when)
    assert store.get_live("N1") is not None and store.list_maintenance("N1") == []


@pytest.mark.parametrize("text", ["x" * (ss.MAX_DESCRIPTION + 1), "a\x00b", "a\x1bb", 5, None])
def test_a_bad_description_is_refused(store, text):
    store.put_live("N1", "F1", b"live", 1)
    with pytest.raises(BadValue):
        store.record_maintenance("N1", "2026-11-01", text)
    assert store.get_live("N1") is not None


def test_the_longest_description_and_tabs_are_fine(store):
    assert store.record_maintenance("N1", "2026-11-01", "a\tb\n" + "x" * (ss.MAX_DESCRIPTION - 4))["description"]


def test_a_failure_in_the_middle_of_maintenance_rolls_back(store):
    store.put_live("N1", "F1", b"live", 1)
    raw(store, "DROP TABLE maintenance")
    with pytest.raises(sqlite3.OperationalError):
        store.record_maintenance("N1", "2026-11-01")
    assert store.get_live("N1")["bundle"] == b"live"  # the delete of the live state was rolled back with the failed insert


# ---------------------------------------------------------------------------------------------- views
def test_state_info(store):
    store.ensure_aircraft("N1")
    info = store.state_info("N1")
    assert (info["n_flights"], info["last_flight_id"], info["live"], info["n_embeddings"], info["embedding_dim"], info["n_maintenance"], info["last_maintenance_time"]) == (0, None, None, 0, None, 0, None)
    store.finish_flight(rep(flight="F0"), [1.0, 2.0])
    store.finish_flight(rep(flight="F1"), [1.0, 2.0])
    store.put_live("N1", "F2", b"x" * 100, 42)
    store.record_maintenance("N1", "2026-10-01")
    store.put_live("N1", "F3", b"y" * 65, 9)
    info = store.state_info("N1")
    assert info["n_flights"] == 2 and info["last_flight_id"] == "F1" and info["last_model_version"] == VERSION and info["n_embeddings"] == 2 and info["embedding_dim"] == 2
    assert info["live"] == {"flight_id": "F3", "step_count": 9, "updated_at": info["live"]["updated_at"], "bundle_bytes": 65}
    assert info["n_maintenance"] == 1 and info["last_maintenance_time"] == "2026-10-01" and info["embed_fifo"] == 3
    json.dumps(info)  # plain JSON: no bytes, no arrays


def test_fleet(store):
    assert store.fleet() == []
    store.ensure_aircraft("N3")
    store.finish_flight(rep("N2", "A", p=0.1, lac=(True, False)), [1.0])
    store.finish_flight(rep("N2", "B", p=0.8), [1.0])      # the latest of N2 is B, whatever the times are
    store.finish_flight(rep("N1", "A", p=0.6), [1.0])
    store.put_live("N1", "B", b"x", 1)
    store.record_maintenance("N2", "2026-10-05")
    f = store.fleet()
    assert [x["aircraft_id"] for x in f] == ["N1", "N2", "N3"]
    n1, n2, n3 = f
    assert (n1["last_flight_id"], n1["maintenance_score"], n1["flag_raised"], n1["live_flight_id"], n1["n_flights"]) == ("A", 0.6, True, "B", 1)
    assert (n2["last_flight_id"], n2["maintenance_score"], n2["n_flights"], n2["last_maintenance_time"], n2["live_flight_id"]) == ("B", 0.8, 2, "2026-10-05", None)
    assert n2["validity_status"] in rp.STATUSES and n2["model_version"] == VERSION
    assert (n3["last_flight_id"], n3["maintenance_score"], n3["validity_status"], n3["flag_raised"], n3["n_flights"], n3["live_flight_id"]) == (None, None, None, None, 0, None)
    json.dumps(f)


# ---------------------------------------------------------------------------------------------- sharing the file
def test_two_store_objects_share_one_file(tmp_path):
    a, b = StateStore(tmp_path / "s.db", embed_fifo=3), StateStore(tmp_path / "s.db", embed_fifo=3)
    a.finish_flight(rep(), [1.0])
    assert b.get_report("N1", "F1") == rep() and b.fleet()[0]["aircraft_id"] == "N1"
    b.record_maintenance("N1", "2026-11-01")
    assert a.list_maintenance("N1")[0]["event_time"] == "2026-11-01"


def test_many_threads_write_at_once(tmp_path):
    s = StateStore(tmp_path / "s.db", embed_fifo=5)
    def work(k):
        for j in range(6):
            s.finish_flight(rep(f"N{k % 2}", f"T{k}_{j}"), [float(k), float(j)])
            s.put_live(f"N{k % 2}", f"L{k}_{j}", b"x", j)
        return k
    with ThreadPoolExecutor(8) as ex:
        assert sorted(ex.map(work, range(8))) == list(range(8))
    assert s.count_reports("N0") == 24 and s.count_reports("N1") == 24
    assert len(s.get_embeddings("N0")[0]) == 5 and len(s.get_embeddings("N1")[0]) == 5 and s.integrity_ok()


def test_a_write_transaction_takes_the_lock_when_it_starts(store):
    """BEGIN IMMEDIATE: a second writer waits for the first to end, also when the first has not written yet (a read that is followed by a write cannot be refused half way).
    Measured from the moment the first one starts to hold the lock, so a slow machine cannot make the test fail."""
    import time
    started, hold = threading.Event(), {}
    def holder():
        with store._tx(write=True):
            hold["from"] = time.monotonic()
            started.set()
            time.sleep(0.4)
    th = threading.Thread(target=holder)
    th.start()
    assert started.wait(5)
    store.ensure_aircraft("N1")
    after = time.monotonic() - hold["from"]
    th.join()
    assert after >= 0.35


def test_calls_that_read_and_then_write_do_not_fail_under_threads(tmp_path):
    s = StateStore(tmp_path / "s.db", embed_fifo=4)
    s.ensure_aircraft("N1")
    errors = []
    def work(k):
        try:
            for j in range(25):
                s.put_live("N1", f"L{k}", b"x", j)
                s.clear_live("N1")
                s.record_maintenance("N1", "2026-11-01")
                s.finish_flight(rep("N1", f"T{k}_{j}"), [float(j)])
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))
    threads = [threading.Thread(target=work, args=(k,)) for k in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and s.count_reports("N1") == 150 and len(s.list_maintenance("N1")) == 150 and s.integrity_ok()

