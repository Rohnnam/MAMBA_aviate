"""Dev tool, not part of the product (P10.H, DEC-83): the web UI against SYNTHETIC reports in every state, so that every state can be looked at and photographed.

    python tests/webui_gallery.py [--mode all|one|five|empty|down] [--port 8503]

The fleet it serves (mode all):
  GAL-ATTENTION    three flights: no flag, flag with CONTEXT-DRIVEN, flag with VALIDATED (9 issue types, grounding, a stream running); the limits check finds nothing
  GAL-CAUTION-CTX  a flag, CONTEXT-DRIVEN; the limits check is "not configured"
  GAL-CAUTION-INC  a flag, INCONCLUSIVE; no issue type, no grounding, no attribution shares; one top sensor is not in the recording
  GAL-NOFLAG       three flights, no flag
  GAL-AWAITING     an aircraft with no report (a maintenance event is logged)
  GAL-ONE-ISSUE    one issue type, no expected sensors, no NTSB count; two limits crossed; a sensor name that the page cannot expand
  GAL-LONG         thirty flights, 19 issue types with long names
  GAL-XSS          markup, quotes and ampersands in every text a report carries
  GAL-NOLOG        a flag, but no sensor recording
  GAL-BROKEN       the latest report cannot be read; GAL-BROKEN2 has a fleet row that cannot be read
Nothing here is a flight of the real model. The numbers are made up.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounding.report import FlightReport  # noqa: E402
from serve import dashdata as dd  # noqa: E402
from serve import flightlog  # noqa: E402

CHANNELS = [c["name"] for c in yaml.safe_load((ROOT / "configs" / "channels_ngafid.yaml").read_text(encoding="utf-8"))["channels"]]
PHASES = [("taxi", 0, 120), ("takeoff", 120, 160), ("climb", 160, 600), ("cruise", 600, 1100), ("descent", 1100, 1350), ("approach_landing", 1350, 1450), ("taxi", 1450, 1500)]
ISSUES = ["engine run rough", "engine idle/rpm issue", "intake gasket leak/damage", "intake tube/bolt/seal/boot loose or damage", "cylinder compression issue", "cylinder crack/fail/need part repair",
          "engine failure/fire/time out", "oil cooler need maintenance", "baffle crack/damage/loose/miss"]
LONG_ISSUES = [f"issue type {i}: a very long name that goes on and on to see how the list wraps on a phone, number {i}" for i in range(1, 20)]
EXPECTED = ["E1 RPM", "E1 FFlow", "E1 EGT1", "E1 EGT2", "E1 EGT3", "E1 EGT4", "E1 CHT1", "E1 CHT2", "E1 CHT3", "E1 CHT4"]


class Down:
    base_url = "http://127.0.0.1:8000"

    def _x(self, *a, **k):
        raise dd.ApiError(dd.TEXT["api_down"].format(url=self.base_url, why="ConnectError"))

    fleet = state = reports = health = _x


def flight_x(seed, t=1500, drop=None):
    """A made-up recording, (t, 23), with the shape of a flight: climb, cruise, descent. `drop` names a channel with a stretch of missing values."""
    rng = np.random.default_rng(seed)
    n = len(CHANNELS)
    x = np.zeros((t, n))
    prof = np.interp(np.arange(t), [0, 120, 160, 600, 1100, 1350, 1450, 1500], [0, 0, 1, 1, 0.6, 0.2, 0.0, 0.0])  # 0..1: how high
    power = np.interp(np.arange(t), [0, 120, 160, 600, 1100, 1350, 1450, 1500], [0.2, 0.2, 1.0, 0.8, 0.5, 0.5, 0.2, 0.2])
    base = {"volt1": 27.8, "volt2": 27.6, "amp1": 8 + 6 * power, "amp2": 5 + 2 * power, "FQtyL": 24 - 4 * np.arange(t) / t, "FQtyR": 23.5 - 4 * np.arange(t) / t,
            "E1 FFlow": 3 + 11 * power, "E1 OilT": 120 + 75 * np.minimum(1, np.arange(t) / 600), "E1 OilP": 62 - 6 * power, "E1 RPM": 900 + 1600 * power,
            "OAT": 18 - 20 * prof, "IAS": 90 * power, "VSpd": np.gradient(prof * 5000, 8) * 60 / 60, "NormAc": 1 + 0 * prof, "AltMSL": 600 + 5000 * prof}
    for k in (1, 2, 3, 4):
        base[f"E1 CHT{k}"] = 200 + 150 * np.minimum(1, np.arange(t) / 500) * (0.7 + 0.3 * power) + 6 * k
        base[f"E1 EGT{k}"] = 900 + 500 * power + 15 * k
    for j, c in enumerate(CHANNELS):
        x[:, j] = base[c] + rng.normal(0, 0.01 * (np.abs(np.mean(base[c])) + 1), t)
    if drop in CHANNELS:
        x[300:340, CHANNELS.index(drop)] = np.nan
    return x


def report(aid, fid, score, flag=True, status="VALIDATED", issues=ISSUES, shares=(0.62, 0.2, 0.18), top=("E1 CHT2", "E1 OilP", "E1 RPM"), env=[], ata="73 Engine Fuel and Control",
           expected=EXPECTED, match=True, ntsb=3, grounded=True, summary="Summary of this report, as the service wrote it.", phases=PHASES):
    g = None
    if flag and issues and grounded:
        g = {"ata_chapter": ata, "poh_section": "7", "expected_channels": list(expected), "attribution_matches_expected": match}
        if ntsb is not None:
            g["ntsb_precedent_count"] = ntsb
    d = {
        "flight_id": fid, "aircraft_id": aid, "model_version": "ab12cd34ef56" + "0" * 52, "maintenance_score": score,
        "binary_flag": {"value": flag, "coverage_target": 0.9, "empirical_coverage": 0.8993}, "issue_class_set": list(issues) if flag else [], "validity_status": status,
        "validity_evidence": {"class_audit": {"excess_overlap_z": 110.5, "preconditions": {"r_eff": 17.2, "loudness_ratio": 0.13, "met": True}, "matched_pair_delta": -0.004},
                              "attribution": {"monitoring": shares[0] if shares else None, "mixed": shares[1] if shares else None, "operational": shares[2] if shares else None,
                                              "top_channels": list(top)}},
        "envelope_violations": env, "grounding": g, "phases": [{"phase": p, "start_s": float(a), "end_s": float(b)} for p, a, b in phases], "summary": summary,
    }
    return FlightReport.model_validate(d).to_dict()


class Gallery:
    base_url = "http://gallery.invalid"

    def __init__(self, mode, logs):
        self.logs = Path(logs)
        self.a = {}  # id -> {"reports": [...], "live": ..., "maint": ...}

        def put(aid, reports, live=None, maint=None, log=True, drop=None):
            self.a[aid] = {"reports": reports, "live": live, "maint": maint}
            if log:
                for i, r in enumerate(reports):
                    if isinstance(r, dict) and "flight_id" in r:
                        flightlog.write_log(self.logs, aid, r["flight_id"], flight_x(i + len(aid), drop=drop), CHANNELS, {"hz": 1})

        if mode in ("all", "one", "five"):
            put("GAL-ATTENTION", [report("GAL-ATTENTION", "g-001", 0.12, flag=False, status="INCONCLUSIVE"), report("GAL-ATTENTION", "g-002", 0.81, status="CONTEXT-DRIVEN", shares=(0.31, 0.2, 0.49)),
                                  report("GAL-ATTENTION", "g-003", 0.93)], live="g-004", maint="2026-11-02T08:30:00+00:00")
        if mode in ("all", "five"):
            put("GAL-CAUTION-CTX", [report("GAL-CAUTION-CTX", "c-001", 0.74, status="CONTEXT-DRIVEN", shares=(0.25, 0.1, 0.65), env="not configured", issues=ISSUES[:3])])
            put("GAL-NOFLAG", [report("GAL-NOFLAG", f"n-00{i}", s, flag=False, status="VALIDATED") for i, s in enumerate((0.02, 0.05, 0.01), 1)])
            put("GAL-AWAITING", [], maint="2026-10-19T00:00:00+00:00")
            put("GAL-CAUTION-INC", [report("GAL-CAUTION-INC", "i-001", 0.66, status="INCONCLUSIVE", issues=[], shares=None, top=("E1 CHT3", "E1 OilT", "volt1"), env="not configured")], drop="E1 OilT")
        if mode == "all":
            put("GAL-ONE-ISSUE", [report("GAL-ONE-ISSUE", "o-001", 0.9, issues=["oil cooler need maintenance"], ata="79 Oil", expected=[], match=None, ntsb=None, top=("E1 OilP", "GPS Alt", "E1 OilT"),
                                         env=[{"channel": "E1 OilP", "value": 18.5, "limit": "minimum 20 psi", "source": "POH 172S section 2"}, {"channel": "E1 CHT1", "value": 512.0,
                                                                                                                                                      "limit": "maximum 500 degF", "source": "POH 172S section 2"}])])
            put("GAL-LONG", [report("GAL-LONG", f"l-{i:03d}", float(np.clip(0.5 + 0.4 * np.sin(i / 3.0), 0, 1)), flag=i % 4 != 0, status=("VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE")[i % 3],
                                    issues=LONG_ISSUES) for i in range(30)])
            x = '<script>alert(1)</script> "quoted" & <b>bold</b>'
            put("GAL-XSS", [report("GAL-XSS", "x-001", 0.88, issues=[x, "<img src=x onerror=alert(1)>"], ata="73 " + x, expected=[x], top=("<img src=x onerror=alert(2)>", "E1 RPM", "E1 OilP"),
                                   env=[{"channel": x, "value": 1.5, "limit": x, "source": x}], summary=x)])
            put("GAL-NOLOG", [report("GAL-NOLOG", "z-001", 0.91)], log=False)
            self.a["GAL-BROKEN"] = {"reports": [report("GAL-BROKEN", "b-001", 0.3, flag=False), {"flight_id": "b-002", "maintenance_score": 0.4}], "live": None, "maint": None}
        if mode == "five":
            pass
        if mode == "one":
            self.a = {"GAL-ATTENTION": self.a["GAL-ATTENTION"]}

    def health(self):
        return {"http_status": 200, "status": "ok", "model_version": "ab12cd34ef56", "n_aircraft": len(self.a)}

    def fleet(self):
        out = []
        for aid in sorted(self.a):
            rs = [r for r in self.a[aid]["reports"] if isinstance(r, dict) and "binary_flag" in r]
            last = rs[-1] if rs else None
            out.append({"aircraft_id": aid, "n_flights": len(self.a[aid]["reports"]), "last_flight_id": last["flight_id"] if last else None, "last_report_at": "2026-11-20T10:00:00+00:00" if last else None,
                        "maintenance_score": last["maintenance_score"] if last else None, "validity_status": last["validity_status"] if last else None,
                        "flag_raised": last["binary_flag"]["value"] if last else None, "model_version": "ab12cd34ef56" if last else None, "live_flight_id": self.a[aid]["live"],
                        "last_maintenance_time": self.a[aid]["maint"]})
        if "GAL-BROKEN" in self.a:
            out.append({"aircraft_id": "GAL-BROKEN2", "n_flights": "many", "last_flight_id": "b-9", "validity_status": "VALIDATED", "flag_raised": True, "maintenance_score": "high"})
        return out

    def _known(self, aircraft_id):
        if aircraft_id not in self.a:  # what ApiClient says about an aircraft that the service does not know
            raise dd.ApiError(dd.TEXT["api_bad"].format(url=self.base_url, why="GET /v1/aircraft gave HTTP 404"))
        return self.a[aircraft_id]

    def state(self, aircraft_id):
        a = self._known(aircraft_id)
        return {"aircraft_id": aircraft_id, "n_flights": len(a["reports"]), "live": {"flight_id": a["live"], "step_count": 120} if a["live"] else None, "last_maintenance_time": a["maint"]}

    def reports(self, aircraft_id):
        return list(self._known(aircraft_id)["reports"])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="all", choices=("all", "one", "five", "empty", "down"))
    p.add_argument("--port", type=int, default=8503)
    a = p.parse_args(argv)
    import uvicorn

    from serve.webui.app import create_app

    tmp = tempfile.mkdtemp(prefix="webui_gallery_")
    client = Down() if a.mode == "down" else Gallery("empty" if a.mode == "empty" else a.mode, tmp)
    app = create_app(client=client, logs=tmp, root=ROOT, engineering="http://127.0.0.1:8501")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
