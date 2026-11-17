"""DEC-62 is in docs/decisions.md once, after DEC-61, and says what the code does."""
import re
from pathlib import Path

import pytest

from audit import oof
from audit import p8_constants as pc
from audit import p8_instances as pi
from audit import p8_suite as su

pytest.importorskip("train.train_p8c")
from train import run_p8c as rp  # noqa: E402
from train import train_p8c as tp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def dec62():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-62$", text, flags=re.M)) == 1
    assert text.index("## DEC-61") < text.index("## DEC-62")
    return text[text.index("## DEC-62"):]


def test_dec62_names_its_parts():
    d = dec62()
    for key in ("(a) Number of this record", "(b) The runs", "7 runs: F5a, F5b, F5c, F6, F7a, F7b, F7c", "F8 is the F* fold-0 seed-0 run", "(c) The planted conditions",
                "(d) The training is the training of F*", "train.train_ngafid.fit", "(e) Checks before the first step", "(f) Smoke runs", "runs/_p8_smoke/",
                "(g) Removal test (P8.10)", "(h) Reproduction gate", "(i) Statistics of the included instances (P8.11)", "(j) Records and G8.5", "docs/results/P8_instances.json",
                "docs/results/P8C_suite.json", "(k) No rule looks at a trained-model number", "FB8.1", "(l) A run that fails", "(m) GPU time", "2.06 +- 0.53",
                "Risks disclosed before the numbers (R8)", "(7) My reading in (i)", "D13", "R7", "R11", "R14", "No suite model has been trained"):
        assert key in d, key


def test_dec62_matches_the_constants_and_the_code():
    d = dec62()
    c = pc.constants()
    assert su.DEC == tp.DEC == "DEC-62" and rp.FOLD == su.FOLD == 0 and rp.SEED == su.SEED == 0
    assert list(su.ORDER) == ["F5a", "F5b", "F5c", "F6", "F7a", "F7b", "F7c"] and [r["instance"] for r in rp.stage_runs("suite")] == list(su.ORDER)
    assert list(c["F5_OAT_SIGMAS"]) == [0.5, 1.0, 2.0] and "k = F5_OAT_SIGMAS = 0.5, 1.0, 2.0" in d
    assert list(c["F7_CHANNELS"]) == ["E1 CHT1", "E1 OilT", "volt1"] and "E1 CHT1, E1 OilT, volt1" in d and float(c["F7_SIGMA"]) == 1.0 and "F7_SIGMA * sigma_ch = 1 sigma" in d
    assert float(c["REMOVAL_DROP_MIN"]) == 0.05 and "REMOVAL_DROP_MIN = 0.05" in d and "rounded to 12 decimals" in d
    assert int(c["OVERLAP_K"]) == 3 and "OVERLAP_K = 3" in d and int(c["N_PERM_AUDIT"]) == 200 and "200 permutations" in d
    assert float(c["MATCH_KEEP_QUANTILE"]) == 0.5 and "keep quantile 0.5" in d
    assert float(c["IG_COMPLETENESS_TOL"]) == 0.05 and "IG_COMPLETENESS_TOL" in d
    assert pc.ig_settings() == ("gauss_legendre", 64) and "Gauss-Legendre, 64 nodes" in d
    assert (su.SMOKE_TRAIN, su.SMOKE_VAL) == (64, 64) and "64 TRAIN flights and 64 VAL flights" in d and tp.SMOKE_ROOT == "runs/_p8_smoke"
    assert (oof.REPRO_AUROC_TOL, oof.REPRO_BA_TOL, oof.REPRO_MEAN_DPROB_TOL) == (0.002, 0.005, 0.002) and "<= 0.002" in d and "<= 0.005" in d
    assert pi.INSTANCES_JSON == "docs/results/P8_instances.json" and pi.SUITE_JSON == "docs/results/P8C_suite.json" and pi.SCHEMA_INSTANCES == "p8_instances/1" and pi.SCHEMA_SUITE == "p8c_suite/1"
    assert "schema p8_instances/1" in d and "schema p8c_suite/1" in d and pi.CONTROLS_JSON == "docs/results/P8B_controls.json" and pi.IGNORED_FIT_KEYS == ("num_workers",)
    assert tp.run_id_of({"model": "A1x_d64_m1", "lr": 0.001}, "F5a") == "A1x_d64_m1_f5a_lr1e-3_dev0_s0" and "runs/A1x_d64_m1_<instance in lower case>_lr1e-3_dev0_s0/" in d


def test_dec62_expected_verdicts_are_those_of_the_suite():
    d = dec62()
    sp = su.specs()
    assert {sp[i]["expected"] for i in ("F5a", "F5b", "F5c", "F6")} == {"CONTEXT-DRIVEN"} and {sp[i]["expected"] for i in ("F7a", "F7b", "F7c")} == {"VALIDATED"}
    assert "Reliant F5 and F6: expected verdict CONTEXT-DRIVEN. Reliant F7: expected verdict VALIDATED." in d
    assert "G8.5 as a whole = the controls record docs/results/P8B_controls.json says ok" in d
