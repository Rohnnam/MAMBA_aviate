"""DEC-61 is in docs/decisions.md once, after DEC-60, and says what the code does."""
import re
from pathlib import Path

import pytest

from audit import p8_controls as pcn

pytest.importorskip("train.train_p8")
from train import run_p8 as rp  # noqa: E402
from train import train_p8 as tp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def dec61():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^## DEC-61$", text, flags=re.M)) == 1
    assert text.index("## DEC-60") < text.index("## DEC-61")
    return text[text.index("## DEC-61"):]


def test_dec61_names_its_parts():
    d = dec61()
    for key in ("(a) Number of this record", "DEC-62", "(b) The runs", "4 runs", "fold 0 oponly, fold 0 mononly, fold 1 oponly, fold 1 mononly", "(c) The masks",
                "18 channels", "(d) The training is the training of F*", "train.train_ngafid.fit", "(e) Checks before the first step", "(f) Smoke run",
                "runs/_p8_smoke/", "(g) Record", "docs/results/P8B_controls.json", "sample sd, n - 1", "(h) DTW table of fold 0", "(i) A run that fails",
                "(j) GPU time", "2.06 +- 0.53", "Risks disclosed before the numbers (R8)", "the operational-only ceiling", "D13", "R7", "R11"):
        assert key in d, key


def test_dec61_matches_the_code():
    d = dec61()
    assert set(tp.VARIANTS) == {"oponly", "mononly"} and tp.VARIANTS["oponly"]["mask_groups"] == ("monitoring", "mixed") and tp.VARIANTS["mononly"]["mask_groups"] == ("operational",)
    assert tp.VARIANTS["mononly"]["zero_phase"] and not tp.VARIANTS["oponly"]["zero_phase"]
    assert rp.FOLDS == pcn.FOLDS == (0, 1) and rp.SEED == 0
    assert [(r["variant"], r["fold"]) for r in rp.stage_runs("controls")] == [("oponly", 0), ("mononly", 0), ("oponly", 1), ("mononly", 1)]
    assert tp.DEC == "DEC-61" and tp.SMOKE_ROOT == "runs/_p8_smoke" and pcn.RECORD == "docs/results/P8B_controls.json"
    assert (tp.SMOKE_TRAIN, tp.SMOKE_VAL) == (64, 64) and "64 TRAIN flights and 64 VAL flights" in d
    assert pcn.IGNORED_FIT_KEYS == ("num_workers",)
