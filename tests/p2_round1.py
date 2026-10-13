"""The round 1 values of configs/phases.yaml (PLAN 4.4), kept here so that the tests of the tools do not read the live file.

FB2.1 changes configs/phases.yaml (round 2). Tests of the review tools, the plots, and the selection rules are about round 1 and need the
round 1 values whatever the live file says. The tests of data/phases.py (G2.4, G2.6) read the live file on purpose: they must pass at
the values that are locked.
"""
from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]

ROUND1_TEXT = r'''# configs/phases.yaml
# PLAN P2.10. Thresholds of the phase state machine (PLAN Table P2-A). data/phases.py reads this file.
#
# Round 1 uses the values of PLAN Section 4.4 (configs/plan_constants.yaml, block phase_segmenter).
# PLAN FB2.1 allows a change after a failed review round (G2.5). The maximum is PHASE_REVIEW_ROUNDS_MAX rounds.
# A change needs a decision record in docs/decisions.md. Then `round` below becomes 2 and `source` names the record.
#
# Units are those of the NGAFID columns, as assumed in configs/channels_ngafid.yaml:
#   AltMSL in ft, IAS in kt, VSpd in ft/min. The unit assumption is not checked against a source.
#   The 20 review plots (P2.12) are the check: a wrong unit shows as phase bands that do not fit the traces.

schema: phases/1
round: 1
source: PLAN 4.4

thresholds:
  FIELD_WINDOW_S: 60      # field elevation = median AltMSL over the first FIELD_WINDOW_S seconds (D6)
  IAS_TAXI_MAX_KT: 40
  H_TAXI_MAX_FT: 100
  H_TAKEOFF_MAX_FT: 300
  H_CRUISE_MIN_FT: 1000
  VSPD_LEVEL_FPM: 300
  CONFIRM_S: 10           # one row = one second (1 Hz). Counted in rows.
'''

ROUND1_TH = yaml.safe_load(ROUND1_TEXT)["thresholds"]


def round1_config(tmp_dir, round_no=1, name="phases.yaml"):
    """Write the round 1 file into tmp_dir (with `round: <round_no>` if that is not 1) and return its path."""
    p = Path(tmp_dir) / name
    p.write_text(ROUND1_TEXT if round_no == 1 else ROUND1_TEXT.replace("round: 1", f"round: {round_no}", 1), encoding="utf-8")
    return p
