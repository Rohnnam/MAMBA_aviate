# STATUS
Current phase: P2
Phase start date: 2026-10-10
Time box (days): 6    Days used: 5

## Tasks
| Task | Status (TODO / IN_PROGRESS / DONE / BLOCKED) | Commit | Note |
|---|---|---|---|
| P2.1 | DONE | fb4dbf9 | `data/ngafid.py`: one flight as a float32 array, a NaN mask, and metadata. DEC-11. |
| P2.2 | DONE | fb4dbf9 | `data/ngafid.py` (`prepare_input`): causal forward fill, z-score, remaining NaN to 0. DEC-11. |
| P2.3 | DONE | fb4dbf9 | `data/stats.py`: mean and std per channel (Chan merge, ddof 0). DEC-12. |
| P2.4 | DONE | fb4dbf9 | `data/stats/ngafid_fold<k>.json` for DEV folds 0 to 3, and `ngafid_randfold<k>.json` for the RANDOM folds. DEC-12. |
| P2.5 | DONE | fb4dbf9 | `data/stats/ngafid_alldev.json`. DEC-12. |
| P2.6 | DONE | fb4dbf9 | `data/cache/ngafid/<master_index>.npz` and `data/cache/ngafid.manifest.json` (`scripts/build_ngafid_cache.py`). DEC-11. |
| P2.7 | DONE | fb4dbf9 | `data/ncmapss.py`, `scripts/build_ncmapss_cache.py`: block mean 10. DEC-13. |
| P2.8 | DONE | fb4dbf9 | One segment for each (unit, cycle): 648 segments. DEC-13. |
| P2.9 | DONE | fb4dbf9 | `data/ncmapss_analysis.py`: θ and X_v. The model loader does not read this file. DEC-13. |
| P2.10 | DONE | fb4dbf9 | `data/phases.py` and `configs/phases.yaml` (round 2, DEC-19). DEC-14. |
| P2.11 | DONE | fb4dbf9 | `data/datasets.py`. DEC-15. |
| P2.12 | DONE | fb4dbf9 | 20 DEV flights, seed 0 (`scripts/make_phase_plots.py`). |
| P2.13 | DONE | fb4dbf9 | `docs/phase_validation/round1/` and `round2/`. |
| P2.14 | DONE | f1ce9f1 | Reviewed by Claude. Round 1: 8 PASS. Round 2: 13 PASS. G2.5 FAIL twice. FB2.1 ends. DEC-19, DEC-20, DEC-22, DEC-24. |

## Checks
| Check | Type | Result (PASS / FAIL / value) | Fix attempts | Run IDs |
|---|---|---|---|---|
| G2.1 | GATE | PASS (`scripts/verify_ngafid_cache.py`: 11446 flights, 0 differences; `tests/test_p2_ngafid.py`, `tests/test_p2_verify.py`) | 0 | |
| G2.2 | GATE | PASS (`tests/test_p2_ngafid.py`, `tests/test_p2_datasets.py`; 300 real DEV flights: no NaN in the input, mask = original NaN positions) | 0 | |
| G2.3 | GATE | PASS (`tests/test_p2_stats.py`; real files: 9 statistics files list exactly the TRAIN flights of their folds) | 0 | |
| G2.4 | GATE | PASS (`tests/test_p2_phases.py`: local flight, pattern circuit, taxi only) | 0 | |
| G2.5 | GATE | FB2.1 (round 1: 8 of 20 PASS; round 2: 13 of 20 PASS; 18 needed) | 1 | |
| G2.6 | GATE | PASS (`tests/test_p2_phases.py`, `tests/test_p2_phases_rev2.py`, `tests/test_p2_phases_rev3.py`; 300 real DEV flights: whole flight = step by step, exact) | 0 | |
| G2.7 | GATE | PASS (`tests/test_p2_ncmapss.py`; real cache: 648 segments = unique (unit, cycle) pairs = cycles in `docs/inspect_ncmapss.json`; 18 model channels, no θ or X_v) | 0 | |
| R2.1 | RECORD | 350.6 flights per second (num_workers 0; `docs/results/R2.md`) | | |
| R2.2 | RECORD | round 1: 8 PASS; round 2: 13 PASS (`docs/results/R2.md`) | | |

## Fallbacks applied
- FB2.1: G2.5 failed in round 1 (8 of 20 PASS) and in round 2 (13 of 20 PASS), 2026-10-14. The values of round 2 (DEC-19) are locked.

## Blockers
- none

## Backlog lines added this session
- 11
