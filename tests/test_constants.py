"""Check that configs/plan_constants.yaml holds every name in PLAN Section 4, and no other name."""

EXPECTED_NAMES = [
    # 4.1
    "SEED_DEV", "SEEDS_FINAL", "N_DEV_FOLDS", "HOLDOUT", "FIX_ATTEMPTS_MAX", "GPU_BUDGET_HOURS",
    # 4.2
    "OPTIMIZER", "WEIGHT_DECAY", "WARMUP_FRACTION", "SCHEDULE", "GRAD_CLIP", "TRAIN_PRECISION",
    "CHECK_PRECISION", "MAX_EPOCHS", "EARLY_STOP_PATIENCE", "BATCH_SIZE_CANDIDATES",
    "LOSS_WEIGHT_BINARY", "LOSS_WEIGHT_ISSUE", "NGAFID_DOWNSAMPLE_FALLBACK", "NCMAPSS_DOWNSAMPLE",
    # 4.3
    "D_STATE", "EXPAND", "D_CONV", "A0", "L_C", "L_H", "SWA_POSITION", "SWA_HEADS", "LR_GRID",
    "D_MODEL_GRID", "SWA_W_GRID", "SWA_W_START", "SSM_VARIANTS", "TIE_MARGIN_AUROC",
    "INCLUDE_MIN_DELTA_AUROC", "INCLUDE_MIN_FOLDS", "TOL_REL_EQUIV",
    # 4.4
    "FIELD_WINDOW_S", "IAS_TAXI_MAX_KT", "H_TAXI_MAX_FT", "H_TAKEOFF_MAX_FT", "H_CRUISE_MIN_FT",
    "VSPD_LEVEL_FPM", "CONFIRM_S", "PHASE_REVIEW_FLIGHTS", "PHASE_REVIEW_PASS_MIN",
    "PHASE_REVIEW_ROUNDS_MAX",
    # 4.5
    "THETA_VAR_MIN", "THETA_VAR_RATIO_MIN", "SUBSET_ORDER", "W_SUMMARIES", "SPLINE_KNOTS",
    "RIDGE_ALPHAS", "N_PERM", "P_SIG", "SYNTH_R2_TARGET", "CLAIM1_MARGIN", "CAUSAL_ALPHAS",
    "GRL_LAMBDAS", "F4_LAMBDA", "REGIME_KMEANS",
    # 4.6
    "OVERLAP_K", "N_PERM_AUDIT", "OP_SUMMARIES", "DTW_POINTS", "MATCH_KEEP_QUANTILE", "IG_STEPS",
    "IG_STEPS_FALLBACK", "IG_COMPLETENESS_TOL", "MIN_CLASS_FLIGHTS", "ATTR_BAND", "REMOVAL_DROP_MIN",
    "Z_GRID", "REFF_GRID", "LOUD_GRID", "DELTA_GRID", "TAU_GRID", "DEFAULT_THRESHOLDS",
    "F5_OAT_SIGMAS", "F7_CHANNELS", "F7_SIGMA",
    # 4.7
    "CONFORMAL_ALPHA", "EMBED_FIFO", "WS_SCORE_INTERVAL_S", "CLAIM3_RECALL_MIN",
    "CLAIM3_FALSE_ALARM_MAX",
]


def test_names_match_plan_section_4(constants):
    assert len(EXPECTED_NAMES) == len(set(EXPECTED_NAMES))
    assert sorted(constants) == sorted(EXPECTED_NAMES)


def test_values_spot_check(constants):
    c = constants
    assert c["SEEDS_FINAL"] == [0, 1, 2]
    assert c["N_DEV_FOLDS"] == 4
    assert c["HOLDOUT"] == {"splitter": "StratifiedGroupKFold", "n_splits": 5, "fold": 0, "seed": 0}
    assert c["FIX_ATTEMPTS_MAX"] == 3
    assert c["GPU_BUDGET_HOURS"] == 150
    assert c["BATCH_SIZE_CANDIDATES"] == [32, 16, 8, 4]
    assert c["MAX_EPOCHS"] == 30 and c["EARLY_STOP_PATIENCE"] == 5
    assert (c["D_STATE"], c["EXPAND"], c["D_CONV"]) == (16, 2, 4)
    assert (c["L_C"], c["L_H"], c["SWA_HEADS"], c["SWA_W_START"]) == (2, 4, 4, 128)
    assert c["SWA_W_GRID"] == [64, 128, 256, 512]
    assert c["INCLUDE_MIN_FOLDS"] == 3
    assert c["N_PERM"] == 200 and c["N_PERM_AUDIT"] == 200
    assert c["EMBED_FIFO"] == 50
    assert c["DEFAULT_THRESHOLDS"] == {
        "Z_STAR": 1.96, "REFF_STAR": 10, "LOUD_STAR": 1.3, "DELTA_STAR": 0.05, "TAU_STAR": 0.5,
    }
    assert c["F7_CHANNELS"] == ["E1 CHT1", "E1 OilT", "volt1"]


def test_exponent_values_load_as_numbers(constants):
    # PyYAML loads 1e-3 as a string. The file must use 1.0e-3.
    assert isinstance(constants["TOL_REL_EQUIV"], float) and constants["TOL_REL_EQUIV"] == 1e-3
    assert isinstance(constants["THETA_VAR_MIN"], float) and constants["THETA_VAR_MIN"] == 1e-8
    assert constants["LR_GRID"] == [3e-4, 1e-3]
    assert all(isinstance(v, float) for v in constants["LR_GRID"])
    assert constants["A0"]["lr"] == 1e-3 and isinstance(constants["A0"]["lr"], float)
