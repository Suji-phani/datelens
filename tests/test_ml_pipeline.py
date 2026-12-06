"""Tests for DateLens ML dataset, global models, Shapley efficiency, survival, and personalization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.clean_data import CLEAN_COLUMBIA_PATH, CLEAN_HCMST_PATH, CLEANING_REPORT_PATH, COLUMBIA_RATING_0_10_COLS
from ml.dataset import generate_relationship_dataset
from ml.inference import DateLensPredictor
from ml.personalization import LabeledHistoryItem, apply_personal_health_shift, fit_personal_profile
from ml.schema import FEATURE_NAMES, clamp_features

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "ml" / "artifacts"


def test_dataset_schema_and_separated_targets() -> None:
    X, y_health, durations, events, archetypes = generate_relationship_dataset(n_samples=600, seed=7)
    assert list(X.columns) == list(FEATURE_NAMES)
    assert len(X) == 600
    assert set(np.unique(y_health)).issubset({0, 1})
    assert np.all((durations >= 5.0) & (durations <= 730.0))
    assert set(np.unique(events)).issubset({0, 1})
    assert set(np.unique(archetypes)) == {0, 1, 2, 3}
    # Verify zero protected demographic columns exist
    forbidden = {"race", "religion", "income", "gender", "age", "ethnicity"}
    assert forbidden.isdisjoint(set(X.columns))


def test_trained_artifact_metrics_meet_quality_thresholds() -> None:
    metrics_path = ARTIFACT_DIR / "metrics.json"
    model_path = ARTIFACT_DIR / "datelens_models.pkl"
    assert model_path.exists(), "Run `python3 -m ml.train` before tests."
    assert metrics_path.exists()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    hc = metrics["health_classifier"]
    sm = metrics["survival_model"]
    lift = metrics["personalization_lift"]

    assert hc["roc_auc"] > 0.80
    assert hc["brier_score"] < 0.20
    assert hc["ece"] < 0.08
    assert sm["c_index"] > 0.65
    assert sm["brier_180d"] < 0.20

    # Personalization lift strictly improves from N=0 to N=8
    auc_0 = lift[0]["roc_auc"]
    auc_8 = lift[-1]["roc_auc"]
    brier_0 = lift[0]["brier_score"]
    brier_8 = lift[-1]["brier_score"]
    assert auc_8 > auc_0
    assert brier_8 < brier_0

    # Real public dataset benchmarks (Stanford HCMST & Columbia Speed Dating)
    rb = metrics["real_benchmarks"]
    hcm = rb["stanford_hcmst"]
    col = rb["columbia_speed_dating"]
    assert hcm["available"] is True
    assert hcm["n_couples_followed"] >= 2000
    assert hcm["all_couples_c_index"] > 0.75
    assert hcm["unmarried_cohort"]["c_index"] > 0.70

    assert col["available"] is True
    assert col["n_interactions"] >= 7500
    assert col["mutual_match_task"]["roc_auc"] > 0.80
    assert col["self_decision_task"]["roc_auc"] > 0.80


def test_shapley_efficiency_and_survival_curve_monotonicity() -> None:
    predictor = DateLensPredictor.from_artifact(ARTIFACT_DIR / "datelens_models.pkl")
    sample = clamp_features(
        {
            "mean_energy": 4.2,
            "mean_consistency": 4.3,
            "mean_safety": 4.4,
            "mean_spark": 3.9,
            "values_alignment": 4.1,
            "consistency_slope": 0.3,
            "safety_slope": 0.2,
            "energy_volatility": 0.2,
            "consistency_volatility": 0.2,
            "green_flag_rate": 1.4,
            "red_flag_rate": 0.1,
            "safety_alert_count": 0.0,
            "reciprocity_ratio": 0.78,
            "spark_vs_safety_gap": -0.5,
            "date_count": 5.0,
            "tenure_weeks": 6.0,
        }
    )
    exp = predictor.bundle.health_model.explain(sample)
    shap_sum = sum(exp["shap_values"].values())
    assert abs(shap_sum - (exp["logit"] - exp["base_logit"])) < 1e-6

    surv = predictor.bundle.survival_model.predict_detail(sample, date_count=5)
    probs = [pt["survival_prob"] for pt in surv["curve"]]
    # Survival probabilities must be monotonically non-increasing across horizons
    assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))
    for pt in surv["curve"]:
        assert pt["ci_low"] <= pt["survival_prob"] <= pt["ci_high"]


def test_personalization_retro_weighting_and_zero_cold_start() -> None:
    predictor = DateLensPredictor.from_artifact(ARTIFACT_DIR / "datelens_models.pkl")
    hm = predictor.bundle.health_model
    sm = predictor.bundle.survival_model

    empty_prof = fit_personal_profile([], hm, sm)
    assert empty_prof.effective_sample_size == 0.0
    assert all(abs(w) < 1e-12 for w in empty_prof.delta_w)

    base_feats = clamp_features(
        {
            "mean_energy": 2.4,
            "mean_consistency": 2.3,
            "mean_safety": 2.5,
            "mean_spark": 4.4,
            "values_alignment": 2.8,
            "red_flag_rate": 1.2,
            "reciprocity_ratio": 0.3,
            "spark_vs_safety_gap": 1.9,
            "date_count": 5.0,
            "tenure_weeks": 6.0,
        }
    )
    retro_hist = [
        LabeledHistoryItem(
            features=base_feats,
            healthy_fit=0,
            duration_days=50.0,
            event_ended=1,
            is_retrospective=True,
        )
    ]
    live_hist = [
        LabeledHistoryItem(
            features=base_feats,
            healthy_fit=0,
            duration_days=50.0,
            event_ended=1,
            is_retrospective=False,
        )
    ]
    prof_retro = fit_personal_profile(retro_hist, hm, sm)
    prof_live = fit_personal_profile(live_hist, hm, sm)
    assert prof_retro.effective_sample_size == pytest.approx(0.6, abs=1e-3)
    assert prof_live.effective_sample_size == pytest.approx(1.0, abs=1e-3)
    # Live 1.0x outcome moves weights more than 0.6x retrospective record
    assert np.linalg.norm(prof_live.delta_w) > np.linalg.norm(prof_retro.delta_w)

    res = apply_personal_health_shift(base_feats, hm, prof_live)
    assert res["personal_prob"] != res["global_prob"]


def test_signal_gate_and_safety_override() -> None:
    predictor = DateLensPredictor.from_artifact(ARTIFACT_DIR / "datelens_models.pkl")
    strong_feats = clamp_features(
        {
            "mean_energy": 4.6,
            "mean_consistency": 4.6,
            "mean_safety": 4.6,
            "mean_spark": 4.2,
            "values_alignment": 4.5,
            "green_flag_rate": 1.5,
            "red_flag_rate": 0.0,
            "safety_alert_count": 0.0,
            "reciprocity_ratio": 0.85,
            "spark_vs_safety_gap": -0.4,
            "date_count": 2.0,
            "tenure_weeks": 1.5,
        }
    )
    locked = predictor.predict_person(strong_feats, active_flags=[], outcome_status="active")
    assert locked["gate_locked"] is True
    assert locked["quadrant"] == "locked"
    assert locked["health_score"] is None
    assert locked["sustainability"] is None

    # Unlock at 3 dates -> potential_match
    strong_feats["date_count"] = 3.0
    unlocked = predictor.predict_person(strong_feats, active_flags=[], outcome_status="active")
    assert unlocked["gate_locked"] is False
    assert unlocked["quadrant"] == "potential_match"

    # Tier-2 safety alert overrides positive verdict
    safety_res = predictor.predict_person(
        strong_feats,
        active_flags=[{"code": "controlling_behavior", "tier": "safety_alert", "dismissed": False}],
        outcome_status="active",
    )
    assert safety_res["safety_override_active"] is True
    assert safety_res["quadrant"] != "potential_match"
    assert len(safety_res["safety_resources"]) >= 2


def test_cleaned_processed_datasets_schema_and_hygiene() -> None:
    assert CLEAN_COLUMBIA_PATH.exists()
    assert CLEAN_HCMST_PATH.exists()
    assert CLEANING_REPORT_PATH.exists()

    col = pd.read_csv(CLEAN_COLUMBIA_PATH)
    assert col.shape[1] == 21
    assert "amb" in col.columns and "amb_o" in col.columns
    assert col[["iid", "pid", "wave", "match", "dec", "attr", "sinc", "like"]].isna().sum().sum() == 0
    for c in COLUMBIA_RATING_0_10_COLS:
        valid = col[c].dropna()
        assert (valid >= 0.0).all() and (valid <= 10.0).all()
    # NaNs preserved for train-only imputation (no pre-split leakage)
    assert col["shar"].isna().sum() > 0

    hcm = pd.read_csv(CLEAN_HCMST_PATH)
    assert hcm.shape[1] == 10
    assert "parental_approval" not in hcm.columns
    assert set(hcm["event_ended"].unique()).issubset({0, 1})
    assert (hcm.select_dtypes(include=[np.number]) == -1).sum().sum() == 0
    assert hcm["met_online"].isna().sum() > 0
