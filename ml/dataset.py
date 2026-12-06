"""A+B layered dataset generator: empirical survival baseline + behavioral trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from ml.real_datasets import extract_real_empirical_priors
from ml.schema import CENSOR_HORIZON_DAYS, FEATURE_NAMES, clamp_features


# Fallback attrition landmarks used only when raw HCMST file is absent;
# overwritten dynamically by real Stanford HCMST empirical priors when data/raw/stanford_hcmst.tsv exists.
HCMST_ANCHOR_DAYS = np.array([0.0, 30.0, 90.0, 180.0, 365.0, 540.0, 730.0])
HCMST_ANCHOR_SURV = np.array([1.00, 0.86, 0.68, 0.52, 0.37, 0.29, 0.24])


@dataclass
class MultiUserCohort:
    user_ids: np.ndarray
    X: pd.DataFrame
    y_health: np.ndarray
    durations: np.ndarray
    events: np.ndarray
    is_retrospective: np.ndarray
    true_user_deltas: dict[int, np.ndarray]


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def _sample_from_columbia_rows(
    col_df: pd.DataFrame,
    n_rows: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Bootstrap real behavioral trait vectors from Columbia Speed Dating + trajectory augmentation."""
    idx = rng.integers(0, len(col_df), size=n_rows)
    sub = col_df.iloc[idx]
    rows: list[dict[str, float]] = []
    archs: list[int] = []

    for _, r in sub.iterrows():
        spark = float(r["mean_spark"])
        safety = float(r["mean_safety"])
        energy = float(r["mean_energy"])
        values = float(r["values_alignment"])
        recip = float(r["reciprocity_ratio"])
        matched = int(r["columbia_match"])

        # Anchor multi-date consistency & flag rates around real mutual match outcome
        if matched == 1 and safety >= 3.2:
            arch = 0 if values >= 3.0 else 1
            mean_consistency = float(np.clip(0.55 * safety + 0.45 * energy + rng.normal(0.3, 0.35), 1.0, 5.0))
            consistency_slope = float(rng.normal(0.25, 0.32))
            safety_slope = float(rng.normal(0.25, 0.30))
            energy_volatility = float(rng.gamma(1.4, 0.18))
            consistency_volatility = float(rng.gamma(1.4, 0.17))
            green_flag_rate = float(rng.gamma(3.0, 0.40))
            red_flag_rate = float(rng.gamma(0.7, 0.22))
            safety_alert_count = float(rng.random() < 0.015)
        elif spark >= 3.8 and safety < 3.0:
            arch = 2
            mean_consistency = float(np.clip(safety + rng.normal(-0.1, 0.4), 1.0, 5.0))
            consistency_slope = float(rng.normal(-0.35, 0.40))
            safety_slope = float(rng.normal(-0.25, 0.35))
            energy_volatility = float(rng.gamma(3.0, 0.26))
            consistency_volatility = float(rng.gamma(3.2, 0.26))
            green_flag_rate = float(rng.gamma(1.2, 0.28))
            red_flag_rate = float(rng.gamma(2.6, 0.42))
            safety_alert_count = float(rng.choice([0, 1, 2], p=[0.78, 0.17, 0.05]))
        else:
            arch = 3
            mean_consistency = float(np.clip(0.5 * safety + 0.5 * energy + rng.normal(-0.25, 0.42), 1.0, 5.0))
            consistency_slope = float(rng.normal(-0.4, 0.40))
            safety_slope = float(rng.normal(-0.35, 0.38))
            energy_volatility = float(rng.gamma(2.2, 0.25))
            consistency_volatility = float(rng.gamma(2.4, 0.25))
            green_flag_rate = float(rng.gamma(0.9, 0.28))
            red_flag_rate = float(rng.gamma(2.8, 0.42))
            safety_alert_count = float(rng.choice([0, 1, 2], p=[0.75, 0.18, 0.07]))

        date_count = float(rng.integers(3, 12))
        tenure_weeks = float(np.clip(date_count * rng.uniform(0.8, 1.6), 2.0, 18.0))
        rows.append(
            clamp_features(
                {
                    "mean_energy": energy,
                    "mean_consistency": mean_consistency,
                    "mean_safety": safety,
                    "mean_spark": spark,
                    "values_alignment": values,
                    "consistency_slope": consistency_slope,
                    "safety_slope": safety_slope,
                    "energy_volatility": energy_volatility,
                    "consistency_volatility": consistency_volatility,
                    "green_flag_rate": green_flag_rate,
                    "red_flag_rate": red_flag_rate,
                    "safety_alert_count": safety_alert_count,
                    "reciprocity_ratio": recip,
                    "spark_vs_safety_gap": spark - safety,
                    "date_count": date_count,
                    "tenure_weeks": tenure_weeks,
                }
            )
        )
        archs.append(arch)
    return rows, np.asarray(archs, dtype=int)


def _sample_archetypes(
    n_samples: int,
    rng: np.random.Generator,
    columbia_scaled_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Sample dating trajectories blending real Columbia Speed Dating trait vectors + 4 archetypes."""
    n_col = int(round(n_samples * 0.35)) if columbia_scaled_df is not None and len(columbia_scaled_df) >= 500 else 0
    n_syn = n_samples - n_col

    col_rows, col_archs = (
        _sample_from_columbia_rows(columbia_scaled_df, n_col, rng)
        if n_col > 0 and columbia_scaled_df is not None
        else ([], np.empty(0, dtype=int))
    )

    # Archetypes:
    # 0: Potential Match (32%) - high safety, high consistency, aligned values, steady energy
    # 1: Healthy Short Horizon (16%) - warm, respectful, but values/pace mismatch or fading spark
    # 2: Draining Situationship (24%) - high spark, low/volatile safety & consistency, hot-cold pull
    # 3: Clean Pass / Early Friction (28%) - low safety, inconsistent, red flags or safety alerts
    syn_archs = rng.choice([0, 1, 2, 3], size=n_syn, p=[0.32, 0.16, 0.24, 0.28])

    rows: list[dict[str, float]] = list(col_rows)
    for arch in syn_archs:
        if arch == 0:
            mean_safety = rng.normal(4.35, 0.40)
            mean_consistency = rng.normal(4.30, 0.42)
            mean_energy = rng.normal(4.25, 0.45)
            mean_spark = rng.normal(3.95, 0.55)
            values_alignment = rng.normal(4.25, 0.48)
            consistency_slope = rng.normal(0.35, 0.35)
            safety_slope = rng.normal(0.35, 0.32)
            energy_volatility = rng.gamma(1.4, 0.18)
            consistency_volatility = rng.gamma(1.3, 0.16)
            green_flag_rate = rng.gamma(3.5, 0.42)
            red_flag_rate = rng.gamma(0.5, 0.20)
            safety_alert_count = float(rng.random() < 0.01)
            reciprocity_ratio = rng.beta(7.0, 2.2)
            date_count = float(rng.integers(3, 14))
            tenure_weeks = float(np.clip(date_count * rng.uniform(0.9, 1.8), 2.0, 22.0))
        elif arch == 1:
            mean_safety = rng.normal(3.95, 0.42)
            mean_consistency = rng.normal(3.75, 0.48)
            mean_energy = rng.normal(3.65, 0.48)
            mean_spark = rng.normal(3.10, 0.65)
            values_alignment = rng.normal(2.25, 0.55)
            consistency_slope = rng.normal(-0.15, 0.38)
            safety_slope = rng.normal(0.05, 0.32)
            energy_volatility = rng.gamma(1.6, 0.22)
            consistency_volatility = rng.gamma(1.6, 0.22)
            green_flag_rate = rng.gamma(2.5, 0.38)
            red_flag_rate = rng.gamma(1.1, 0.28)
            safety_alert_count = float(rng.random() < 0.02)
            reciprocity_ratio = rng.beta(5.0, 3.2)
            date_count = float(rng.integers(3, 10))
            tenure_weeks = float(np.clip(date_count * rng.uniform(0.8, 1.5), 2.0, 14.0))
        elif arch == 2:
            # Draining situationship: strong chemistry + low/volatile safety & consistency
            mean_safety = rng.normal(2.25, 0.48)
            mean_consistency = rng.normal(2.35, 0.55)
            mean_energy = rng.normal(2.30, 0.52)
            mean_spark = rng.normal(4.35, 0.42)
            values_alignment = rng.normal(2.50, 0.62)
            consistency_slope = rng.normal(-0.45, 0.45)
            safety_slope = rng.normal(-0.35, 0.40)
            energy_volatility = rng.gamma(3.4, 0.28)
            consistency_volatility = rng.gamma(3.8, 0.27)
            green_flag_rate = rng.gamma(1.2, 0.28)
            red_flag_rate = rng.gamma(3.2, 0.45)
            safety_alert_count = float(rng.choice([0, 1, 2], p=[0.74, 0.20, 0.06]))
            reciprocity_ratio = rng.beta(2.2, 5.2)
            date_count = float(rng.integers(3, 15))
            tenure_weeks = float(np.clip(date_count * rng.uniform(0.8, 1.7), 2.0, 20.0))
        else:
            # Clear pass
            mean_safety = rng.normal(2.05, 0.52)
            mean_consistency = rng.normal(2.00, 0.52)
            mean_energy = rng.normal(2.00, 0.52)
            mean_spark = rng.normal(2.35, 0.65)
            values_alignment = rng.normal(2.05, 0.58)
            consistency_slope = rng.normal(-0.65, 0.42)
            safety_slope = rng.normal(-0.55, 0.42)
            energy_volatility = rng.gamma(2.5, 0.28)
            consistency_volatility = rng.gamma(2.7, 0.28)
            green_flag_rate = rng.gamma(0.7, 0.25)
            red_flag_rate = rng.gamma(3.6, 0.48)
            safety_alert_count = float(rng.choice([0, 1, 2], p=[0.66, 0.24, 0.10]))
            reciprocity_ratio = rng.beta(1.8, 5.8)
            date_count = float(rng.integers(3, 8))
            tenure_weeks = float(np.clip(date_count * rng.uniform(0.7, 1.3), 1.5, 10.0))

        feat = clamp_features(
            {
                "mean_energy": mean_energy,
                "mean_consistency": mean_consistency,
                "mean_safety": mean_safety,
                "mean_spark": mean_spark,
                "values_alignment": values_alignment,
                "consistency_slope": consistency_slope,
                "safety_slope": safety_slope,
                "energy_volatility": energy_volatility,
                "consistency_volatility": consistency_volatility,
                "green_flag_rate": green_flag_rate,
                "red_flag_rate": red_flag_rate,
                "safety_alert_count": safety_alert_count,
                "reciprocity_ratio": reciprocity_ratio,
                "spark_vs_safety_gap": mean_spark - mean_safety,
                "date_count": date_count,
                "tenure_weeks": tenure_weeks,
            }
        )
        rows.append(feat)

    archetypes = np.concatenate([col_archs, syn_archs]) if len(col_archs) > 0 else syn_archs
    df = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    perm = rng.permutation(len(df))
    return df.iloc[perm].reset_index(drop=True), archetypes[perm]


def _compute_targets(
    X: pd.DataFrame,
    rng: np.random.Generator,
    user_health_delta: np.ndarray | None = None,
    user_hazard_delta: np.ndarray | None = None,
    hcmst_quality_log_hr: float = -0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute separated Health/Fit labels and right-censored Survival outcomes."""
    safety = X["mean_safety"].to_numpy()
    consistency = X["mean_consistency"].to_numpy()
    energy = X["mean_energy"].to_numpy()
    spark = X["mean_spark"].to_numpy()
    values = X["values_alignment"].to_numpy()
    c_slope = X["consistency_slope"].to_numpy()
    s_slope = X["safety_slope"].to_numpy()
    e_vol = X["energy_volatility"].to_numpy()
    c_vol = X["consistency_volatility"].to_numpy()
    g_rate = X["green_flag_rate"].to_numpy()
    r_rate = X["red_flag_rate"].to_numpy()
    s_alerts = X["safety_alert_count"].to_numpy()
    recip = X["reciprocity_ratio"].to_numpy()
    gap = X["spark_vs_safety_gap"].to_numpy()

    # 1) Health / Fit log-odds (explicitly penalizes anxiety/inconsistency/gap, rewards safety & mutual effort)
    health_logit = (
        -2.6
        + 0.92 * (safety - 3.0)
        + 0.85 * (consistency - 3.0)
        + 0.72 * (energy - 3.0)
        + 0.58 * (values - 3.0)
        + 1.35 * (recip - 0.5)
        + 0.55 * c_slope
        + 0.50 * s_slope
        + 0.52 * g_rate
        - 0.85 * r_rate
        - 0.65 * e_vol
        - 0.75 * c_vol
        - 0.45 * np.maximum(0.0, gap - 0.6)
        - 2.40 * (s_alerts > 0).astype(float)
        - 0.90 * np.maximum(0.0, s_alerts - 1.0)
        + 0.12 * (spark - 3.0)
        + 0.45
    )
    # Add realistic nonlinear interaction: low safety AND low consistency compounds quickly
    health_logit -= 0.35 * np.maximum(0.0, 3.0 - safety) * np.maximum(0.0, 3.0 - consistency)
    if user_health_delta is not None:
        health_logit = health_logit + user_health_delta

    health_prob = _sigmoid(health_logit + rng.normal(0.0, 0.35, size=len(X)))
    y_health = (rng.random(len(X)) < health_prob).astype(int)
    # Strict safety guardrail on ground truth: active safety alerts are never "healthy fit"
    y_health = np.where(s_alerts > 0, 0, y_health)

    # 2) Breakup log-hazard (inverse of longevity):
    # Quality hazard scale anchored directly to real Stanford HCMST unmarried Cox log-HR (~ -0.55/SD).
    # Situationship pull: high spark + positive spark_vs_safety_gap lowers immediate breakup hazard.
    q_scale = float(np.clip(abs(hcmst_quality_log_hr) / 0.55, 0.75, 1.35))
    log_hazard = (
        -0.55 * q_scale * (consistency - 3.0)
        - 0.62 * q_scale * (values - 3.0)
        - 0.35 * q_scale * (safety - 3.0)
        - 0.70 * (recip - 0.5)
        - 0.35 * c_slope
        - 0.25 * g_rate
        + 0.32 * r_rate
        + 0.22 * c_vol
        + 0.28 * (s_alerts > 0).astype(float)
        # Chemistry & situationship lock-in lower hazard (longer persistence)
        - 0.45 * (spark - 3.0)
        - 0.42 * np.maximum(0.0, gap - 0.8)
        # Incompatible life goals without high spark accelerate cleanly ending
        + 0.45 * np.maximum(0.0, 2.8 - values) * np.maximum(0.0, 3.6 - spark)
        + rng.normal(0.0, 0.30, size=len(X))
    )
    if user_hazard_delta is not None:
        log_hazard = log_hazard + user_hazard_delta

    # Weibull-like baseline anchored to HCMST early dropoff (median ~200 days at neutral x)
    # T = scale * (-log(U))^(1/k) * exp(-log_hazard / k)
    u = np.clip(rng.random(len(X)), 1e-6, 1.0 - 1e-6)
    shape_k = 0.85  # < 1 captures steeper early attrition flattening later (HCMST shape)
    base_scale_days = 240.0
    raw_duration = base_scale_days * ((-np.log(u)) ** (1.0 / shape_k)) * np.exp(-log_hazard / shape_k)

    # Realistic administrative + dropout censoring
    admin_censor = rng.uniform(220.0, float(CENSOR_HORIZON_DAYS), size=len(X))
    full_censor = np.where(rng.random(len(X)) < 0.72, float(CENSOR_HORIZON_DAYS), admin_censor)

    observed_days = np.clip(np.minimum(raw_duration, full_censor), 5.0, float(CENSOR_HORIZON_DAYS))
    events = (raw_duration <= full_censor).astype(int)
    return y_health, observed_days, events


def generate_relationship_dataset(
    n_samples: int = 3200,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate the A+B training/evaluation dataset anchored on Stanford HCMST & Columbia Speed Dating."""
    rng = np.random.default_rng(seed)
    priors = extract_real_empirical_priors()
    X, archetypes = _sample_archetypes(
        n_samples,
        rng,
        columbia_scaled_df=priors.get("columbia_scaled_df"),
    )
    y_health, durations, events = _compute_targets(
        X,
        rng,
        hcmst_quality_log_hr=float(priors.get("hcmst_quality_log_hr", -0.55)),
    )
    return X, y_health, durations, events, archetypes


def generate_multiuser_cohort(
    n_users: int = 60,
    n_rels_per_user: int = 12,
    seed: int = 108,
) -> MultiUserCohort:
    """Simulate a multi-user cohort where each user has stable personal sensitivity shifts."""
    rng = np.random.default_rng(seed)
    total = n_users * n_rels_per_user
    X, _ = _sample_archetypes(total, rng)

    user_ids = np.repeat(np.arange(n_users), n_rels_per_user)
    is_retro = np.tile(
        np.array([True] * 4 + [False] * (n_rels_per_user - 4)),
        n_users,
    )

    # Personal sensitivity profiles over standardized-scale behavioral features
    true_deltas: dict[int, np.ndarray] = {}
    user_health_delta = np.zeros(total, dtype=float)
    user_hazard_delta = np.zeros(total, dtype=float)

    centered = pd.DataFrame(
        {
            "mean_energy": X["mean_energy"] - 3.0,
            "mean_consistency": X["mean_consistency"] - 3.0,
            "mean_safety": X["mean_safety"] - 3.0,
            "mean_spark": X["mean_spark"] - 3.0,
            "values_alignment": X["values_alignment"] - 3.0,
            "consistency_volatility": X["consistency_volatility"] - 0.5,
            "spark_vs_safety_gap": X["spark_vs_safety_gap"],
        }
    )
    cols = list(centered.columns)

    for u in range(n_users):
        # Distinct personal weight vector + personal bias
        w_u = rng.normal(0.0, 0.85, size=len(cols))
        # Emphasize 2 strong personal dealbreakers/preferences per user
        dominant = rng.choice(len(cols), size=2, replace=False)
        w_u[dominant] += rng.choice([-1.2, 1.2], size=2)
        true_deltas[u] = w_u
        mask = user_ids == u
        mat = centered.loc[mask, cols].to_numpy()
        user_health_delta[mask] = mat @ w_u
        user_hazard_delta[mask] = -0.35 * (mat @ w_u)

    y_health, durations, events = _compute_targets(
        X,
        rng,
        user_health_delta=user_health_delta,
        user_hazard_delta=user_hazard_delta,
    )
    return MultiUserCohort(
        user_ids=user_ids,
        X=X,
        y_health=y_health,
        durations=durations,
        events=events,
        is_retrospective=is_retro,
        true_user_deltas=true_deltas,
    )
