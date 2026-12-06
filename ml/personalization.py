"""Two-layer per-user personalization, Bayesian/ridge residual updates, and blind-spot mining."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize

from ml.models import HealthFitModel, SustainabilitySurvivalModel
from ml.schema import FEATURE_NAMES, FEATURE_SPEC_MAP, FLAG_DEFINITIONS, clamp_features

RETROSPECTIVE_SAMPLE_WEIGHT = 0.6
LIVE_OUTCOME_SAMPLE_WEIGHT = 1.0


@dataclass
class LabeledHistoryItem:
    """One labeled relationship outcome (retrospective onboarding or closed live connection)."""

    features: dict[str, float]
    healthy_fit: int  # 0 or 1
    duration_days: float
    event_ended: int  # 1 = ended, 0 = ongoing/censored
    is_retrospective: bool = False
    label_alias: str = ""
    outcome_reason: str = ""
    stage_reached: str = ""


@dataclass
class UserPersonalProfile:
    """Serialized per-user residual weights stored per account."""

    delta_w: list[float] = field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))
    delta_b: float = 0.0
    delta_hazard_v: list[float] = field(default_factory=lambda: [0.0] * len(FEATURE_NAMES))
    dismissed_flag_counts: dict[str, int] = field(default_factory=dict)
    n_retrospective: int = 0
    n_live_outcomes: int = 0
    effective_sample_size: float = 0.0
    personalization_strength: float = 0.0  # 0.0 to 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_w": [float(x) for x in self.delta_w],
            "delta_b": float(self.delta_b),
            "delta_hazard_v": [float(x) for x in self.delta_hazard_v],
            "dismissed_flag_counts": dict(self.dismissed_flag_counts),
            "n_retrospective": int(self.n_retrospective),
            "n_live_outcomes": int(self.n_live_outcomes),
            "effective_sample_size": round(float(self.effective_sample_size), 3),
            "personalization_strength": round(float(self.personalization_strength), 3),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "UserPersonalProfile":
        if not data:
            return cls()
        d = len(FEATURE_NAMES)
        dw = list(data.get("delta_w", [0.0] * d))
        dv = list(data.get("delta_hazard_v", [0.0] * d))
        if len(dw) != d:
            dw = [0.0] * d
        if len(dv) != d:
            dv = [0.0] * d
        return cls(
            delta_w=[float(x) for x in dw],
            delta_b=float(data.get("delta_b", 0.0)),
            delta_hazard_v=[float(x) for x in dv],
            dismissed_flag_counts={
                str(k): int(v) for k, v in dict(data.get("dismissed_flag_counts", {})).items()
            },
            n_retrospective=int(data.get("n_retrospective", 0)),
            n_live_outcomes=int(data.get("n_live_outcomes", 0)),
            effective_sample_size=float(data.get("effective_sample_size", 0.0)),
            personalization_strength=float(data.get("personalization_strength", 0.0)),
        )


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def fit_personal_profile(
    histories: Sequence[LabeledHistoryItem],
    health_model: HealthFitModel,
    survival_model: SustainabilitySurvivalModel,
    dismissed_flag_counts: Mapping[str, int] | None = None,
    precomputed_x_std: np.ndarray | None = None,
    precomputed_global_logits: np.ndarray | None = None,
    precomputed_global_eta: np.ndarray | None = None,
) -> UserPersonalProfile:
    """Fit regularized Bayesian/ridge residual weights around frozen global models."""
    d = len(FEATURE_NAMES)
    dismissed = {str(k): int(v) for k, v in (dismissed_flag_counts or {}).items() if int(v) > 0}

    if not histories:
        profile = UserPersonalProfile(
            delta_w=[0.0] * d,
            delta_b=0.0,
            delta_hazard_v=[0.0] * d,
            dismissed_flag_counts=dismissed,
            n_retrospective=0,
            n_live_outcomes=0,
            effective_sample_size=0.0,
            personalization_strength=0.0,
        )
        # Apply gentle sensitivity adjustment if user repeatedly dismissed non-safety red flags
        red_overrides = sum(
            cnt
            for code, cnt in dismissed.items()
            if code in FLAG_DEFINITIONS and FLAG_DEFINITIONS[code].tier == "red"
        )
        if red_overrides > 0:
            r_idx = FEATURE_NAMES.index("red_flag_rate")
            profile.delta_w[r_idx] = float(min(0.45, 0.12 * red_overrides))
            profile.personalization_strength = float(min(0.25, 0.06 * red_overrides))
        return profile

    if precomputed_x_std is not None and precomputed_global_logits is not None:
        X_rows = None
        X_std = precomputed_x_std
        global_logits = precomputed_global_logits
    else:
        X_rows = np.asarray(
            [[clamp_features(h.features)[name] for name in FEATURE_NAMES] for h in histories],
            dtype=float,
        )
        X_std = health_model.transform_std(X_rows)
        global_logits = health_model.predict_logit(X_rows)
    y_health = np.asarray([int(h.healthy_fit) for h in histories], dtype=float)
    weights = np.asarray(
        [
            RETROSPECTIVE_SAMPLE_WEIGHT if h.is_retrospective else LIVE_OUTCOME_SAMPLE_WEIGHT
            for h in histories
        ],
        dtype=float,
    )

    n_retro = sum(1 for h in histories if h.is_retrospective)
    n_live = len(histories) - n_retro
    n_eff = float(np.sum(weights))

    # Adaptive Bayesian prior shrinkage: strong prior for small N, relaxes smoothly as N grows
    ridge_w = max(1.8, 8.0 / (1.0 + 0.45 * n_eff))
    ridge_b = max(3.5, 14.0 / (1.0 + 0.45 * n_eff))

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        dw = params[:d]
        db = params[d]
        z = global_logits + X_std @ dw + db
        p = _sigmoid(z)
        eps = 1e-7
        p_clip = np.clip(p, eps, 1.0 - eps)
        bce = -np.sum(weights * (y_health * np.log(p_clip) + (1.0 - y_health) * np.log(1.0 - p_clip)))
        reg = 0.5 * ridge_w * float(np.dot(dw, dw)) + 0.5 * ridge_b * float(db * db)
        loss = float(bce + reg)

        diff = weights * (p - y_health)
        grad_w = X_std.T @ diff + ridge_w * dw
        grad_b = float(np.sum(diff)) + ridge_b * db
        return loss, np.concatenate([grad_w, [grad_b]])

    opt = minimize(
        _loss_and_grad,
        x0=np.zeros(d + 1, dtype=float),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-1.8, 1.8)] * d + [(-1.4, 1.4)],
    )
    delta_w = np.asarray(opt.x[:d], dtype=float)
    delta_b = float(opt.x[d])

    # Incorporate gentle user flag-override preference on red_flag_rate sensitivity
    red_overrides = sum(
        cnt
        for code, cnt in dismissed.items()
        if code in FLAG_DEFINITIONS and FLAG_DEFINITIONS[code].tier == "red"
    )
    if red_overrides > 0:
        r_idx = FEATURE_NAMES.index("red_flag_rate")
        delta_w[r_idx] = float(np.clip(delta_w[r_idx] + min(0.45, 0.12 * red_overrides), -1.8, 1.8))

    # Survival hazard shift residual: compare global expected duration proxy vs realized log duration
    if precomputed_global_eta is not None:
        global_eta = precomputed_global_eta
    else:
        if X_rows is None:
            X_rows = np.asarray(
                [[clamp_features(h.features)[name] for name in FEATURE_NAMES] for h in histories],
                dtype=float,
            )
        global_eta = survival_model.predict_risk_score(X_rows)
    # Approximate survival residual target: shorter than typical (<90d) -> higher hazard; >365d -> lower hazard
    durations = np.asarray([max(7.0, float(h.duration_days)) for h in histories], dtype=float)
    events = np.asarray([int(h.event_ended) for h in histories], dtype=float)
    # Standardized log-duration discrepancy
    expected_log_days = np.log(210.0) - 0.65 * global_eta
    observed_log_days = np.log(durations)
    # Only ended relationships pull hazard strongly upward if short; ongoing/long pull downward
    hazard_residual = np.where(
        events > 0,
        expected_log_days - observed_log_days,
        np.minimum(0.0, expected_log_days - observed_log_days),
    )
    ridge_surv = max(6.0, 18.0 / (1.0 + 0.5 * n_eff))
    gram = X_std.T @ (weights[:, None] * X_std) + ridge_surv * np.eye(d)
    rhs = X_std.T @ (weights * hazard_residual)
    delta_v = np.clip(np.linalg.solve(gram, rhs), -0.9, 0.9)

    strength = float(1.0 - np.exp(-n_eff / 3.8))
    return UserPersonalProfile(
        delta_w=[float(x) for x in delta_w],
        delta_b=delta_b,
        delta_hazard_v=[float(x) for x in delta_v],
        dismissed_flag_counts=dismissed,
        n_retrospective=n_retro,
        n_live_outcomes=n_live,
        effective_sample_size=n_eff,
        personalization_strength=strength,
    )


def apply_personal_health_shift(
    features: Mapping[str, float],
    health_model: HealthFitModel,
    profile: UserPersonalProfile | None,
) -> dict[str, Any]:
    """Compute global probability, personal probability, and exact per-feature personal shifts."""
    clamped = clamp_features(features)
    x_raw = np.array([[clamped[name] for name in FEATURE_NAMES]], dtype=float)
    global_prob = float(health_model.predict_proba(x_raw)[0])
    global_logit = float(np.log(np.clip(global_prob, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(global_prob, 1e-6, 1.0 - 1e-6))))

    if profile is None or (profile.effective_sample_size <= 0.0 and not profile.dismissed_flag_counts):
        return {
            "global_prob": global_prob,
            "personal_prob": global_prob,
            "global_logit": global_logit,
            "personal_logit": global_logit,
            "personal_delta_logit": 0.0,
            "personal_feature_shifts": {name: 0.0 for name in FEATURE_NAMES},
            "personal_hazard_shift": 0.0,
        }

    x_std = health_model.transform_std(x_raw)[0]
    dw = np.asarray(profile.delta_w, dtype=float)
    dv = np.asarray(profile.delta_hazard_v, dtype=float)
    feature_shifts = dw * x_std
    delta_logit = float(np.sum(feature_shifts) + profile.delta_b)
    personal_logit = global_logit + delta_logit
    personal_prob = float(_sigmoid(personal_logit))

    # Survival hazard shift bounded to keep Cox curves realistic
    hazard_shift = float(np.clip(np.dot(dv, x_std), -1.2, 1.2))
    return {
        "global_prob": global_prob,
        "personal_prob": personal_prob,
        "global_logit": global_logit,
        "personal_logit": personal_logit,
        "personal_delta_logit": delta_logit,
        "personal_feature_shifts": {
            FEATURE_NAMES[i]: float(feature_shifts[i]) for i in range(len(FEATURE_NAMES))
        },
        "personal_hazard_shift": hazard_shift,
    }


def generate_blind_spots(
    histories: Sequence[LabeledHistoryItem],
    profile: UserPersonalProfile,
) -> list[dict[str, str]]:
    """Mine actionable personal dating patterns and blind spots from user history."""
    insights: list[dict[str, str]] = []
    if not histories:
        insights.append(
            {
                "id": "seed_history",
                "title": "Personal Model Not Seeded Yet",
                "tone": "neutral",
                "detail": (
                    "Add 2–3 past dating experiences (retrospective weight 0.6x) or close an active "
                    "connection outcome so DateLens learns your specific green-flag priorities and blind spots."
                ),
            }
        )
        return insights

    unhealthy = [h for h in histories if h.healthy_fit == 0]
    healthy = [h for h in histories if h.healthy_fit == 1]

    # 1. Chemistry-over-safety / high-spark blind spot
    high_spark_traps = [
        h
        for h in unhealthy
        if h.features.get("mean_spark", 0.0) >= 3.7
        and (
            h.features.get("mean_consistency", 5.0) <= 2.9
            or h.features.get("mean_safety", 5.0) <= 2.9
        )
    ]
    if len(high_spark_traps) >= 2:
        avg_spark = np.mean([h.features["mean_spark"] for h in high_spark_traps])
        avg_cons = np.mean([h.features["mean_consistency"] for h in high_spark_traps])
        avg_weeks = np.mean([h.duration_days / 7.0 for h in high_spark_traps])
        insights.append(
            {
                "id": "spark_blind_spot",
                "title": "High-Chemistry / Low-Consistency Pull",
                "tone": "amber",
                "detail": (
                    f"In {len(high_spark_traps)} of your past connections, strong spark "
                    f"(avg {avg_spark:.1f}/5) masked low follow-through (avg {avg_cons:.1f}/5) "
                    f"and lasted an average of {avg_weeks:.0f} weeks before draining out."
                ),
            }
        )

    # 2. One-sided effort pattern
    one_sided = [h for h in unhealthy if h.features.get("reciprocity_ratio", 0.5) < 0.42]
    if len(one_sided) >= 2:
        insights.append(
            {
                "id": "reciprocity_pattern",
                "title": "Over-Functioning on Effort",
                "tone": "amber",
                "detail": (
                    f"{len(one_sided)} of your unhealthy past connections had low mutual reciprocity "
                    "early on—watch for whether they actively initiate and plan by Date 3."
                ),
            }
        )

    # 3. Top positive / negative personal sensitivity learned by delta_w
    dw = np.asarray(profile.delta_w, dtype=float)
    if np.max(np.abs(dw)) >= 0.08:
        top_idx = int(np.argmax(np.abs(dw)))
        feat_name = FEATURE_NAMES[top_idx]
        spec = FEATURE_SPEC_MAP[feat_name]
        direction = "rewards" if dw[top_idx] > 0 else "penalizes"
        insights.append(
            {
                "id": "learned_sensitivity",
                "title": f"Personal Weight Shift: {spec.label}",
                "tone": "teal",
                "detail": (
                    f"Based on your {profile.n_retrospective} retrospective and {profile.n_live_outcomes} "
                    f"live outcomes (effective N={profile.effective_sample_size:.1f}), your personal layer "
                    f"most strongly adjusts on '{spec.label}' ({direction} fit relative to population baseline)."
                ),
            }
        )

    # 4. Healthy anchor pattern
    if healthy:
        avg_safe = np.mean([h.features["mean_safety"] for h in healthy])
        avg_cons = np.mean([h.features["mean_consistency"] for h in healthy])
        insights.append(
            {
                "id": "healthy_anchor",
                "title": "What Works Best For You",
                "tone": "green",
                "detail": (
                    f"Across your healthy past connection(s), emotional safety averaged {avg_safe:.1f}/5 "
                    f"and consistency averaged {avg_cons:.1f}/5—calm steadiness is your clearest green signal."
                ),
            }
        )

    if not insights:
        insights.append(
            {
                "id": "building_signal",
                "title": "Personalization Active",
                "tone": "teal",
                "detail": (
                    f"Personal layer seeded with {len(histories)} history record(s) "
                    f"(strength {int(round(profile.personalization_strength * 100))}%). "
                    "Continue logging dates and outcomes to sharpen pattern detection."
                ),
            }
        )
    return insights
