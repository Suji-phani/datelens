"""Unified DateLens inference engine: 3-date signal gate, 2-axis quadrant, SHAP, survival & safety override."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

from ml.models import DateLensModelBundle
from ml.personalization import UserPersonalProfile, apply_personal_health_shift
from ml.schema import (
    FEATURE_NAMES,
    FEATURE_SPEC_MAP,
    FLAG_DEFINITIONS,
    QUADRANTS,
    SAFETY_RESOURCES,
    SIGNAL_GATE_MIN_DATES,
    clamp_features,
)


def classify_quadrant(
    health_prob: float,
    surv_12m: float,
    safety_alert_count: float,
) -> tuple[str, bool]:
    """Map separated Health/Fit and 12m Survival probabilities into the 4+1 quadrant state."""
    if health_prob >= 0.58:
        quadrant = "potential_match" if surv_12m >= 0.45 else "healthy_short_horizon"
    elif health_prob < 0.42:
        quadrant = "situationship_risk" if surv_12m >= 0.40 else "pass"
    else:
        quadrant = "proceed_with_caution"

    safety_override = safety_alert_count > 0.0
    if safety_override:
        if quadrant in ("potential_match", "healthy_short_horizon", "proceed_with_caution"):
            quadrant = "pass"
    return quadrant, safety_override


def _confidence_label(date_count: int) -> str:
    if date_count >= 7:
        return "High"
    if date_count >= 4:
        return "Moderate"
    return "Early (Minimum Signal Met)"


class DateLensPredictor:
    """High-level predictor combining global models, personal layer, signal gate, and safety guardrails."""

    def __init__(self, bundle: DateLensModelBundle) -> None:
        self.bundle = bundle

    @classmethod
    def from_artifact(cls, artifact_path: str | Path) -> "DateLensPredictor":
        with open(artifact_path, "rb") as f:
            bundle = pickle.load(f)
        return cls(bundle=bundle)

    def predict_person(
        self,
        features: Mapping[str, float],
        active_flags: Sequence[Mapping[str, Any]] = (),
        personal_profile: UserPersonalProfile | None = None,
        outcome_status: str = "active",
        is_retrospective: bool = False,
        extra_prompts: Sequence[str] = (),
        logged_date_count: int | None = None,
    ) -> dict[str, Any]:
        clamped = clamp_features(features)
        date_count = (
            int(logged_date_count)
            if logged_date_count is not None
            else int(round(clamped["date_count"]))
        )
        non_dismissed_flags = [f for f in active_flags if not f.get("dismissed")]
        safety_alerts = [
            f
            for f in non_dismissed_flags
            if (f.get("tier") == "safety_alert")
            or (
                f.get("code") in FLAG_DEFINITIONS
                and FLAG_DEFINITIONS[f["code"]].tier == "safety_alert"
            )
        ]
        safety_alert_count = float(len(safety_alerts))
        clamped["safety_alert_count"] = min(5.0, safety_alert_count)

        # Gather coaching prompts from active red/safety/green flags
        coaching_prompts: list[str] = []
        for f in non_dismissed_flags:
            code = f.get("code", "")
            prompt = f.get("reflection_prompt") or (
                FLAG_DEFINITIONS[code].reflection_prompt if code in FLAG_DEFINITIONS else ""
            )
            if prompt and prompt not in coaching_prompts:
                coaching_prompts.append(prompt)
        for p in extra_prompts:
            if p and p not in coaching_prompts:
                coaching_prompts.append(p)

        # Hard 3-date signal gate for active connections
        gate_locked = (
            date_count < SIGNAL_GATE_MIN_DATES
            and outcome_status == "active"
            and not is_retrospective
        )

        if gate_locked:
            if not coaching_prompts:
                coaching_prompts = [
                    "Focus on observation over projection: notice consistency between words and follow-through before Date 3.",
                    "Check in with yourself 24 hours after the date—do you feel calmer or more uncertain?",
                ]
            return {
                "gate_locked": True,
                "signal_progress": {
                    "logged": date_count,
                    "required": SIGNAL_GATE_MIN_DATES,
                    "ratio": round(min(1.0, date_count / SIGNAL_GATE_MIN_DATES), 2),
                },
                "quadrant": "locked",
                "verdict_label": f"Gathering Signal ({date_count}/{SIGNAL_GATE_MIN_DATES} dates)",
                "verdict_tone": "neutral",
                "verdict_summary": QUADRANTS["locked"]["summary"],
                "confidence_level": "Locked — Too Early to Predict",
                "health_score": None,
                "global_health_score": None,
                "personal_health_delta": None,
                "sustainability": None,
                "attributions": [],
                "safety_override_active": bool(safety_alerts),
                "safety_resources": SAFETY_RESOURCES if safety_alerts else [],
                "coaching_prompts": coaching_prompts[:4],
                "features": clamped,
            }

        # Unlocked full 2-axis prediction
        shift = apply_personal_health_shift(
            clamped,
            self.bundle.health_model,
            personal_profile,
        )
        global_exp = self.bundle.health_model.explain(clamped)
        surv_detail = self.bundle.survival_model.predict_detail(
            clamped,
            personal_hazard_shift=shift["personal_hazard_shift"],
            date_count=max(1, date_count),
        )

        health_prob = float(shift["personal_prob"])
        global_prob = float(shift["global_prob"])
        surv_12m = float(surv_detail["surv_12m"])

        quadrant, safety_override = classify_quadrant(
            health_prob=health_prob,
            surv_12m=surv_12m,
            safety_alert_count=safety_alert_count,
        )
        q_meta = QUADRANTS[quadrant]
        verdict_label = (
            "Safety Signal Detected — Pause & Protect Boundaries"
            if safety_override
            else q_meta["label"]
        )
        verdict_summary = (
            "Active Tier-2 safety concerns were detected in your journal. DateLens never rates a connection with active safety alerts as a match—review the highlighted boundary notes and support resources."
            if safety_override
            else q_meta["summary"]
        )

        # Combine global SHAP + personal shift per feature
        attributions: list[dict[str, Any]] = []
        for name in FEATURE_NAMES:
            g_shap = float(global_exp["shap_values"][name])
            p_shift = float(shift["personal_feature_shifts"][name])
            total = g_shap + p_shift
            spec = FEATURE_SPEC_MAP[name]
            attributions.append(
                {
                    "feature": name,
                    "label": spec.label,
                    "value": round(clamped[name], 3),
                    "global_shap": round(g_shap, 4),
                    "personal_shift": round(p_shift, 4),
                    "total_shap": round(total, 4),
                }
            )
        attributions.sort(key=lambda item: -abs(item["total_shap"]))

        # Enrich coaching prompts using top risk drivers if still sparse
        if len(coaching_prompts) < 3:
            neg_drivers = [a for a in attributions if a["total_shap"] < -0.15]
            for a in neg_drivers[:2]:
                tip = f"Your biggest downward Health/Fit factor right now is {a['label']} ({a['value']:.1f}). Check whether this improves or repeats over the next two interactions."
                if tip not in coaching_prompts:
                    coaching_prompts.append(tip)
        if not coaching_prompts:
            coaching_prompts.append(
                "Consistency and emotional safety are tracking well—keep pacing naturally and verify shared long-term priorities."
            )

        return {
            "gate_locked": False,
            "signal_progress": {
                "logged": date_count,
                "required": SIGNAL_GATE_MIN_DATES,
                "ratio": 1.0,
            },
            "quadrant": quadrant,
            "verdict_label": verdict_label,
            "verdict_tone": "rose" if safety_override else q_meta["tone"],
            "verdict_summary": verdict_summary,
            "confidence_level": _confidence_label(date_count),
            "health_score": round(health_prob, 4),
            "global_health_score": round(global_prob, 4),
            "personal_health_delta": round(health_prob - global_prob, 4),
            "base_logit": round(float(global_exp["base_logit"]), 4),
            "global_logit": round(float(shift["global_logit"]), 4),
            "personal_logit": round(float(shift["personal_logit"]), 4),
            "sustainability": surv_detail,
            "attributions": attributions[:8],
            "all_attributions": attributions,
            "safety_override_active": safety_override,
            "safety_resources": SAFETY_RESOURCES if safety_override else [],
            "coaching_prompts": coaching_prompts[:4],
            "features": clamped,
        }
