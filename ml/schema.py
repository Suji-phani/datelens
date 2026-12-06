"""Behavioral feature schema, 2-tier flag taxonomy, 4-quadrant logic, and safety resources."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

SIGNAL_GATE_MIN_DATES = 3
CENSOR_HORIZON_DAYS = 730
SURVIVAL_HORIZONS_DAYS = [30, 90, 180, 365, 540, 730]


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    description: str
    min_val: float
    max_val: float
    default: float
    direction_hint: str  # "positive", "negative", "context"


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "mean_energy",
        "Post-Date Energy",
        "Average feeling leaving dates (1 = drained/anxious, 5 = calm & energized).",
        1.0,
        5.0,
        3.0,
        "positive",
    ),
    FeatureSpec(
        "mean_consistency",
        "Follow-Through Consistency",
        "Average reliability in plans, texting cadence, and keeping commitments.",
        1.0,
        5.0,
        3.0,
        "positive",
    ),
    FeatureSpec(
        "mean_safety",
        "Emotional Safety",
        "How safe and comfortable it feels to be honest and set boundaries.",
        1.0,
        5.0,
        3.0,
        "positive",
    ),
    FeatureSpec(
        "mean_spark",
        "Chemistry & Spark",
        "Romantic pull, playfulness, and attraction.",
        1.0,
        5.0,
        3.0,
        "context",
    ),
    FeatureSpec(
        "values_alignment",
        "Core Values & Pace Alignment",
        "Alignment on relationship intent, life goals, and lifestyle.",
        1.0,
        5.0,
        3.0,
        "positive",
    ),
    FeatureSpec(
        "consistency_slope",
        "Consistency Trajectory",
        "Trend in reliability from earlier dates to recent dates.",
        -2.0,
        2.0,
        0.0,
        "positive",
    ),
    FeatureSpec(
        "safety_slope",
        "Emotional Safety Trajectory",
        "Whether comfort and openness are deepening or eroding over time.",
        -2.0,
        2.0,
        0.0,
        "positive",
    ),
    FeatureSpec(
        "energy_volatility",
        "Emotional Rollercoaster",
        "Date-to-date swings in post-date energy (std dev).",
        0.0,
        2.0,
        0.0,
        "negative",
    ),
    FeatureSpec(
        "consistency_volatility",
        "Hot-and-Cold Volatility",
        "Date-to-date swings in responsiveness and effort (std dev).",
        0.0,
        2.0,
        0.0,
        "negative",
    ),
    FeatureSpec(
        "green_flag_rate",
        "Green Flag Density",
        "Active green flags observed per logged interaction.",
        0.0,
        4.0,
        0.5,
        "positive",
    ),
    FeatureSpec(
        "red_flag_rate",
        "Red Flag Density",
        "Active compatibility red flags observed per logged interaction.",
        0.0,
        4.0,
        0.0,
        "negative",
    ),
    FeatureSpec(
        "safety_alert_count",
        "Safety & Boundary Alerts",
        "Count of active Tier-2 safety concerns (coercion, control, isolation, threats).",
        0.0,
        5.0,
        0.0,
        "negative",
    ),
    FeatureSpec(
        "reciprocity_ratio",
        "Mutual Effort & Curiosity",
        "Balance of initiative, planning, and curiosity (0 = one-sided, 1 = mutual).",
        0.0,
        1.0,
        0.5,
        "positive",
    ),
    FeatureSpec(
        "spark_vs_safety_gap",
        "Chemistry-Over-Safety Gap",
        "Excess of spark above emotional safety (high gap correlates with situationships).",
        -4.0,
        4.0,
        0.0,
        "negative",
    ),
    FeatureSpec(
        "date_count",
        "Logged Interactions",
        "Total dates or meaningful check-ins logged.",
        1.0,
        30.0,
        3.0,
        "context",
    ),
    FeatureSpec(
        "tenure_weeks",
        "Weeks Seeing Each Other",
        "Elapsed time in weeks from first interaction to latest log.",
        0.0,
        104.0,
        4.0,
        "context",
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
FEATURE_SPEC_MAP: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURE_SPECS}


@dataclass(frozen=True)
class FlagDefinition:
    code: str
    tier: str  # "green", "red", "safety_alert"
    label: str
    description: str
    reflection_prompt: str


FLAG_DEFINITIONS: dict[str, FlagDefinition] = {
    # --- Green flags ---
    "consistent_follow_through": FlagDefinition(
        "consistent_follow_through",
        "green",
        "Consistent Follow-Through",
        "Follows through on plans, communicates clearly, and respects your time.",
        "Notice whether this reliability stays steady on busy or stressful weeks.",
    ),
    "emotional_accountability": FlagDefinition(
        "emotional_accountability",
        "green",
        "Emotional Accountability",
        "Owns mistakes calmly without defensiveness or blame-shifting.",
        "Ask how they handle disagreements when tired or stressed.",
    ),
    "respects_boundaries": FlagDefinition(
        "respects_boundaries",
        "green",
        "Respects Boundaries",
        "Accepts 'no' or pacing limits gracefully without sulking or pressure.",
        "Keep noticing how comfortable you feel expressing small preferences.",
    ),
    "genuine_curiosity": FlagDefinition(
        "genuine_curiosity",
        "green",
        "Genuine Curiosity & Listening",
        "Asks thoughtful questions, remembers details, and engages reciprocally.",
        "Pay attention to whether you feel genuinely known, not just entertained.",
    ),
    "aligned_life_goals": FlagDefinition(
        "aligned_life_goals",
        "green",
        "Aligned Life Goals & Intent",
        "Shares compatible intentions on relationship pace, values, and future.",
        "Clarify one practical priority (location, lifestyle, family timeline) early.",
    ),
    "calm_presence": FlagDefinition(
        "calm_presence",
        "green",
        "Calm, Grounded Presence",
        "Leaves you feeling settled, clear-headed, and safe rather than anxious.",
        "Notice how your nervous system feels 24 hours after seeing them.",
    ),
    # --- Tier-1 Red flags (compatibility & behavioral friction) ---
    "hot_and_cold": FlagDefinition(
        "hot_and_cold",
        "red",
        "Hot-and-Cold Effort",
        "Alternates between intense affection/attention and sudden distance or breadcrumbing.",
        "Observe if warmth only spikes right when you pull back—that is an intermittent-reward loop.",
    ),
    "inconsistent_follow_through": FlagDefinition(
        "inconsistent_follow_through",
        "red",
        "Inconsistent Follow-Through",
        "Frequent last-minute cancellations, vagueness, or broken small promises.",
        "Hold a clear boundary around advance planning before investing another weekend.",
    ),
    "deflection_no_accountability": FlagDefinition(
        "deflection_no_accountability",
        "red",
        "Deflection & No Accountability",
        "Turns feedback around, invalidates feelings, or avoids owning clear missteps.",
        "Try naming one small unmet expectation directly and watch whether they listen or deflect.",
    ),
    "one_sided_effort": FlagDefinition(
        "one_sided_effort",
        "red",
        "One-Sided Effort",
        "You carry most of the initiating, planning, or emotional curiosity.",
        "Step back from initiating for a few days to see whether mutual effort appears.",
    ),
    "values_goal_mismatch": FlagDefinition(
        "values_goal_mismatch",
        "red",
        "Values or Pace Mismatch",
        "Clear gap on exclusivity, communication needs, or life direction.",
        "Name what you are looking for plainly rather than hoping alignment shifts on its own.",
    ),
    "post_date_anxiety": FlagDefinition(
        "post_date_anxiety",
        "red",
        "Post-Date Drain or Anxiety",
        "Repeatedly leaving interactions confused, drained, or walking on eggshells.",
        "Track whether you feel drained before dates or only afterward—both matter.",
    ),
    "rushing_intimacy": FlagDefinition(
        "rushing_intimacy",
        "red",
        "Premature Intensity / Rushing Pace",
        "Pushes rapid attachment or future-faking far ahead of real trust.",
        "Slow the cadence intentionally and observe how they respond to steady pacing.",
    ),
    # --- Tier-2 Safety Alerts (never gamified; triggers Safety Override) ---
    "controlling_behavior": FlagDefinition(
        "controlling_behavior",
        "safety_alert",
        "Controlling or Monitoring Behavior",
        "Monitors whereabouts, dictates clothing/schedule, checks phone, or demands constant proof.",
        "Pause investment and lean on a trusted friend outside this connection.",
    ),
    "isolation_tactics": FlagDefinition(
        "isolation_tactics",
        "safety_alert",
        "Isolation from Support Network",
        "Discourages time with friends/family or creates conflict whenever you see people close to you.",
        "Keep your regular plans with trusted friends and share what you have noticed.",
    ),
    "coercion_boundary_violation": FlagDefinition(
        "coercion_boundary_violation",
        "safety_alert",
        "Boundary Violation or Coercion",
        "Ignores explicit 'no', pressures physical/emotional limits, or guilts you for saying no.",
        "Your boundaries are non-negotiable; consider stepping back and reaching out to support.",
    ),
    "intimidation_threats": FlagDefinition(
        "intimidation_threats",
        "safety_alert",
        "Intimidation, Volatility, or Threats",
        "Explosive anger, throwing/hitting objects, veiled threats, or fear-inducing reactions.",
        "Prioritize physical and emotional safety first; do not feel pressured to explain in person.",
    ),
}

SAFETY_FLAG_CODES: frozenset[str] = frozenset(
    code for code, defn in FLAG_DEFINITIONS.items() if defn.tier == "safety_alert"
)

QUADRANTS: dict[str, dict[str, str]] = {
    "potential_match": {
        "label": "Potential Match",
        "short": "Healthy & Sustainable",
        "summary": "High emotional safety, steady follow-through, and strong long-term sustainability outlook.",
        "tone": "green",
    },
    "healthy_short_horizon": {
        "label": "Good Connection, Short Runway",
        "short": "Healthy, Shorter Horizon",
        "summary": "Warm, respectful dynamic, though goals, timing, or early signals point to a shorter horizon.",
        "tone": "teal",
    },
    "proceed_with_caution": {
        "label": "Proceed with Caution",
        "short": "Mixed Signal",
        "summary": "Both promising qualities and clear friction points—gather more consistent signal before deep investment.",
        "tone": "amber",
    },
    "situationship_risk": {
        "label": "Draining Situationship Risk",
        "short": "High Persistence, Low Health",
        "summary": "Strong chemistry or intermittent warmth may keep this dragging on despite low safety or inconsistency.",
        "tone": "orange",
    },
    "pass": {
        "label": "Pass",
        "short": "Low Fit & Low Sustainability",
        "summary": "Recurring friction, low emotional safety, or misaligned fundamentals suggest moving on cleanly.",
        "tone": "rose",
    },
    "locked": {
        "label": "Gathering Signal",
        "short": "Early Signal Gate",
        "summary": "Verdict and sustainability forecast unlock after 3 logged dates so one evening never drives a rushed verdict.",
        "tone": "neutral",
    },
}

SAFETY_RESOURCES: list[dict[str, str]] = [
    {
        "name": "Love Is Respect (24/7 Healthy Relationship Support)",
        "contact": "Text LOVEIS to 22522 or call 1-866-331-9474",
        "url": "https://www.loveisrespect.org/",
    },
    {
        "name": "National Domestic Violence Hotline",
        "contact": "Call 1-800-799-7233 or text START to 88788",
        "url": "https://www.thehotline.org/",
    },
    {
        "name": "Crisis Text Line",
        "contact": "Text HOME to 741741 (free, 24/7 confidential support)",
        "url": "https://www.crisistextline.org/",
    },
]


def _parse_iso_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _linear_slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x = x - x.mean()
    y = np.asarray(values, dtype=float) - float(np.mean(values))
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 0.0
    # Scale slope across total progression so 2->5 dates remains comparable
    raw = float(np.dot(x, y) / denom) * max(1.0, (n - 1) * 0.5)
    return float(np.clip(raw, -2.0, 2.0))


def clamp_features(raw: Mapping[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in FEATURE_SPECS:
        val = float(raw.get(spec.name, spec.default))
        if not np.isfinite(val):
            val = spec.default
        out[spec.name] = float(np.clip(val, spec.min_val, spec.max_val))
    return out


def features_dict_to_array(features: Mapping[str, float]) -> np.ndarray:
    clamped = clamp_features(features)
    return np.asarray([clamped[name] for name in FEATURE_NAMES], dtype=float)


def extract_features_from_entries(
    entries: Sequence[Mapping[str, Any]],
    values_alignment: float | None = None,
    active_flags: Sequence[Mapping[str, Any]] | None = None,
    tenure_weeks_override: float | None = None,
) -> dict[str, float]:
    """Build the 16-feature vector from ordered date entries and non-dismissed flags."""
    if not entries:
        base = {spec.name: spec.default for spec in FEATURE_SPECS}
        if values_alignment is not None:
            base["values_alignment"] = float(values_alignment)
        base["date_count"] = 1.0
        return clamp_features(base)

    # Sort chronologically by date_number then created_at
    sorted_entries = sorted(
        entries,
        key=lambda e: (
            int(e.get("date_number", 0)),
            str(e.get("date_occurred_at") or e.get("created_at") or ""),
        ),
    )

    energies = [float(e.get("energy_score", 3.0)) for e in sorted_entries]
    consistencies = [float(e.get("consistency_score", 3.0)) for e in sorted_entries]
    safeties = [float(e.get("safety_score", 3.0)) for e in sorted_entries]
    sparks = [float(e.get("spark_score", 3.0)) for e in sorted_entries]
    reciprocities = [float(e.get("reciprocity_score", 3.0)) for e in sorted_entries]
    val_aligns = [
        float(e["values_score"])
        for e in sorted_entries
        if e.get("values_score") is not None
    ]

    mean_energy = float(np.mean(energies))
    mean_consistency = float(np.mean(consistencies))
    mean_safety = float(np.mean(safeties))
    mean_spark = float(np.mean(sparks))

    if values_alignment is not None and val_aligns:
        val_align = 0.5 * float(values_alignment) + 0.5 * float(np.mean(val_aligns))
    elif values_alignment is not None:
        val_align = float(values_alignment)
    elif val_aligns:
        val_align = float(np.mean(val_aligns))
    else:
        val_align = 3.0

    # Reciprocity on [1..5] normalized to [0..1]
    reciprocity_ratio = float(np.clip((np.mean(reciprocities) - 1.0) / 4.0, 0.0, 1.0))

    n_dates = len(sorted_entries)

    # Flags calculation
    green_count = 0
    red_count = 0
    safety_alert_count = 0
    if active_flags is not None:
        for flag in active_flags:
            if flag.get("dismissed"):
                continue
            tier = flag.get("tier") or (
                FLAG_DEFINITIONS[flag["code"]].tier
                if flag.get("code") in FLAG_DEFINITIONS
                else "red"
            )
            if tier == "green":
                green_count += 1
            elif tier == "safety_alert":
                safety_alert_count += 1
            else:
                red_count += 1
    else:
        for entry in sorted_entries:
            for flag in entry.get("flags", []):
                if flag.get("dismissed"):
                    continue
                tier = flag.get("tier")
                if tier == "green":
                    green_count += 1
                elif tier == "safety_alert":
                    safety_alert_count += 1
                elif tier == "red":
                    red_count += 1

    # Tenure in weeks
    if tenure_weeks_override is not None:
        tenure_weeks = float(tenure_weeks_override)
    else:
        parsed_dates = [
            _parse_iso_dt(e.get("date_occurred_at") or e.get("created_at"))
            for e in sorted_entries
        ]
        valid_dates = [d for d in parsed_dates if d is not None]
        if len(valid_dates) >= 2:
            span_days = max(0.0, (max(valid_dates) - min(valid_dates)).total_seconds() / 86400.0)
            tenure_weeks = span_days / 7.0
        else:
            tenure_weeks = max(0.5, (n_dates - 1) * 1.2)

    features = {
        "mean_energy": mean_energy,
        "mean_consistency": mean_consistency,
        "mean_safety": mean_safety,
        "mean_spark": mean_spark,
        "values_alignment": val_align,
        "consistency_slope": _linear_slope(consistencies),
        "safety_slope": _linear_slope(safeties),
        "energy_volatility": float(np.std(energies)) if n_dates >= 2 else 0.0,
        "consistency_volatility": float(np.std(consistencies)) if n_dates >= 2 else 0.0,
        "green_flag_rate": green_count / max(1, n_dates),
        "red_flag_rate": red_count / max(1, n_dates),
        "safety_alert_count": float(safety_alert_count),
        "reciprocity_ratio": reciprocity_ratio,
        "spark_vs_safety_gap": mean_spark - mean_safety,
        "date_count": float(n_dates),
        "tenure_weeks": tenure_weeks,
    }
    return clamp_features(features)
