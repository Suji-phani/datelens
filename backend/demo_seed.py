"""Idempotent seeder and resetter for the interactive DateLens portfolio demo account."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.db_models import Person, User
from backend.security import NoteCipher, hash_password
from backend.services import add_date_entry, recompute_user_weights
from ml.inference import DateLensPredictor
from ml.schema import clamp_features

DEMO_EMAIL = "demo@datelens.app"
DEMO_PASSWORD = "datelens-demo-password"
DEMO_NAME = "Maya (Demo)"


def _days_ago(n: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=n)).date().isoformat()


def seed_demo_data(
    db: Session,
    cipher: NoteCipher,
    predictor: DateLensPredictor,
    reset: bool = False,
) -> User:
    """Create or reset the demo user with 3 retrospective histories and 4 active connections."""
    user = db.execute(select(User).where(User.email == DEMO_EMAIL)).scalar_one_or_none()
    if user is not None and reset:
        db.delete(user)
        db.commit()
        user = None

    if user is None:
        user = User(
            email=DEMO_EMAIL,
            display_name=DEMO_NAME,
            password_hash=hash_password(DEMO_PASSWORD),
            is_demo=True,
            opt_in_global_learning=False,
            discreet_mode=False,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    else:
        existing_people = db.execute(select(Person).where(Person.user_id == user.id)).scalars().all()
        if existing_people:
            return user

    # 1. Three retrospective past connections so personal blind spots & delta_w are live immediately
    retro_records = [
        {
            "nickname": "Past: Late-Night Spark",
            "met_context": "Dating app",
            "values_alignment_initial": 2.4,
            "outcome_status": "ended",
            "outcome_healthy": 0,
            "outcome_duration_days": 49.0,
            "outcome_reason": "Ended — hot-and-cold communication & anxiety",
            "retro_features": {
                "mean_energy": 2.1,
                "mean_consistency": 2.0,
                "mean_safety": 2.2,
                "mean_spark": 4.5,
                "values_alignment": 2.4,
                "consistency_slope": -0.6,
                "safety_slope": -0.4,
                "energy_volatility": 0.9,
                "consistency_volatility": 1.0,
                "green_flag_rate": 0.4,
                "red_flag_rate": 1.6,
                "safety_alert_count": 0.0,
                "reciprocity_ratio": 0.30,
                "spark_vs_safety_gap": 2.3,
                "date_count": 5.0,
                "tenure_weeks": 7.0,
            },
        },
        {
            "nickname": "Past: Whirlwind Texting",
            "met_context": "Through friends",
            "values_alignment_initial": 2.2,
            "outcome_status": "ended",
            "outcome_healthy": 0,
            "outcome_duration_days": 63.0,
            "outcome_reason": "Ended — one-sided planning & faded effort",
            "retro_features": {
                "mean_energy": 2.3,
                "mean_consistency": 2.1,
                "mean_safety": 2.5,
                "mean_spark": 4.2,
                "values_alignment": 2.2,
                "consistency_slope": -0.7,
                "safety_slope": -0.3,
                "energy_volatility": 0.7,
                "consistency_volatility": 0.85,
                "green_flag_rate": 0.3,
                "red_flag_rate": 1.4,
                "safety_alert_count": 0.0,
                "reciprocity_ratio": 0.25,
                "spark_vs_safety_gap": 1.7,
                "date_count": 6.0,
                "tenure_weeks": 9.0,
            },
        },
        {
            "nickname": "Past: Steady Relocation",
            "met_context": "Bookstore / Hobby",
            "values_alignment_initial": 3.8,
            "outcome_status": "ended",
            "outcome_healthy": 1,
            "outcome_duration_days": 390.0,
            "outcome_reason": "Ended amicably — moved to different cities",
            "retro_features": {
                "mean_energy": 4.3,
                "mean_consistency": 4.5,
                "mean_safety": 4.6,
                "mean_spark": 3.8,
                "values_alignment": 3.8,
                "consistency_slope": 0.25,
                "safety_slope": 0.30,
                "energy_volatility": 0.2,
                "consistency_volatility": 0.18,
                "green_flag_rate": 1.8,
                "red_flag_rate": 0.1,
                "safety_alert_count": 0.0,
                "reciprocity_ratio": 0.82,
                "spark_vs_safety_gap": -0.8,
                "date_count": 12.0,
                "tenure_weeks": 55.0,
            },
        },
    ]

    for rec in retro_records:
        db.add(
            Person(
                user_id=user.id,
                nickname=rec["nickname"],
                met_context=rec["met_context"],
                values_alignment_initial=rec["values_alignment_initial"],
                is_retrospective=True,
                outcome_status=rec["outcome_status"],
                outcome_healthy=rec["outcome_healthy"],
                outcome_duration_days=rec["outcome_duration_days"],
                outcome_reason=rec["outcome_reason"],
                retro_features_json=json.dumps(clamp_features(rec["retro_features"])),
            )
        )
    db.commit()

    # 2. Four active connections covering all product states
    # A) Coffee Architect -> Potential Match
    coffee = Person(
        user_id=user.id,
        nickname="Coffee Architect",
        met_context="Specialty coffee shop",
        relationship_stage="seeing_regularly",
        values_alignment_initial=4.5,
        interests_ambition_fit=4.6,
        is_retrospective=False,
        outcome_status="active",
    )
    db.add(coffee)
    db.commit()
    db.refresh(coffee)
    coffee_entries = [
        {
            "date_number": 1,
            "date_occurred_at": _days_ago(32),
            "energy_score": 4.2,
            "consistency_score": 4.4,
            "safety_score": 4.3,
            "spark_score": 3.8,
            "reciprocity_score": 4.3,
            "values_score": 4.2,
            "note": "Met near 450 Boylston St after work. Showed up on time, asked thoughtful questions, and felt calm and easy to talk to.",
        },
        {
            "date_number": 2,
            "date_occurred_at": _days_ago(25),
            "energy_score": 4.4,
            "consistency_score": 4.5,
            "safety_score": 4.5,
            "spark_score": 4.0,
            "reciprocity_score": 4.5,
            "values_score": 4.4,
            "note": "Remembered my tea order from last week and confirmed plans ahead of time. Easy peaceful energy with zero guessing games.",
        },
        {
            "date_number": 3,
            "date_occurred_at": _days_ago(18),
            "energy_score": 4.5,
            "consistency_score": 4.6,
            "safety_score": 4.6,
            "spark_score": 4.2,
            "reciprocity_score": 4.5,
            "values_score": 4.6,
            "note": "Had a small scheduling mixup and he apologized sincerely without excuses and took accountability right away. We are on the same page about relationship pace.",
        },
        {
            "date_number": 4,
            "date_occurred_at": _days_ago(10),
            "energy_score": 4.6,
            "consistency_score": 4.7,
            "safety_score": 4.7,
            "spark_score": 4.3,
            "reciprocity_score": 4.6,
            "values_score": 4.6,
            "note": "I needed to head home early for sleep and he respected my boundary immediately with no pressure. Left feeling energized and settled.",
        },
        {
            "date_number": 5,
            "date_occurred_at": _days_ago(3),
            "energy_score": 4.7,
            "consistency_score": 4.8,
            "safety_score": 4.8,
            "spark_score": 4.4,
            "reciprocity_score": 4.7,
            "values_score": 4.7,
            "note": "Cooked dinner together. Shared values on family and lifestyle feel naturally aligned and communication is steady even during his busy week.",
        },
    ]
    for e in coffee_entries:
        db.refresh(coffee)
        add_date_entry(db, coffee, e, cipher)

    # B) Midnight Musician -> Draining Situationship Risk (High spark, volatile rollercoaster)
    musician = Person(
        user_id=user.id,
        nickname="Midnight Musician",
        met_context="Live indie concert",
        relationship_stage="seeing_regularly",
        values_alignment_initial=3.3,
        interests_ambition_fit=3.2,
        is_retrospective=False,
        outcome_status="active",
    )
    db.add(musician)
    db.commit()
    db.refresh(musician)
    musician_entries = [
        {
            "date_number": 1,
            "date_occurred_at": _days_ago(28),
            "energy_score": 3.6,
            "consistency_score": 3.6,
            "safety_score": 2.7,
            "spark_score": 4.9,
            "reciprocity_score": 3.4,
            "values_score": 3.3,
            "note": "Electric chemistry after the show, stayed out talking late. Intense compliments right away and huge spark.",
        },
        {
            "date_number": 2,
            "date_occurred_at": _days_ago(20),
            "energy_score": 2.2,
            "consistency_score": 2.4,
            "safety_score": 2.2,
            "spark_score": 4.9,
            "reciprocity_score": 2.8,
            "values_score": 3.2,
            "note": "Super affectionate in person, then went cold and distant for three days. Left feeling oddly anxious.",
        },
        {
            "date_number": 3,
            "date_occurred_at": _days_ago(11),
            "energy_score": 3.3,
            "consistency_score": 3.5,
            "safety_score": 2.5,
            "spark_score": 5.0,
            "reciprocity_score": 3.3,
            "values_score": 3.2,
            "note": "Planned a spontaneous rooftop night and pulled me right back in, though it still feels hot and cold whenever we get close.",
        },
        {
            "date_number": 4,
            "date_occurred_at": _days_ago(3),
            "energy_score": 2.0,
            "consistency_score": 2.5,
            "safety_score": 2.1,
            "spark_score": 4.8,
            "reciprocity_score": 2.7,
            "values_score": 3.1,
            "note": "Brought up the mixed communication and he got defensive and turned it around on me. Came home walking on eggshells.",
        },
    ]
    for e in musician_entries:
        db.refresh(musician)
        add_date_entry(db, musician, e, cipher)

    # C) Sunday Runner -> Hard 3-Date Gate Locked (2/3)
    runner = Person(
        user_id=user.id,
        nickname="Sunday Runner",
        met_context="Run club",
        relationship_stage="early_dates",
        values_alignment_initial=3.8,
        interests_ambition_fit=4.0,
        is_retrospective=False,
        outcome_status="active",
    )
    db.add(runner)
    db.commit()
    db.refresh(runner)
    runner_entries = [
        {
            "date_number": 1,
            "date_occurred_at": _days_ago(9),
            "energy_score": 4.0,
            "consistency_score": 4.0,
            "safety_score": 4.0,
            "spark_score": 3.5,
            "reciprocity_score": 4.0,
            "values_score": 3.9,
            "note": "Grabbed smoothies after our 5k. Showed up on time and asked thoughtful questions about my studio work.",
        },
        {
            "date_number": 2,
            "date_occurred_at": _days_ago(2),
            "energy_score": 3.8,
            "consistency_score": 3.8,
            "safety_score": 4.0,
            "spark_score": 3.6,
            "reciprocity_score": 3.8,
            "values_score": 3.8,
            "note": "Easy walk around the park; felt grounded and comfortable, though still getting a feel for long-term pace.",
        },
    ]
    for e in runner_entries:
        db.refresh(runner)
        add_date_entry(db, runner, e, cipher)

    # D) Vague Texter -> Pass (Low fit & low sustainability)
    vague = Person(
        user_id=user.id,
        nickname="Vague Texter",
        met_context="Hinge",
        relationship_stage="early_dates",
        values_alignment_initial=1.8,
        interests_ambition_fit=2.0,
        is_retrospective=False,
        outcome_status="active",
    )
    db.add(vague)
    db.commit()
    db.refresh(vague)
    vague_entries = [
        {
            "date_number": 1,
            "date_occurred_at": _days_ago(24),
            "energy_score": 2.4,
            "consistency_score": 2.2,
            "safety_score": 2.5,
            "spark_score": 2.3,
            "reciprocity_score": 2.0,
            "values_score": 2.0,
            "note": "Talked about themselves nonstop for two hours and never asked me a single question.",
        },
        {
            "date_number": 2,
            "date_occurred_at": _days_ago(18),
            "energy_score": 2.0,
            "consistency_score": 1.6,
            "safety_score": 2.2,
            "spark_score": 2.0,
            "reciprocity_score": 1.5,
            "values_score": 1.8,
            "note": "Cancelled last minute Friday evening, then offered vague plans for next week without following up.",
        },
        {
            "date_number": 3,
            "date_occurred_at": _days_ago(11),
            "energy_score": 1.8,
            "consistency_score": 1.6,
            "safety_score": 2.0,
            "spark_score": 2.0,
            "reciprocity_score": 1.5,
            "values_score": 1.7,
            "note": "I planned everything again and felt completely drained afterward. Said they want no labels and are not looking for anything serious.",
        },
        {
            "date_number": 4,
            "date_occurred_at": _days_ago(4),
            "energy_score": 1.6,
            "consistency_score": 1.4,
            "safety_score": 1.8,
            "spark_score": 1.8,
            "reciprocity_score": 1.4,
            "values_score": 1.6,
            "note": "Showed up 30 mins late, dismissed my feelings when I brought it up, and left me walking on eggshells.",
        },
    ]
    for e in vague_entries:
        db.refresh(vague)
        add_date_entry(db, vague, e, cipher)

    # Recompute demo user's personalized weights from retrospective records
    recompute_user_weights(db, user.id, predictor)
    return user
