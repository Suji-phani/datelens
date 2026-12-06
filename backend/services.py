"""Domain services linking ORM records, Fernet note encryption, local NLP, and ML inference."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from backend.db_models import (
    AnonymizedFeatureSnapshot,
    DateEntry,
    ExtractedFlag,
    Person,
    User,
    UserModelWeights,
)
from backend.security import NoteCipher
from ml.inference import DateLensPredictor
from ml.nlp_extractor import get_flag_extractor
from ml.personalization import (
    LabeledHistoryItem,
    UserPersonalProfile,
    fit_personal_profile,
    generate_blind_spots,
)
from ml.schema import FLAG_DEFINITIONS, clamp_features, extract_features_from_entries


def load_personal_profile(db: Session, user_id: int) -> UserPersonalProfile:
    row = db.get(UserModelWeights, user_id)
    if row is None or not row.weights_json:
        return UserPersonalProfile()
    try:
        return UserPersonalProfile.from_dict(json.loads(row.weights_json))
    except Exception:
        return UserPersonalProfile()


def _flag_dicts(flags: Sequence[ExtractedFlag]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for f in flags:
        defn = FLAG_DEFINITIONS.get(f.code)
        out.append(
            {
                "id": f.id,
                "entry_id": f.entry_id,
                "code": f.code,
                "tier": f.tier,
                "label": f.label,
                "confidence": round(float(f.confidence), 3),
                "evidence_quote": f.evidence_quote,
                "dismissed": bool(f.dismissed),
                "description": defn.description if defn else "",
                "reflection_prompt": defn.reflection_prompt if defn else "",
            }
        )
    return out


def build_person_features(person: Person) -> dict[str, float]:
    flags_list = _flag_dicts(person.flags)
    combined_values = (
        0.65 * float(person.values_alignment_initial)
        + 0.35 * float(getattr(person, "interests_ambition_fit", person.values_alignment_initial))
    )
    if person.entries:
        entry_dicts = [
            {
                "date_number": e.date_number,
                "date_occurred_at": e.date_occurred_at,
                "created_at": e.created_at.isoformat() if e.created_at else "",
                "energy_score": e.energy_score,
                "consistency_score": e.consistency_score,
                "safety_score": e.safety_score,
                "spark_score": e.spark_score,
                "reciprocity_score": e.reciprocity_score,
                "values_score": e.values_score,
            }
            for e in person.entries
        ]
        return extract_features_from_entries(
            entry_dicts,
            values_alignment=combined_values,
            active_flags=flags_list,
        )
    if person.retro_features_json:
        try:
            raw = json.loads(person.retro_features_json)
            return clamp_features(raw)
        except Exception:
            pass
    return extract_features_from_entries(
        [],
        values_alignment=combined_values,
        active_flags=flags_list,
    )


def collect_user_histories(db: Session, user_id: int) -> tuple[list[LabeledHistoryItem], dict[str, int]]:
    people = (
        db.execute(
            select(Person)
            .where(Person.user_id == user_id)
            .options(selectinload(Person.entries), selectinload(Person.flags))
        )
        .scalars()
        .all()
    )

    histories: list[LabeledHistoryItem] = []
    dismissed_counts: dict[str, int] = {}

    for p in people:
        for f in p.flags:
            if f.dismissed:
                dismissed_counts[f.code] = dismissed_counts.get(f.code, 0) + 1

        if p.outcome_status in ("ended", "committed") and p.outcome_healthy is not None:
            feats = build_person_features(p)
            duration = float(
                p.outcome_duration_days
                if p.outcome_duration_days is not None
                else max(14.0, feats.get("tenure_weeks", 4.0) * 7.0)
            )
            histories.append(
                LabeledHistoryItem(
                    features=feats,
                    healthy_fit=int(p.outcome_healthy),
                    duration_days=duration,
                    event_ended=1 if p.outcome_status == "ended" else 0,
                    is_retrospective=bool(p.is_retrospective),
                    label_alias=p.nickname,
                    outcome_reason=p.outcome_reason,
                    stage_reached=getattr(p, "relationship_stage", ""),
                )
            )

    return histories, dismissed_counts


def recompute_user_weights(
    db: Session,
    user_id: int,
    predictor: DateLensPredictor,
) -> tuple[UserPersonalProfile, list[dict[str, str]]]:
    histories, dismissed_counts = collect_user_histories(db, user_id)
    profile = fit_personal_profile(
        histories,
        predictor.bundle.health_model,
        predictor.bundle.survival_model,
        dismissed_flag_counts=dismissed_counts,
    )
    row = db.get(UserModelWeights, user_id)
    payload = json.dumps(profile.to_dict())
    if row is None:
        row = UserModelWeights(user_id=user_id, weights_json=payload)
        db.add(row)
    else:
        row.weights_json = payload
    db.commit()
    blind_spots = generate_blind_spots(histories, profile)
    return profile, blind_spots


def maybe_record_anonymized_snapshot(
    db: Session,
    user: User,
    features: Mapping[str, float],
    healthy_fit: int,
    duration_days: float,
    event_ended: int,
    is_retrospective: bool,
) -> bool:
    """Only store anonymized numeric features if user explicitly opted in."""
    if not user.opt_in_global_learning:
        return False
    snap = AnonymizedFeatureSnapshot(
        features_json=json.dumps(clamp_features(features)),
        healthy_fit=int(healthy_fit),
        duration_days=float(max(1.0, duration_days)),
        event_ended=int(event_ended),
        is_retrospective=bool(is_retrospective),
    )
    db.add(snap)
    db.commit()
    return True


def add_date_entry(
    db: Session,
    person: Person,
    payload: Mapping[str, Any],
    cipher: NoteCipher,
) -> DateEntry:
    note_plain = str(payload.get("note", "") or "")
    extractor = get_flag_extractor()
    nlp_res = extractor.extract(note_plain, person_aliases=[person.nickname])

    next_num = (max((e.date_number for e in person.entries), default=0)) + 1
    date_num = int(payload.get("date_number") or next_num)
    date_occurred_at = str(
        payload.get("date_occurred_at") or datetime.now(timezone.utc).date().isoformat()
    )

    encrypted = cipher.encrypt(note_plain)
    entry = DateEntry(
        person_id=person.id,
        date_number=date_num,
        date_occurred_at=date_occurred_at,
        energy_score=float(payload.get("energy_score", 3.0)),
        consistency_score=float(payload.get("consistency_score", 3.0)),
        safety_score=float(payload.get("safety_score", 3.0)),
        spark_score=float(payload.get("spark_score", 3.0)),
        reciprocity_score=float(payload.get("reciprocity_score", 3.0)),
        values_score=(
            float(payload["values_score"]) if payload.get("values_score") is not None else None
        ),
        encrypted_note=encrypted,
        redaction_count=nlp_res.redaction_count,
        redaction_types_json=json.dumps(nlp_res.redaction_types),
        reflection_prompts_json=json.dumps(nlp_res.reflection_prompts),
    )
    db.add(entry)
    db.flush()

    for flag in nlp_res.flags:
        db.add(
            ExtractedFlag(
                person_id=person.id,
                entry_id=entry.id,
                code=flag.code,
                tier=flag.tier,
                label=flag.label,
                confidence=flag.confidence,
                evidence_quote=flag.evidence_quote,
                dismissed=False,
            )
        )

    person.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.expire_all()
    db.refresh(entry)
    return entry


def serialize_person_summary(
    person: Person,
    predictor: DateLensPredictor,
    profile: UserPersonalProfile,
) -> dict[str, Any]:
    features = build_person_features(person)
    flags = _flag_dicts(person.flags)
    extra_prompts: list[str] = []
    if person.entries:
        latest = sorted(person.entries, key=lambda e: e.date_number)[-1]
        try:
            extra_prompts = json.loads(latest.reflection_prompts_json or "[]")
        except Exception:
            extra_prompts = []

    if not person.is_retrospective:
        actual_date_count = len(person.entries)
    elif person.entries:
        actual_date_count = len(person.entries)
    else:
        retro_raw_dates = None
        if person.retro_features_json:
            try:
                retro_raw_dates = json.loads(person.retro_features_json).get("actual_dates_count")
            except Exception:
                retro_raw_dates = None
        actual_date_count = (
            int(retro_raw_dates)
            if retro_raw_dates is not None
            else int(round(features.get("date_count", 1)))
        )

    prediction = predictor.predict_person(
        features=features,
        active_flags=flags,
        personal_profile=profile,
        outcome_status=person.outcome_status,
        is_retrospective=person.is_retrospective,
        extra_prompts=extra_prompts,
        logged_date_count=actual_date_count,
    )

    active_flags = [f for f in flags if not f["dismissed"]]
    return {
        "id": person.id,
        "nickname": person.nickname,
        "met_context": person.met_context,
        "relationship_stage": getattr(person, "relationship_stage", "early_dates"),
        "values_alignment_initial": person.values_alignment_initial,
        "interests_ambition_fit": getattr(person, "interests_ambition_fit", 3.5),
        "is_retrospective": person.is_retrospective,
        "outcome_status": person.outcome_status,
        "outcome_healthy": person.outcome_healthy,
        "outcome_duration_days": person.outcome_duration_days,
        "outcome_reason": person.outcome_reason,
        "date_count": actual_date_count,
        "green_flag_count": sum(1 for f in active_flags if f["tier"] == "green"),
        "red_flag_count": sum(1 for f in active_flags if f["tier"] == "red"),
        "safety_alert_count": sum(1 for f in active_flags if f["tier"] == "safety_alert"),
        "prediction": prediction,
        "updated_at": person.updated_at.isoformat() if person.updated_at else "",
    }


def serialize_person_detail(
    person: Person,
    cipher: NoteCipher,
    predictor: DateLensPredictor,
    profile: UserPersonalProfile,
) -> dict[str, Any]:
    summary = serialize_person_summary(person, predictor, profile)
    entries_sorted = sorted(person.entries, key=lambda e: e.date_number)
    entries_out: list[dict[str, Any]] = []
    for e in entries_sorted:
        try:
            redaction_types = json.loads(e.redaction_types_json or "[]")
        except Exception:
            redaction_types = []
        try:
            prompts = json.loads(e.reflection_prompts_json or "[]")
        except Exception:
            prompts = []

        entries_out.append(
            {
                "id": e.id,
                "date_number": e.date_number,
                "date_occurred_at": e.date_occurred_at,
                "energy_score": e.energy_score,
                "consistency_score": e.consistency_score,
                "safety_score": e.safety_score,
                "spark_score": e.spark_score,
                "reciprocity_score": e.reciprocity_score,
                "values_score": e.values_score,
                "note": cipher.decrypt(e.encrypted_note),
                "redaction_count": e.redaction_count,
                "redaction_types": redaction_types,
                "reflection_prompts": prompts,
                "created_at": e.created_at.isoformat() if e.created_at else "",
            }
        )

    summary["entries"] = entries_out
    summary["flags"] = _flag_dicts(person.flags)
    return summary
