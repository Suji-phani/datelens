"""Starlette ASGI application serving DateLens REST API and mobile-first PWA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from backend.config import Settings, get_settings
from backend.database import Base, build_engine, ensure_schema_migrations, make_session_factory
from backend.db_models import (
    AnonymizedFeatureSnapshot,
    ExtractedFlag,
    Person,
    User,
)
from backend.demo_seed import DEMO_EMAIL, seed_demo_data
from backend.security import (
    NoteCipher,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.services import (
    add_date_entry,
    build_person_features,
    collect_user_histories,
    load_personal_profile,
    maybe_record_anonymized_snapshot,
    recompute_user_weights,
    serialize_person_detail,
    serialize_person_summary,
)
from ml.inference import DateLensPredictor
from ml.nlp_extractor import get_flag_extractor
from ml.personalization import generate_blind_spots
from ml.schema import FEATURE_SPECS, FLAG_DEFINITIONS, QUADRANTS, SAFETY_RESOURCES, clamp_features
from ml.train import train_and_save


# --- Request validation models ---
class RegisterPayload(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    display_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=6, max_length=200)
    opt_in_global_learning: bool = False


class LoginPayload(BaseModel):
    email: str = Field(min_length=3, max_length=200)
    password: str = Field(min_length=1, max_length=200)


class SettingsPayload(BaseModel):
    opt_in_global_learning: bool | None = None
    discreet_mode: bool | None = None
    display_name: str | None = Field(default=None, min_length=1, max_length=120)


class RetrospectiveItemPayload(BaseModel):
    nickname: str = Field(min_length=1, max_length=100)
    met_context: str = Field(default="Past experience", max_length=120)
    stage_reached: str = Field(
        default="one_date",
        pattern="^(talking_stage|one_date|two_dates|short_term|relationship)$",
    )
    dates_count: int | None = Field(default=None, ge=0, le=500)
    ended_category: str = Field(default="", max_length=80)
    outcome_healthy: int = Field(ge=0, le=1)
    duration_days: float = Field(ge=1.0, le=3650.0)
    outcome_reason: str = Field(default="", max_length=250)
    mean_energy: float = Field(ge=1.0, le=5.0, default=3.0)
    mean_consistency: float = Field(ge=1.0, le=5.0, default=3.0)
    mean_safety: float = Field(ge=1.0, le=5.0, default=3.0)
    mean_spark: float = Field(ge=1.0, le=5.0, default=3.0)
    values_alignment: float = Field(ge=1.0, le=5.0, default=3.0)
    reciprocity_score: float = Field(ge=1.0, le=5.0, default=3.0)
    red_flag_count: int = Field(ge=0, le=10, default=0)
    green_flag_count: int = Field(ge=0, le=10, default=0)


class RetrospectiveBatchPayload(BaseModel):
    items: list[RetrospectiveItemPayload] = Field(min_length=1, max_length=10)


class CreatePersonPayload(BaseModel):
    nickname: str = Field(min_length=1, max_length=100)
    met_context: str = Field(default="Through friends", max_length=120)
    relationship_stage: str = Field(
        default="early_dates",
        pattern="^(early_dates|seeing_regularly|exclusive|living_together|no_contact)$",
    )
    values_alignment_initial: float = Field(ge=1.0, le=5.0, default=3.5)
    interests_ambition_fit: float = Field(ge=1.0, le=5.0, default=3.5)


class DateEntryPayload(BaseModel):
    energy_score: float = Field(ge=1.0, le=5.0)
    consistency_score: float = Field(ge=1.0, le=5.0)
    safety_score: float = Field(ge=1.0, le=5.0)
    spark_score: float = Field(ge=1.0, le=5.0)
    reciprocity_score: float = Field(ge=1.0, le=5.0, default=3.0)
    values_score: float | None = Field(default=None, ge=1.0, le=5.0)
    note: str = Field(default="", max_length=5000)
    date_occurred_at: str | None = None
    date_number: int | None = Field(default=None, ge=1, le=500)


class OutcomePayload(BaseModel):
    outcome_status: str = Field(pattern="^(ended|committed|active)$")
    outcome_healthy: int | None = Field(default=None, ge=0, le=1)
    outcome_duration_days: float | None = Field(default=None, ge=1.0, le=3650.0)
    outcome_reason: str = Field(default="", max_length=250)


class NLPPreviewPayload(BaseModel):
    note: str = Field(default="", max_length=5000)
    person_nickname: str = Field(default="", max_length=100)


def _user_dict(user: User) -> dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "display_name": user.display_name,
        "is_demo": bool(user.is_demo),
        "opt_in_global_learning": bool(user.opt_in_global_learning),
        "discreet_mode": bool(user.discreet_mode),
        "created_at": user.created_at.isoformat() if user.created_at else "",
    }


def create_app(settings: Settings | None = None) -> Starlette:
    cfg = settings or get_settings()

    if not cfg.model_artifact_path.exists() or not cfg.metrics_path.exists():
        train_and_save(model_path=cfg.model_artifact_path, metrics_path=cfg.metrics_path)

    predictor = DateLensPredictor.from_artifact(cfg.model_artifact_path)
    metrics_data = json.loads(cfg.metrics_path.read_text(encoding="utf-8"))
    cipher = NoteCipher(cfg.encryption_key)
    engine = build_engine(cfg.database_url)
    Base.metadata.create_all(engine)
    ensure_schema_migrations(engine)
    SessionLocal = make_session_factory(engine)

    # Seed idempotent demo user on boot
    with SessionLocal() as db:
        seed_demo_data(db, cipher, predictor, reset=False)

    def _get_auth_user(request: Request, db) -> User | None:
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return None
        token = auth_header.split(" ", 1)[1].strip()
        payload = decode_access_token(token, cfg.secret_key)
        if not payload or "sub" not in payload:
            return None
        try:
            uid = int(payload["sub"])
        except ValueError:
            return None
        return db.get(User, uid)

    async def _parse_json(request: Request, model_cls: type[BaseModel]):
        try:
            body = await request.json()
        except Exception:
            return None, JSONResponse({"error": "Invalid JSON body"}, status_code=400)
        try:
            return model_cls.model_validate(body), None
        except ValidationError as exc:
            return None, JSONResponse(
                {"error": "Validation error", "details": exc.errors()},
                status_code=422,
            )

    # --- Endpoints ---
    async def health(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "app": "DateLens", "model_version": predictor.bundle.version})

    async def register(request: Request) -> JSONResponse:
        data, err = await _parse_json(request, RegisterPayload)
        if err:
            return err
        email_norm = data.email.strip().lower()
        if "@" not in email_norm:
            return JSONResponse({"error": "Please enter a valid email address."}, status_code=422)

        with SessionLocal() as db:
            existing = db.execute(select(User).where(User.email == email_norm)).scalar_one_or_none()
            if existing is not None:
                return JSONResponse({"error": "An account with this email already exists."}, status_code=409)
            user = User(
                email=email_norm,
                display_name=data.display_name.strip(),
                password_hash=hash_password(data.password),
                is_demo=False,
                opt_in_global_learning=bool(data.opt_in_global_learning),
                discreet_mode=False,
            )
            db.add(user)
            db.commit()
            db.refresh(user)
            token = create_access_token(user.id, user.email, cfg.secret_key, cfg.token_expire_hours)
            return JSONResponse({"token": token, "user": _user_dict(user)}, status_code=201)

    async def login(request: Request) -> JSONResponse:
        data, err = await _parse_json(request, LoginPayload)
        if err:
            return err
        email_norm = data.email.strip().lower()
        with SessionLocal() as db:
            user = db.execute(select(User).where(User.email == email_norm)).scalar_one_or_none()
            if user is None or not verify_password(data.password, user.password_hash):
                return JSONResponse({"error": "Invalid email or password."}, status_code=401)
            token = create_access_token(user.id, user.email, cfg.secret_key, cfg.token_expire_hours)
            return JSONResponse({"token": token, "user": _user_dict(user)})

    async def demo_login(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            user = seed_demo_data(db, cipher, predictor, reset=False)
            token = create_access_token(user.id, user.email, cfg.secret_key, cfg.token_expire_hours)
            return JSONResponse({"token": token, "user": _user_dict(user)})

    async def demo_reset(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            user = seed_demo_data(db, cipher, predictor, reset=True)
            token = create_access_token(user.id, user.email, cfg.secret_key, cfg.token_expire_hours)
            return JSONResponse({"token": token, "user": _user_dict(user), "reset": True})

    async def get_me(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            profile = load_personal_profile(db, user.id)
            histories, _ = collect_user_histories(db, user.id)
            blind_spots = generate_blind_spots(histories, profile)
            return JSONResponse(
                {
                    "user": _user_dict(user),
                    "model_weights": profile.to_dict(),
                    "blind_spots": blind_spots,
                }
            )

    async def update_settings(request: Request) -> JSONResponse:
        data, err = await _parse_json(request, SettingsPayload)
        if err:
            return err
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if data.opt_in_global_learning is not None:
                user.opt_in_global_learning = bool(data.opt_in_global_learning)
            if data.discreet_mode is not None:
                user.discreet_mode = bool(data.discreet_mode)
            if data.display_name is not None:
                user.display_name = data.display_name.strip()
            db.commit()
            db.refresh(user)
            return JSONResponse({"user": _user_dict(user)})

    async def delete_account(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            if user.email == DEMO_EMAIL:
                return JSONResponse(
                    {"error": "Use 'Reset Demo' instead of permanently deleting the shared demo user."},
                    status_code=400,
                )
            db.delete(user)
            db.commit()
            return JSONResponse({"deleted": True})

    async def onboarding_retrospective(request: Request) -> JSONResponse:
        data, err = await _parse_json(request, RetrospectiveBatchPayload)
        if err:
            return err
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)

            stage_date_map = {
                "talking_stage": 0,
                "one_date": 1,
                "two_dates": 2,
                "short_term": 4,
                "relationship": 10,
            }
            created = 0
            for item in data.items:
                reciprocity_ratio = max(0.0, min(1.0, (item.reciprocity_score - 1.0) / 4.0))
                tenure_weeks = max(0.15, item.duration_days / 7.0)
                if item.dates_count is not None:
                    actual_dates = int(item.dates_count)
                elif item.stage_reached == "relationship":
                    actual_dates = int(max(6, min(25, round(tenure_weeks * 0.8))))
                else:
                    actual_dates = stage_date_map.get(item.stage_reached, 1)

                ml_date_count = max(1.0, float(actual_dates))
                cat = item.ended_category.strip()
                note_reason = item.outcome_reason.strip()
                if cat and note_reason:
                    combined_reason = f"{cat} — {note_reason}"
                else:
                    combined_reason = cat or note_reason or "Past dating experience"

                friction_cats = {
                    "Ghosted / slow fade",
                    "Hot-and-cold",
                    "Red flags / boundary issue",
                    "One-sided effort",
                    "Wanted casual / different goals",
                }
                default_red_rate = 1.4 if cat in friction_cats else (0.2 if item.outcome_healthy else 1.1)

                retro_feats = clamp_features(
                    {
                        "mean_energy": item.mean_energy,
                        "mean_consistency": item.mean_consistency,
                        "mean_safety": item.mean_safety,
                        "mean_spark": item.mean_spark,
                        "values_alignment": item.values_alignment,
                        "consistency_slope": 0.2 if item.outcome_healthy else -0.35,
                        "safety_slope": 0.2 if item.outcome_healthy else -0.25,
                        "energy_volatility": 0.25 if item.outcome_healthy else 0.75,
                        "consistency_volatility": 0.25 if item.outcome_healthy else 0.85,
                        "green_flag_rate": item.green_flag_count / ml_date_count
                        if item.green_flag_count
                        else (1.2 if item.outcome_healthy else 0.3),
                        "red_flag_rate": item.red_flag_count / ml_date_count
                        if item.red_flag_count
                        else default_red_rate,
                        "safety_alert_count": 0.0,
                        "reciprocity_ratio": reciprocity_ratio,
                        "spark_vs_safety_gap": item.mean_spark - item.mean_safety,
                        "date_count": ml_date_count,
                        "tenure_weeks": tenure_weeks,
                    }
                )
                person = Person(
                    user_id=user.id,
                    nickname=item.nickname.strip(),
                    met_context=item.met_context.strip() or "Past experience",
                    relationship_stage=item.stage_reached,
                    values_alignment_initial=item.values_alignment,
                    is_retrospective=True,
                    outcome_status="committed" if cat == "Still together / worked out" else "ended",
                    outcome_healthy=item.outcome_healthy,
                    outcome_duration_days=item.duration_days,
                    outcome_reason=combined_reason,
                    retro_features_json=json.dumps({**retro_feats, "actual_dates_count": actual_dates}),
                )
                db.add(person)
                db.flush()
                maybe_record_anonymized_snapshot(
                    db=db,
                    user=user,
                    features=retro_feats,
                    healthy_fit=item.outcome_healthy,
                    duration_days=item.duration_days,
                    event_ended=1,
                    is_retrospective=True,
                )
                created += 1

            db.commit()
            profile, blind_spots = recompute_user_weights(db, user.id, predictor)
            return JSONResponse(
                {
                    "created_count": created,
                    "model_weights": profile.to_dict(),
                    "blind_spots": blind_spots,
                },
                status_code=201,
            )

    async def list_people(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            people = (
                db.execute(
                    select(Person)
                    .where(Person.user_id == user.id)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                    .order_by(Person.is_retrospective.asc(), Person.updated_at.desc())
                )
                .scalars()
                .all()
            )
            profile = load_personal_profile(db, user.id)
            histories, _ = collect_user_histories(db, user.id)
            blind_spots = generate_blind_spots(histories, profile)
            return JSONResponse(
                {
                    "people": [serialize_person_summary(p, predictor, profile) for p in people],
                    "model_weights": profile.to_dict(),
                    "blind_spots": blind_spots,
                }
            )

    async def create_person(request: Request) -> JSONResponse:
        data, err = await _parse_json(request, CreatePersonPayload)
        if err:
            return err
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            person = Person(
                user_id=user.id,
                nickname=data.nickname.strip(),
                met_context=data.met_context.strip() or "Through friends",
                relationship_stage=data.relationship_stage,
                values_alignment_initial=float(data.values_alignment_initial),
                interests_ambition_fit=float(data.interests_ambition_fit),
                is_retrospective=False,
                outcome_status="active",
            )
            db.add(person)
            db.commit()
            db.refresh(person)
            loaded = (
                db.execute(
                    select(Person)
                    .where(Person.id == person.id)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                )
                .scalar_one()
            )
            profile = load_personal_profile(db, user.id)
            return JSONResponse(
                {"person": serialize_person_detail(loaded, cipher, predictor, profile)},
                status_code=201,
            )

    async def get_person(request: Request) -> JSONResponse:
        pid = int(request.path_params["person_id"])
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            person = (
                db.execute(
                    select(Person)
                    .where(Person.id == pid, Person.user_id == user.id)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                )
                .scalar_one_or_none()
            )
            if person is None:
                return JSONResponse({"error": "Connection not found"}, status_code=404)
            profile = load_personal_profile(db, user.id)
            return JSONResponse({"person": serialize_person_detail(person, cipher, predictor, profile)})

    async def create_entry(request: Request) -> JSONResponse:
        pid = int(request.path_params["person_id"])
        data, err = await _parse_json(request, DateEntryPayload)
        if err:
            return err
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            person = (
                db.execute(
                    select(Person)
                    .where(Person.id == pid, Person.user_id == user.id)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                )
                .scalar_one_or_none()
            )
            if person is None:
                return JSONResponse({"error": "Connection not found"}, status_code=404)

            entry = add_date_entry(db, person, data.model_dump(), cipher)
            loaded = (
                db.execute(
                    select(Person)
                    .where(Person.id == pid)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                    .execution_options(populate_existing=True)
                )
                .scalar_one()
            )
            profile = load_personal_profile(db, user.id)
            return JSONResponse(
                {
                    "entry_id": entry.id,
                    "person": serialize_person_detail(loaded, cipher, predictor, profile),
                },
                status_code=201,
            )

    async def record_outcome(request: Request) -> JSONResponse:
        pid = int(request.path_params["person_id"])
        data, err = await _parse_json(request, OutcomePayload)
        if err:
            return err
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            person = (
                db.execute(
                    select(Person)
                    .where(Person.id == pid, Person.user_id == user.id)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                )
                .scalar_one_or_none()
            )
            if person is None:
                return JSONResponse({"error": "Connection not found"}, status_code=404)

            person.outcome_status = data.outcome_status
            person.outcome_healthy = data.outcome_healthy
            person.outcome_duration_days = data.outcome_duration_days
            person.outcome_reason = data.outcome_reason.strip()
            db.commit()

            snapshot_recorded = False
            if (
                data.outcome_status in ("ended", "committed")
                and data.outcome_healthy is not None
                and data.outcome_duration_days is not None
            ):
                feats = build_person_features(person)
                snapshot_recorded = maybe_record_anonymized_snapshot(
                    db=db,
                    user=user,
                    features=feats,
                    healthy_fit=int(data.outcome_healthy),
                    duration_days=float(data.outcome_duration_days),
                    event_ended=1 if data.outcome_status == "ended" else 0,
                    is_retrospective=bool(person.is_retrospective),
                )

            profile, blind_spots = recompute_user_weights(db, user.id, predictor)
            loaded = (
                db.execute(
                    select(Person)
                    .where(Person.id == pid)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                    .execution_options(populate_existing=True)
                )
                .scalar_one()
            )
            return JSONResponse(
                {
                    "person": serialize_person_detail(loaded, cipher, predictor, profile),
                    "model_weights": profile.to_dict(),
                    "blind_spots": blind_spots,
                    "anonymized_snapshot_recorded": snapshot_recorded,
                }
            )

    async def delete_person(request: Request) -> JSONResponse:
        pid = int(request.path_params["person_id"])
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            person = db.execute(
                select(Person).where(Person.id == pid, Person.user_id == user.id)
            ).scalar_one_or_none()
            if person is None:
                return JSONResponse({"error": "Connection not found"}, status_code=404)
            was_outcome = person.outcome_status in ("ended", "committed")
            db.delete(person)
            db.commit()
            if was_outcome:
                recompute_user_weights(db, user.id, predictor)
            return JSONResponse({"deleted": True, "person_id": pid})

    async def toggle_flag(request: Request) -> JSONResponse:
        fid = int(request.path_params["flag_id"])
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            flag = (
                db.execute(
                    select(ExtractedFlag)
                    .join(Person, ExtractedFlag.person_id == Person.id)
                    .where(ExtractedFlag.id == fid, Person.user_id == user.id)
                )
                .scalar_one_or_none()
            )
            if flag is None:
                return JSONResponse({"error": "Flag not found"}, status_code=404)
            flag.dismissed = not bool(flag.dismissed)
            db.commit()

            profile, _ = recompute_user_weights(db, user.id, predictor)
            person = (
                db.execute(
                    select(Person)
                    .where(Person.id == flag.person_id)
                    .options(selectinload(Person.entries), selectinload(Person.flags))
                    .execution_options(populate_existing=True)
                )
                .scalar_one()
            )
            return JSONResponse(
                {
                    "flag_id": flag.id,
                    "dismissed": bool(flag.dismissed),
                    "person": serialize_person_detail(person, cipher, predictor, profile),
                    "model_weights": profile.to_dict(),
                }
            )

    async def nlp_preview(request: Request) -> JSONResponse:
        data, err = await _parse_json(request, NLPPreviewPayload)
        if err:
            return err
        extractor = get_flag_extractor()
        aliases = [data.person_nickname] if data.person_nickname.strip() else None
        res = extractor.extract(data.note, person_aliases=aliases)
        return JSONResponse({"preview": res.to_dict()})

    async def insights_me(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            user = _get_auth_user(request, db)
            if user is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            profile = load_personal_profile(db, user.id)
            histories, dismissed_counts = collect_user_histories(db, user.id)
            blind_spots = generate_blind_spots(histories, profile)

            # 1) Healthy vs. Draining comparison across 4 core behavioral traits
            healthy_h = [h for h in histories if h.healthy_fit == 1]
            draining_h = [h for h in histories if h.healthy_fit == 0]
            compare_dims = [
                ("mean_safety", "Emotional Safety"),
                ("mean_consistency", "Reliability"),
                ("mean_energy", "Fun & Energy"),
                ("mean_spark", "Chemistry & Spark"),
            ]
            healthy_vs_draining = [
                {
                    "key": key,
                    "label": label,
                    "healthy_avg": round(
                        sum(float(h.features.get(key, 3.0)) for h in healthy_h) / len(healthy_h), 2
                    )
                    if healthy_h
                    else None,
                    "draining_avg": round(
                        sum(float(h.features.get(key, 3.0)) for h in draining_h) / len(draining_h), 2
                    )
                    if draining_h
                    else None,
                }
                for key, label in compare_dims
            ]

            # 2) Stage funnel breakdown
            stage_counts = {
                "Talking stage": 0,
                "1–2 dates": 0,
                "Short-term (3–5)": 0,
                "Relationship (6+)": 0,
            }
            for h in histories:
                st = (h.stage_reached or "").strip()
                if st == "talking_stage":
                    stage_counts["Talking stage"] += 1
                elif st in ("one_date", "two_dates"):
                    stage_counts["1–2 dates"] += 1
                elif st == "short_term":
                    stage_counts["Short-term (3–5)"] += 1
                elif st in ("relationship", "exclusive", "living_together"):
                    stage_counts["Relationship (6+)"] += 1
                else:
                    # Infer sensibly for older/demo records without explicit stage_reached
                    d_cnt = float(h.features.get("date_count", 1.0))
                    if h.duration_days >= 120 or d_cnt >= 8:
                        stage_counts["Relationship (6+)"] += 1
                    elif d_cnt >= 3:
                        stage_counts["Short-term (3–5)"] += 1
                    elif d_cnt >= 1:
                        stage_counts["1–2 dates"] += 1
                    else:
                        stage_counts["Talking stage"] += 1

            stage_breakdown = [{"label": k, "count": v} for k, v in stage_counts.items()]

            # 3) Top ending reasons
            reason_counts: dict[str, int] = {}
            for h in histories:
                raw_reason = (h.outcome_reason or "").strip()
                if not raw_reason:
                    continue
                tag = raw_reason
                for sep in (" — ", " – ", " - "):
                    if sep in tag:
                        parts = [p.strip() for p in tag.split(sep, 1)]
                        tag = parts[1] if parts[0].lower() in ("ended", "ended amicably") and parts[1] else parts[0]
                        break
                if len(tag) > 36:
                    tag = tag[:33].rstrip() + "…"
                reason_counts[tag] = reason_counts.get(tag, 0) + 1
            ending_reasons = [
                {"label": k, "count": v}
                for k, v in sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
            ]

            # 4) Personal Priorities from learned delta_w
            personal_priorities = []
            for spec, dw in zip(FEATURE_SPECS, profile.delta_w):
                if abs(float(dw)) >= 0.015:
                    personal_priorities.append(
                        {
                            "feature": spec.name,
                            "label": spec.label,
                            "weight_delta": round(float(dw), 3),
                            "abs_weight": round(abs(float(dw)), 3),
                            "direction": "strong_positive" if dw > 0 else "strong_dealbreaker",
                        }
                    )
            personal_priorities.sort(key=lambda item: -item["abs_weight"])
            personal_priorities = personal_priorities[:5]

            # 5) Most Common Green & Red Flags across active notes + retrospective ending notes
            user_people = (
                db.execute(
                    select(Person)
                    .where(Person.user_id == user.id)
                    .options(selectinload(Person.flags))
                )
                .scalars()
                .all()
            )
            flag_buckets: dict[tuple[str, str], dict[str, Any]] = {}
            green_total = 0
            red_total = 0
            safety_total = 0
            extractor = get_flag_extractor()

            for p in user_people:
                if p.flags:
                    for fl in p.flags:
                        if fl.dismissed:
                            continue
                        key = (fl.code, fl.tier)
                        bucket = flag_buckets.setdefault(
                            key,
                            {
                                "code": fl.code,
                                "label": fl.label,
                                "tier": fl.tier,
                                "count": 0,
                                "people_ids": set(),
                            },
                        )
                        bucket["count"] += 1
                        bucket["people_ids"].add(p.id)
                        if fl.tier == "green":
                            green_total += 1
                        elif fl.tier == "safety_alert":
                            safety_total += 1
                        else:
                            red_total += 1
                elif p.is_retrospective and (p.outcome_reason or "").strip():
                    extracted = extractor.extract(
                        p.outcome_reason,
                        person_aliases=[p.nickname] if p.nickname else None,
                    )
                    for fl in extracted.flags:
                        key = (fl.code, fl.tier)
                        bucket = flag_buckets.setdefault(
                            key,
                            {
                                "code": fl.code,
                                "label": fl.label,
                                "tier": fl.tier,
                                "count": 0,
                                "people_ids": set(),
                            },
                        )
                        bucket["count"] += 1
                        bucket["people_ids"].add(p.id)
                        if fl.tier == "green":
                            green_total += 1
                        elif fl.tier == "safety_alert":
                            safety_total += 1
                        else:
                            red_total += 1

            common_flags = [
                {
                    "code": b["code"],
                    "label": b["label"],
                    "tier": b["tier"],
                    "count": b["count"],
                    "people_count": len(b["people_ids"]),
                }
                for b in sorted(
                    flag_buckets.values(),
                    key=lambda item: (-item["count"], -len(item["people_ids"]), item["label"]),
                )[:6]
            ]

            return JSONResponse(
                {
                    "model_weights": profile.to_dict(),
                    "blind_spots": blind_spots,
                    "dismissed_flag_counts": dismissed_counts,
                    "pattern_analytics": {
                        "total_histories": len(histories),
                        "healthy_count": len(healthy_h),
                        "draining_count": len(draining_h),
                        "healthy_vs_draining": healthy_vs_draining,
                        "stage_breakdown": stage_breakdown,
                        "ending_reasons": ending_reasons,
                        "personal_priorities": personal_priorities,
                        "common_flags": common_flags,
                        "common_flags_summary": {
                            "green_total": green_total,
                            "red_total": red_total,
                            "safety_total": safety_total,
                        },
                    },
                    "history_records": [
                        {
                            "nickname": h.label_alias,
                            "healthy_fit": h.healthy_fit,
                            "duration_days": h.duration_days,
                            "is_retrospective": h.is_retrospective,
                            "outcome_reason": h.outcome_reason,
                            "stage_reached": h.stage_reached,
                            "sample_weight": 0.6 if h.is_retrospective else 1.0,
                        }
                        for h in histories
                    ],
                }
            )

    async def model_card(request: Request) -> JSONResponse:
        with SessionLocal() as db:
            opt_in_count = db.execute(
                select(func.count(AnonymizedFeatureSnapshot.id))
            ).scalar_one()
        return JSONResponse(
            {
                "metrics": metrics_data,
                "features": [
                    {
                        "name": s.name,
                        "label": s.label,
                        "description": s.description,
                        "range": [s.min_val, s.max_val],
                        "direction_hint": s.direction_hint,
                    }
                    for s in FEATURE_SPECS
                ],
                "quadrants": QUADRANTS,
                "flag_taxonomy": {
                    tier: [
                        {"code": d.code, "label": d.label, "description": d.description}
                        for d in FLAG_DEFINITIONS.values()
                        if d.tier == tier
                    ]
                    for tier in ("green", "red", "safety_alert")
                },
                "safety_resources": SAFETY_RESOURCES,
                "opt_in_anonymized_snapshots_count": int(opt_in_count),
                "privacy_architecture": [
                    "Nicknames only — zero real names, photos, or social handles required",
                    "Automatic local PII redaction (emails, phones, handles, addresses, aliases) prior to NLP",
                    "Fernet authenticated encryption at rest on every journal reflection note",
                    "Hard 3-date Signal Gate prevents premature verdicts from a single evening",
                    "Two-tier flag taxonomy separates compatibility friction from serious safety alerts",
                    "Strict decoupling: opt-in anonymized global learning snapshots store zero user IDs and zero text",
                ],
            }
        )

    class NoCacheStaticFiles(StaticFiles):
        async def get_response(self, path: str, scope):
            response = await super().get_response(path, scope)
            response.headers["Cache-Control"] = "no-cache, must-revalidate"
            return response

    async def serve_index(request: Request) -> FileResponse:
        return FileResponse(
            cfg.frontend_dir / "index.html",
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    async def serve_manifest(request: Request) -> FileResponse:
        return FileResponse(
            cfg.frontend_dir / "manifest.json",
            media_type="application/manifest+json",
            headers={"Cache-Control": "no-cache, must-revalidate"},
        )

    routes = [
        Route("/api/health", health, methods=["GET"]),
        Route("/api/auth/register", register, methods=["POST"]),
        Route("/api/auth/login", login, methods=["POST"]),
        Route("/api/auth/demo", demo_login, methods=["POST"]),
        Route("/api/auth/demo/reset", demo_reset, methods=["POST"]),
        Route("/api/me", get_me, methods=["GET"]),
        Route("/api/me/settings", update_settings, methods=["PATCH"]),
        Route("/api/me", delete_account, methods=["DELETE"]),
        Route("/api/onboarding/retrospective", onboarding_retrospective, methods=["POST"]),
        Route("/api/people", list_people, methods=["GET"]),
        Route("/api/people", create_person, methods=["POST"]),
        Route("/api/people/{person_id:int}", get_person, methods=["GET"]),
        Route("/api/people/{person_id:int}/entries", create_entry, methods=["POST"]),
        Route("/api/people/{person_id:int}/outcome", record_outcome, methods=["POST"]),
        Route("/api/people/{person_id:int}", delete_person, methods=["DELETE"]),
        Route("/api/flags/{flag_id:int}/toggle", toggle_flag, methods=["POST"]),
        Route("/api/nlp/preview", nlp_preview, methods=["POST"]),
        Route("/api/insights/me", insights_me, methods=["GET"]),
        Route("/api/model-card", model_card, methods=["GET"]),
        Route("/manifest.json", serve_manifest, methods=["GET"]),
        Route("/", serve_index, methods=["GET"]),
    ]

    if cfg.frontend_dir.exists():
        routes.append(Mount("/static", NoCacheStaticFiles(directory=str(cfg.frontend_dir)), name="static"))

    app = Starlette(routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.predictor = predictor
    app.state.cipher = cipher
    return app
