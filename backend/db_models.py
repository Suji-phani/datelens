"""SQLAlchemy ORM models enforcing encrypted notes and decoupled opt-in anonymized snapshots."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    opt_in_global_learning: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    discreet_mode: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    people: Mapped[list["Person"]] = relationship(
        "Person", back_populates="user", cascade="all, delete-orphan"
    )
    model_weights: Mapped["UserModelWeights | None"] = relationship(
        "UserModelWeights",
        back_populates="user",
        cascade="all, delete-orphan",
        uselist=False,
    )


class Person(Base):
    __tablename__ = "people"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    nickname: Mapped[str] = mapped_column(String(100), nullable=False)
    met_context: Mapped[str] = mapped_column(String(120), default="Through friends", nullable=False)
    relationship_stage: Mapped[str] = mapped_column(String(40), default="early_dates", nullable=False)
    values_alignment_initial: Mapped[float] = mapped_column(Float, default=3.0, nullable=False)
    interests_ambition_fit: Mapped[float] = mapped_column(Float, default=3.5, nullable=False)
    is_retrospective: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    outcome_status: Mapped[str] = mapped_column(
        String(32), default="active", nullable=False
    )  # active | ended | committed
    outcome_healthy: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 0 or 1
    outcome_duration_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    outcome_reason: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    retro_features_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="people")
    entries: Mapped[list["DateEntry"]] = relationship(
        "DateEntry",
        back_populates="person",
        cascade="all, delete-orphan",
        order_by="DateEntry.date_number.asc()",
    )
    flags: Mapped[list["ExtractedFlag"]] = relationship(
        "ExtractedFlag",
        back_populates="person",
        cascade="all, delete-orphan",
        order_by="ExtractedFlag.id.desc()",
    )


class DateEntry(Base):
    __tablename__ = "date_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("people.id", ondelete="CASCADE"), nullable=False, index=True
    )
    date_number: Mapped[int] = mapped_column(Integer, nullable=False)
    date_occurred_at: Mapped[str] = mapped_column(String(40), nullable=False)
    energy_score: Mapped[float] = mapped_column(Float, nullable=False)
    consistency_score: Mapped[float] = mapped_column(Float, nullable=False)
    safety_score: Mapped[float] = mapped_column(Float, nullable=False)
    spark_score: Mapped[float] = mapped_column(Float, nullable=False)
    reciprocity_score: Mapped[float] = mapped_column(Float, default=3.0, nullable=False)
    values_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    encrypted_note: Mapped[str] = mapped_column(Text, default="", nullable=False)
    redaction_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    redaction_types_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    reflection_prompts_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    person: Mapped["Person"] = relationship("Person", back_populates="entries")
    flags: Mapped[list["ExtractedFlag"]] = relationship(
        "ExtractedFlag", back_populates="entry", cascade="all, delete-orphan"
    )


class ExtractedFlag(Base):
    __tablename__ = "extracted_flags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    person_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("people.id", ondelete="CASCADE"), nullable=False, index=True
    )
    entry_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("date_entries.id", ondelete="CASCADE"), nullable=True
    )
    code: Mapped[str] = mapped_column(String(64), nullable=False)
    tier: Mapped[str] = mapped_column(String(24), nullable=False)  # green | red | safety_alert
    label: Mapped[str] = mapped_column(String(140), nullable=False)
    confidence: Mapped[float] = mapped_column(Float, default=0.75, nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, default="", nullable=False)
    dismissed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)

    person: Mapped["Person"] = relationship("Person", back_populates="flags")
    entry: Mapped["DateEntry | None"] = relationship("DateEntry", back_populates="flags")


class UserModelWeights(Base):
    __tablename__ = "user_model_weights"

    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    weights_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    user: Mapped["User"] = relationship("User", back_populates="model_weights")


class AnonymizedFeatureSnapshot(Base):
    """Strictly decoupled opt-in numeric feature records: zero user_id, person_id, or text."""

    __tablename__ = "anonymized_feature_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    features_json: Mapped[str] = mapped_column(Text, nullable=False)
    healthy_fit: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_days: Mapped[float] = mapped_column(Float, nullable=False)
    event_ended: Mapped[int] = mapped_column(Integer, nullable=False)
    is_retrospective: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
