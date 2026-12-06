"""SQLAlchemy 2.0 database engine and session helpers."""

from __future__ import annotations

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


def ensure_schema_migrations(engine: Engine) -> None:
    """Safely add newly introduced columns to existing databases without data loss."""
    inspector = inspect(engine)
    if "people" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("people")}
    with engine.begin() as conn:
        if "relationship_stage" not in existing:
            conn.execute(
                text(
                    "ALTER TABLE people ADD COLUMN relationship_stage VARCHAR(40) NOT NULL DEFAULT 'early_dates'"
                )
            )
        if "interests_ambition_fit" not in existing:
            conn.execute(
                text(
                    "ALTER TABLE people ADD COLUMN interests_ambition_fit FLOAT NOT NULL DEFAULT 3.5"
                )
            )


def build_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
