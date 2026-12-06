"""Application configuration with environment overrides and persistent local-dev encryption keys."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from cryptography.fernet import Fernet

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    database_url: str
    secret_key: str
    encryption_key: str
    model_artifact_path: Path
    metrics_path: Path
    frontend_dir: Path
    token_expire_hours: int = 72


def _load_or_create_local_keys(keys_file: Path) -> tuple[str, str]:
    if keys_file.exists():
        try:
            data = json.loads(keys_file.read_text(encoding="utf-8"))
            if data.get("secret_key") and data.get("encryption_key"):
                return str(data["secret_key"]), str(data["encryption_key"])
        except Exception:
            pass
    secret_key = secrets.token_urlsafe(48)
    encryption_key = Fernet.generate_key().decode("ascii")
    keys_file.write_text(
        json.dumps({"secret_key": secret_key, "encryption_key": encryption_key}, indent=2),
        encoding="utf-8",
    )
    return secret_key, encryption_key


def get_settings() -> Settings:
    keys_file = Path(
        os.environ.get("DATELENS_KEYS_FILE", str(PROJECT_ROOT / ".datelens_keys.local"))
    )
    env_secret = os.environ.get("DATELENS_SECRET_KEY")
    env_enc = os.environ.get("DATELENS_ENCRYPTION_KEY")
    if env_secret and env_enc:
        secret_key, encryption_key = env_secret, env_enc
    else:
        local_secret, local_enc = _load_or_create_local_keys(keys_file)
        secret_key = env_secret or local_secret
        encryption_key = env_enc or local_enc

    db_url = os.environ.get(
        "DATABASE_URL",
        f"sqlite:///{PROJECT_ROOT / 'datelens.db'}",
    )
    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+psycopg://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+psycopg://", 1)

    model_path = Path(
        os.environ.get(
            "DATELENS_MODEL_PATH",
            str(PROJECT_ROOT / "ml" / "artifacts" / "datelens_models.pkl"),
        )
    )
    metrics_path = Path(
        os.environ.get(
            "DATELENS_METRICS_PATH",
            str(PROJECT_ROOT / "ml" / "artifacts" / "metrics.json"),
        )
    )
    return Settings(
        database_url=db_url,
        secret_key=secret_key,
        encryption_key=encryption_key,
        model_artifact_path=model_path,
        metrics_path=metrics_path,
        frontend_dir=PROJECT_ROOT / "frontend",
    )
