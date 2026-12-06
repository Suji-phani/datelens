"""Authentication hashing, JWT session tokens, and Fernet encryption for private journal notes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt
from cryptography.fernet import Fernet, InvalidToken


def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=10)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("ascii")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("ascii"))
    except Exception:
        return False


def create_access_token(
    user_id: int,
    email: str,
    secret_key: str,
    expires_hours: int = 72,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=expires_hours)).timestamp()),
    }
    return str(jwt.encode(payload, secret_key, algorithm="HS256"))


def decode_access_token(token: str, secret_key: str) -> dict[str, Any] | None:
    try:
        data = jwt.decode(token, secret_key, algorithms=["HS256"])
        return dict(data)
    except Exception:
        return None


class NoteCipher:
    """Symmetric authenticated encryption (Fernet AES-128-CBC + HMAC-SHA256) for journal prose."""

    def __init__(self, key: str) -> None:
        self._fernet = Fernet(key.encode("ascii"))

    def encrypt(self, plaintext: str) -> str:
        if not plaintext:
            return ""
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, ciphertext: str) -> str:
        if not ciphertext:
            return ""
        try:
            return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except InvalidToken:
            return ""
