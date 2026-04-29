"""
Auth & encryption primitives.

Centralises:
  - bcrypt password hashing / verification
  - JWT token creation / decoding
  - Fernet symmetric encryption for stored Binance API keys

All secrets are read from environment variables (loaded via python-dotenv).
"""

import os
from datetime import datetime, timedelta, timezone
from functools import lru_cache

import bcrypt
from cryptography.fernet import Fernet, InvalidToken
from jose import JWTError, jwt

# ── Constants ────────────────────────────────────────────────────────────────

JWT_ALGORITHM            = "HS256"
ACCESS_TOKEN_EXPIRE_DAYS = 7

# bcrypt has a hard 72-byte input limit; reject anything longer instead of
# silently truncating, so two near-identical long passwords can't collide.
_BCRYPT_MAX_BYTES = 72


# ── Lazy secret loaders (raise loud, helpful errors if missing) ──────────────

@lru_cache(maxsize=1)
def _jwt_secret() -> str:
    secret = os.getenv("JWT_SECRET")
    if not secret:
        raise RuntimeError(
            "JWT_SECRET is missing in .env. "
            "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(32))\""
        )
    return secret


@lru_cache(maxsize=1)
def _fernet() -> Fernet:
    key = os.getenv("ENCRYPTION_KEY")
    if not key:
        raise RuntimeError(
            "ENCRYPTION_KEY is missing in .env. "
            "Generate one with: python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\""
        )
    return Fernet(key.encode() if isinstance(key, str) else key)


def validate_secrets_at_startup() -> None:
    """Force secrets to be loaded once at boot so a missing key fails fast,
    rather than at the first auth-protected request."""
    _jwt_secret()
    _fernet()


# ── Password hashing ─────────────────────────────────────────────────────────

class PasswordTooLong(ValueError):
    """Raised when a password would exceed bcrypt's 72-byte limit."""


def _to_bytes(password: str) -> bytes:
    """Encode + length-check; reject (don't truncate) anything bcrypt can't fit."""
    pw = password.encode("utf-8")
    if len(pw) > _BCRYPT_MAX_BYTES:
        raise PasswordTooLong(
            f"Password is too long ({len(pw)} bytes); max {_BCRYPT_MAX_BYTES} bytes."
        )
    return pw


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password with bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(_to_bytes(plain_password), salt).decode()


def verify_password(plain_password: str, hashed: str) -> bool:
    """Constant-time bcrypt verification."""
    try:
        return bcrypt.checkpw(_to_bytes(plain_password), hashed.encode())
    except Exception:
        return False


# ── JWT tokens ───────────────────────────────────────────────────────────────

def create_access_token(user_id: int, email: str, is_admin: bool = False,
                        expires_days: int = ACCESS_TOKEN_EXPIRE_DAYS) -> str:
    """Sign a JWT containing user_id, email, is_admin, and an expiry claim."""
    expire = datetime.now(timezone.utc) + timedelta(days=expires_days)
    payload = {
        "sub":       str(user_id),
        "email":     email,
        "is_admin":  bool(is_admin),
        "exp":       int(expire.timestamp()),
        "iat":       int(datetime.now(timezone.utc).timestamp()),
    }
    return jwt.encode(payload, _jwt_secret(), algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict | None:
    """Verify and decode a JWT. Returns the payload, or None on failure."""
    try:
        return jwt.decode(token, _jwt_secret(), algorithms=[JWT_ALGORITHM])
    except JWTError:
        return None


# ── Fernet encryption (for Binance keys at rest) ─────────────────────────────

def encrypt_secret(plaintext: str) -> str:
    """Encrypt a string with Fernet → return URL-safe base64 ciphertext."""
    return _fernet().encrypt(plaintext.encode()).decode()


def decrypt_secret(ciphertext: str) -> str:
    """Decrypt a Fernet ciphertext string. Raises ValueError if invalid."""
    try:
        return _fernet().decrypt(ciphertext.encode()).decode()
    except InvalidToken as e:
        raise ValueError("Could not decrypt — wrong ENCRYPTION_KEY or corrupted data.") from e
