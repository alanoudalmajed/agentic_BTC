"""
Auth endpoints — register, login, me, logout.

All responses return a JSON body with `access_token` (JWT) on success.
JWT is stateless: logout is a no-op on the server (the frontend simply
discards the token).
"""

import sqlite3

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, EmailStr, Field

from auth.security import (
    hash_password, verify_password, PasswordTooLong,
    create_access_token, ACCESS_TOKEN_EXPIRE_DAYS,
)
from auth.dependencies import CurrentUser
from memory.trading_memory import (
    create_user, get_user_by_email, get_user_by_id,
)

router = APIRouter(prefix="/auth", tags=["auth"])


# ── Request / response models ────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email:     EmailStr
    password:  str       = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=100)


class LoginRequest(BaseModel):
    email:    EmailStr
    password: str


class UserPublic(BaseModel):
    id:               int
    email:            str
    full_name:        str | None
    is_admin:         bool
    has_binance_keys: bool


class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_days: int = ACCESS_TOKEN_EXPIRE_DAYS
    user:         UserPublic


def _to_public(user: dict) -> UserPublic:
    return UserPublic(
        id               = user["id"],
        email            = user["email"],
        full_name        = user.get("full_name"),
        is_admin         = bool(user.get("is_admin")),
        has_binance_keys = bool(user.get("binance_api_key")),
    )


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest):
    """Create a new email+password account and return an access token."""
    if get_user_by_email(req.email):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    try:
        user_id = create_user(
            email           = req.email,
            hashed_password = hash_password(req.password),
            full_name       = req.full_name,
        )
    except PasswordTooLong as e:
        raise HTTPException(status_code=400, detail=str(e))
    except sqlite3.IntegrityError:
        # Race condition: another request inserted between our check and insert.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = get_user_by_id(user_id)
    token = create_access_token(
        user_id  = user["id"],
        email    = user["email"],
        is_admin = bool(user["is_admin"]),
    )
    return TokenResponse(access_token=token, user=_to_public(user))


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest):
    """Verify credentials and return an access token."""
    user = get_user_by_email(req.email)
    if not user or not user.get("hashed_password"):
        # Same error for missing user vs. Google-only account, to avoid leaking which.
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    if not verify_password(req.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )

    token = create_access_token(
        user_id  = user["id"],
        email    = user["email"],
        is_admin = bool(user["is_admin"]),
    )
    return TokenResponse(access_token=token, user=_to_public(user))


@router.get("/me", response_model=UserPublic)
def me(user: CurrentUser):
    """Return the authenticated user's profile."""
    return _to_public(user)


@router.post("/logout")
def logout(user: CurrentUser):
    """
    Stateless logout — the frontend discards the JWT. We just confirm
    the request had a valid token (so callers know they were authenticated).
    """
    return {"message": "logged out", "email": user["email"]}
