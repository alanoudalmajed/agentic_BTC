"""
FastAPI dependency helpers for protected endpoints.

Usage:
    from auth.dependencies import CurrentUser, AdminUser

    @router.get("/me")
    def me(user: CurrentUser):
        return user

    @router.post("/admin/kill-switch")
    def kill_switch(user: AdminUser):
        ...
"""

from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from auth.security import decode_access_token
from memory.trading_memory import get_user_by_id

# `auto_error=False` so we can raise our own 401 with a friendlier message.
_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> dict:
    """
    Decode the Bearer JWT, load the user from DB, and return the row.
    Raises 401 if missing / invalid / expired / unknown user.
    """
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_access_token(creds.credentials)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        user_id = int(payload.get("sub", 0))
    except (TypeError, ValueError):
        user_id = 0

    user = get_user_by_id(user_id) if user_id else None
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User no longer exists.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return user


def get_admin_user(user: dict = Depends(get_current_user)) -> dict:
    """Require an authenticated user with `is_admin = 1`."""
    if not user.get("is_admin"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required.",
        )
    return user


# Type aliases for cleaner endpoint signatures
CurrentUser = Annotated[dict, Depends(get_current_user)]
AdminUser   = Annotated[dict, Depends(get_admin_user)]
