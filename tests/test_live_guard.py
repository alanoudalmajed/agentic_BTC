"""
Backend tests for the Live-trading safety guard on /api/settings/binance.

The guard enforces typed-LIVE confirmation whenever a user tries to switch
their Binance credentials out of testnet mode — this is the single most
dangerous user action in the app.
"""

import os
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


# These secrets only need to exist for the test process; they're never
# written to .env or used outside this module.
os.environ.setdefault("JWT_SECRET",     "test-jwt-secret-12345678901234567890")
os.environ.setdefault("ENCRYPTION_KEY", "Wcj9vZsmRmJsa6PhfXjKQF6E9V2rMqGyRkBwMZnB-JI=")


@pytest.fixture
def isolated_app(monkeypatch):
    """
    Spin up a fresh app pointed at a per-test SQLite file. Returns
    (client, jwt) ready to use against /api/settings/binance.

    We swap _DB_PATH inside trading_memory before any code under test runs,
    so each test starts with an empty users table (no UNIQUE collisions).
    """
    tmp_dir = tempfile.mkdtemp()
    tmp_db  = Path(tmp_dir) / "trading.db"

    import memory.trading_memory as mem
    monkeypatch.setattr(mem, "_DB_PATH", tmp_db)
    # Reset the once-only schema-init guard so the fresh tmp DB actually
    # gets the schema. Without this, an earlier test (or app import) would
    # have set _INITIALIZED=True against the real DB, and _get_conn here
    # would skip _initialize_schema → "no such table: users".
    monkeypatch.setattr(mem, "_INITIALIZED", False)

    # Force schema creation in the new DB.
    conn = mem._get_conn(); conn.close()

    from auth.security import create_access_token, hash_password
    from api import app

    user_id = mem.create_user(
        email           = "tester@example.com",
        hashed_password = hash_password("pw"),
    )
    token = create_access_token(user_id, "tester@example.com", is_admin=False)

    client = TestClient(app)
    yield client, token


def _post_binance(client, token, **payload):
    return client.post(
        "/api/settings/binance",
        headers = {"Authorization": f"Bearer {token}"},
        json    = payload,
    )


# ── Live-mode guard ─────────────────────────────────────────────────────────

def test_save_testnet_keys_no_confirm_required(isolated_app):
    client, token = isolated_app
    r = _post_binance(client, token,
                      api_key="abc123key", api_secret="xyz456secret", use_testnet=True)
    assert r.status_code == 200
    body = r.json()
    assert body.get("ok") is True
    assert body.get("use_testnet") is True


def test_switch_to_live_without_confirmation_is_rejected(isolated_app):
    client, token = isolated_app
    r = _post_binance(client, token,
                      api_key="abc123key", api_secret="xyz456secret", use_testnet=False)
    body = r.json()
    assert body.get("needs_live_confirmation") is True
    # Pass B added a standard `ok: false` to error responses; previous shape
    # had no `ok` field at all.
    assert body.get("ok") is False
    assert body.get("error_code") == "needs_live_confirmation"
    assert "LIVE" in body.get("error", "")


def test_switch_to_live_with_wrong_confirmation_is_rejected(isolated_app):
    client, token = isolated_app
    for bad in ("live", "Live", "yes", "confirm", "LIVE!", " LIVE "):
        r = _post_binance(client, token,
                          api_key="k", api_secret="s",
                          use_testnet=False, confirm_live=bad)
        body = r.json()
        assert body.get("needs_live_confirmation") is True, f"value {bad!r} should be rejected"


def test_switch_to_live_with_correct_confirmation_succeeds(isolated_app):
    client, token = isolated_app
    r = _post_binance(client, token,
                      api_key="abc123key", api_secret="xyz456secret",
                      use_testnet=False, confirm_live="LIVE")
    body = r.json()
    assert body.get("ok") is True
    assert body.get("use_testnet") is False


def test_switching_back_to_testnet_does_not_need_confirmation(isolated_app):
    client, token = isolated_app
    # Get to live first.
    r = _post_binance(client, token,
                      api_key="k", api_secret="s",
                      use_testnet=False, confirm_live="LIVE")
    assert r.json().get("ok") is True

    # Now flip back to testnet — should NOT require confirm_live.
    r = _post_binance(client, token, use_testnet=True)
    assert r.json().get("ok") is True
    assert r.json().get("use_testnet") is True


def test_already_live_keeping_live_does_not_need_confirmation(isolated_app):
    """If user is already live, just updating other fields shouldn't re-prompt."""
    client, token = isolated_app
    _post_binance(client, token,
                  api_key="k1", api_secret="s1",
                  use_testnet=False, confirm_live="LIVE")
    r = _post_binance(client, token,
                      api_key="k2", api_secret="s2", use_testnet=False)
    assert r.json().get("ok") is True


def test_unauthenticated_request_is_rejected(isolated_app):
    client, _ = isolated_app
    r = client.post("/api/settings/binance", json={"use_testnet": False})
    assert r.status_code == 401
