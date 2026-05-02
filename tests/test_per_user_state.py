"""
Backend tests for per-user analysis state.

The bug we're guarding against: two users share `_last_analysis`. User A
runs an analysis showing BUY, then User B runs one showing SELL. Without
isolation, when A clicks Confirm they'd actually fire B's SELL.
"""

import os
import time
import tempfile
from pathlib import Path

import pytest


# Fixed test secrets so import-time auth code doesn't blow up.
os.environ.setdefault("JWT_SECRET",     "test-jwt-secret-12345678901234567890")
os.environ.setdefault("ENCRYPTION_KEY", "Wcj9vZsmRmJsa6PhfXjKQF6E9V2rMqGyRkBwMZnB-JI=")


@pytest.fixture
def two_users(monkeypatch):
    """Spin up two real users in an isolated DB and return their ids."""
    tmp_db = Path(tempfile.mkdtemp()) / "trading.db"

    import memory.trading_memory as mem
    monkeypatch.setattr(mem, "_DB_PATH", tmp_db)
    # Reset the once-only schema-init guard so the fresh tmp DB gets schema.
    monkeypatch.setattr(mem, "_INITIALIZED", False)
    mem._get_conn().close()

    from auth.security import hash_password
    a = mem.create_user(email="a@example.com", hashed_password=hash_password("pw"))
    b = mem.create_user(email="b@example.com", hashed_password=hash_password("pw"))

    # Reset the per-user analysis store so previous tests don't leak in.
    import api
    monkeypatch.setattr(api, "_last_analysis", {})

    return a, b, mem


# ── Direct tests against the helpers ────────────────────────────────────────

def test_each_user_gets_their_own_slot(two_users):
    a, b, _ = two_users
    import api

    api._store_analysis(a, {"action": "BUY",  "user_marker": "A"})
    api._store_analysis(b, {"action": "SELL", "user_marker": "B"})

    # _take_analysis returns (state, ts) so callers can replay if a second
    # confirm-trade attempt arrives within the TTL window.
    state_a, _ts_a = api._take_analysis(a)
    state_b, _ts_b = api._take_analysis(b)

    assert state_a == {"action": "BUY",  "user_marker": "A"}
    assert state_b == {"action": "SELL", "user_marker": "B"}


def test_take_consumes_the_slot(two_users):
    a, _, _ = two_users
    import api
    api._store_analysis(a, {"action": "BUY"})
    assert api._take_analysis(a) is not None
    # Second take with no new write returns nothing — prevents replay.
    assert api._take_analysis(a) is None


def test_user_b_cannot_take_user_a_state(two_users):
    a, b, _ = two_users
    import api
    api._store_analysis(a, {"action": "BUY", "user_marker": "A"})
    # B has nothing of their own
    assert api._take_analysis(b) is None
    # …and A's state is still safely tucked away
    state_a, _ts_a = api._take_analysis(a)
    assert state_a == {"action": "BUY", "user_marker": "A"}


def test_stale_state_is_evicted(two_users):
    a, _, _ = two_users
    import api
    api._store_analysis(a, {"action": "BUY"})

    # Backdate the entry past the TTL.
    api._last_analysis[a]["ts"] -= api._LAST_ANALYSIS_TTL_SECONDS + 1
    assert api._take_analysis(a) is None


def test_evict_stale_does_not_drop_fresh(two_users):
    a, b, _ = two_users
    import api
    api._store_analysis(a, {"action": "BUY"})
    api._store_analysis(b, {"action": "SELL"})

    # Make A's entry stale, leave B's fresh.
    api._last_analysis[a]["ts"] -= api._LAST_ANALYSIS_TTL_SECONDS + 1
    api._evict_stale_analyses()

    assert a not in api._last_analysis
    assert b in api._last_analysis


# ── End-to-end via /api/run + /api/confirm_trade ────────────────────────────

def _token(user_id, email):
    from auth.security import create_access_token
    return create_access_token(user_id, email, is_admin=False)


def test_run_endpoint_rejects_missing_token():
    from fastapi.testclient import TestClient
    from api import app
    client = TestClient(app)
    r = client.get("/api/run?mode=analyze")
    body = r.text
    # The stream emits a single auth_error event then closes.
    assert "auth_error" in body
    assert '"complete"' in body


def test_confirm_trade_without_analysis_returns_error(two_users):
    from fastapi.testclient import TestClient
    from api import app
    a, _, _ = two_users
    client = TestClient(app)
    r = client.post(
        "/api/confirm_trade",
        headers={"Authorization": f"Bearer {_token(a, 'a@example.com')}"},
    )
    body = r.json()
    assert "No analysis available" in body.get("error", "")


def test_user_b_cannot_confirm_user_a_analysis(two_users):
    """The whole point of this fix: A's stash is invisible to B."""
    from fastapi.testclient import TestClient
    from api import app
    a, b, _ = two_users
    import api as api_mod

    # Pretend A just finished /api/run by stashing state directly.
    api_mod._store_analysis(a, {
        "market_signal": "bullish", "market_confidence": 0.6,
        "news_signal": "bullish", "news_confidence": 0.6,
        "economic_signal": "bullish", "economic_confidence": 0.6,
        "onchain_signal": "bullish", "onchain_confidence": 0.6,
        "btc_price_at_decision": 60000.0,
        "agent_weights": {"market": 0.25, "news": 0.25, "economic": 0.25, "onchain": 0.25},
        "position_size": {"buy_pct": 0.1, "sell_pct": 0.9},
    })

    client = TestClient(app)
    # B tries to confirm — must fail because B has nothing stashed.
    r = client.post(
        "/api/confirm_trade",
        headers={"Authorization": f"Bearer {_token(b, 'b@example.com')}"},
    )
    body = r.json()
    assert "No analysis available" in body.get("error", "")

    # And A's stash is still there, untouched.
    assert a in api_mod._last_analysis
