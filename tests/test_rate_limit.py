"""
Tests for the per-user rate limiter on /api/run.

Each pipeline run fires 4-5 LLM calls (one per signal agent + Meta-Manager
on retune cycles). A spammed click could drain the API budget in seconds, so the
limiter caps each user at N runs per rolling minute. These tests verify:

  - First N requests are allowed
  - The (N+1)th request is rejected with a sensible retry_after
  - Per-user isolation: user A's quota doesn't bleed into user B
  - The window slides — old timestamps stop counting after it expires
"""

import os
import time
import tempfile
from pathlib import Path

import pytest


# Test secrets so import-time auth code doesn't blow up
os.environ.setdefault("JWT_SECRET",     "test-jwt-secret-12345678901234567890")
os.environ.setdefault("ENCRYPTION_KEY", "Wcj9vZsmRmJsa6PhfXjKQF6E9V2rMqGyRkBwMZnB-JI=")


@pytest.fixture
def fresh_limiter(monkeypatch):
    """Reset the run-history dict and the per-user analysis stash for each test."""
    import api
    monkeypatch.setattr(api, "_run_history",   {})
    monkeypatch.setattr(api, "_last_analysis", {})
    return api


# ── Direct tests against _check_run_rate_limit ──────────────────────────────

def test_first_n_runs_are_allowed(fresh_limiter):
    api = fresh_limiter
    user_id = 1
    for i in range(api._RATE_LIMIT_RUNS):
        allowed, retry = api._check_run_rate_limit(user_id)
        assert allowed, f"run {i+1} should be allowed"
        assert retry == 0


def test_n_plus_one_run_is_rejected(fresh_limiter):
    api = fresh_limiter
    user_id = 1
    for _ in range(api._RATE_LIMIT_RUNS):
        api._check_run_rate_limit(user_id)
    allowed, retry = api._check_run_rate_limit(user_id)
    assert not allowed
    # Retry hint should be > 0 and ≤ window length
    assert 0 < retry <= api._RATE_LIMIT_WINDOW_SECONDS + 1


def test_each_user_has_their_own_quota(fresh_limiter):
    """User A's burst should not affect user B."""
    api = fresh_limiter
    a, b = 10, 11
    # Burn user A's quota
    for _ in range(api._RATE_LIMIT_RUNS):
        api._check_run_rate_limit(a)
    a_blocked, _ = api._check_run_rate_limit(a)
    assert not a_blocked

    # User B is still fresh
    b_allowed, _ = api._check_run_rate_limit(b)
    assert b_allowed


def test_window_slides_so_old_timestamps_drop_off(fresh_limiter):
    """After the window expires, old runs stop counting."""
    api = fresh_limiter
    user_id = 1

    # Simulate runs from 2 windows ago by directly stuffing the history
    long_ago = time.time() - api._RATE_LIMIT_WINDOW_SECONDS - 5
    api._run_history[user_id] = [long_ago] * api._RATE_LIMIT_RUNS

    # Current request should be allowed — all stored timestamps are stale
    allowed, retry = api._check_run_rate_limit(user_id)
    assert allowed, "stale timestamps should be pruned"
    assert retry == 0


def test_pruning_keeps_recent_within_window(fresh_limiter):
    """Mix old + recent timestamps; only recent ones should count toward the cap."""
    api = fresh_limiter
    user_id = 1

    now = time.time()
    api._run_history[user_id] = [
        now - api._RATE_LIMIT_WINDOW_SECONDS - 30,   # stale
        now - api._RATE_LIMIT_WINDOW_SECONDS - 10,   # stale
        now - 5,                                     # in window
        now - 1,                                     # in window
    ]
    # 2 in-window + this one = 3, still below the default limit of 5
    allowed, _ = api._check_run_rate_limit(user_id)
    assert allowed


def test_retry_after_shrinks_as_oldest_timestamp_ages(fresh_limiter):
    """When the cap is hit, retry_after should reflect when the oldest
    timestamp will fall out of the window."""
    api = fresh_limiter
    user_id = 1

    # Place the cap-th timestamp just barely inside the window — it should
    # roll off in about 1-2 seconds.
    now = time.time()
    almost_out = now - api._RATE_LIMIT_WINDOW_SECONDS + 2
    api._run_history[user_id] = (
        [almost_out] + [now - 1] * (api._RATE_LIMIT_RUNS - 1)
    )
    allowed, retry = api._check_run_rate_limit(user_id)
    assert not allowed
    assert retry <= 4   # ~2s plus the +1 buffer the helper adds


# ── End-to-end through /api/run ─────────────────────────────────────────────

def _token(user_id, email):
    from auth.security import create_access_token
    return create_access_token(user_id, email, is_admin=False)


@pytest.fixture
def real_user(monkeypatch):
    """A real user in an isolated DB so /api/run accepts the token."""
    tmp_db = Path(tempfile.mkdtemp()) / "trading.db"
    import memory.trading_memory as mem
    monkeypatch.setattr(mem, "_DB_PATH", tmp_db)
    # Reset the once-only schema-init guard so the fresh tmp DB gets schema.
    monkeypatch.setattr(mem, "_INITIALIZED", False)
    mem._get_conn().close()

    from auth.security import hash_password
    user_id = mem.create_user(email="rl@example.com", hashed_password=hash_password("pw"))

    import api
    monkeypatch.setattr(api, "_run_history",   {})
    monkeypatch.setattr(api, "_last_analysis", {})

    return user_id


def test_run_endpoint_emits_rate_limited_when_capped(real_user, monkeypatch):
    """When the cap is hit, the SSE stream is just a single rate_limited event."""
    from fastapi.testclient import TestClient
    from api import app
    import api as api_mod

    user_id = real_user
    # Pre-fill the history with the maximum allowed runs
    now = time.time()
    api_mod._run_history[user_id] = [now] * api_mod._RATE_LIMIT_RUNS

    client = TestClient(app)
    # /api/run takes a one-time SSE ticket (the JWT can't be sent over
    # EventSource). Mint a ticket directly so we exercise the rate-limit path.
    ticket = api_mod._mint_sse_ticket(user_id)
    r      = client.get(f"/api/run?mode=analyze&ticket={ticket}")

    body = r.text
    assert "rate_limited" in body
    assert "retry_after" in body
    # No agent events should fire — the limiter short-circuits before generation.
    assert "agent_start" not in body
