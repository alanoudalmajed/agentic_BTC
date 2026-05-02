"""
Backend tests for the backtest persistence layer.

Guards three contracts:
  1. Round-trip: every helper persists what it claims to (no silent drops).
  2. User isolation: user A cannot read user B's runs/trades — same rule
     `load_history` enforces, since the Backtest UI is per-user.
  3. CASCADE: deleting a user wipes their runs / trades / metrics so
     orphaned rows can never accumulate.
"""

import os
import json
import tempfile
from pathlib import Path

import pytest


# Match the fixed test secrets from test_per_user_state.py so import-time
# auth code doesn't blow up when modules transitively pull in `auth.security`.
os.environ.setdefault("JWT_SECRET",     "test-jwt-secret-12345678901234567890")
os.environ.setdefault("ENCRYPTION_KEY", "Wcj9vZsmRmJsa6PhfXjKQF6E9V2rMqGyRkBwMZnB-JI=")


@pytest.fixture
def fresh_db(monkeypatch):
    """Spin up a clean SQLite DB + two users, return (mem_module, a_id, b_id)."""
    tmp_db = Path(tempfile.mkdtemp()) / "trading.db"

    import memory.trading_memory as mem
    monkeypatch.setattr(mem, "_DB_PATH", tmp_db)
    monkeypatch.setattr(mem, "_INITIALIZED", False)
    mem._get_conn().close()

    from auth.security import hash_password
    a = mem.create_user(email="a@example.com", hashed_password=hash_password("pw"))
    b = mem.create_user(email="b@example.com", hashed_password=hash_password("pw"))
    return mem, a, b


def _sample_config() -> dict:
    return {
        "start": "2025-01-01",
        "end":   "2025-12-31",
        "agents": ["market", "economic", "onchain"],
        "fees_bps":     10,
        "slippage_bps": 0,
        "position_pct": 0.20,
        "surrogates_used": ["market", "economic", "onchain"],
        "news_disabled": True,
    }


# ── 1. Round-trip ────────────────────────────────────────────────────────────

def test_save_and_load_run_roundtrip(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(
        user_id=a, config=_sample_config(), seed=42,
        start_date="2025-01-01", end_date="2025-12-31",
    )
    assert rid > 0

    run = mem.load_backtest_run(rid, a)
    assert run is not None
    assert run["user_id"]    == a
    assert run["status"]     == "running"
    assert run["seed"]       == 42
    assert run["start_date"] == "2025-01-01"
    assert run["end_date"]   == "2025-12-31"
    # config_json is stored as raw text — caller decodes
    assert json.loads(run["config_json"])["fees_bps"] == 10
    # No metrics yet (still running)
    assert run["metrics"] is None


def test_complete_marks_finished(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    mem.complete_backtest_run(rid, status="complete")
    run = mem.load_backtest_run(rid, a)
    assert run["status"]       == "complete"
    assert run["completed_at"] is not None
    assert run["error"]        is None


def test_complete_failed_carries_error(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    mem.complete_backtest_run(rid, status="failed", error="data fetch failed: 503")
    run = mem.load_backtest_run(rid, a)
    assert run["status"] == "failed"
    assert run["error"]  == "data fetch failed: 503"


def test_complete_rejects_unknown_status(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")
    with pytest.raises(ValueError):
        mem.complete_backtest_run(rid, status="bogus")


def test_save_run_requires_user_id(fresh_db):
    mem, _, _ = fresh_db
    with pytest.raises(ValueError):
        mem.save_backtest_run(0, _sample_config(), 42, "2025-01-01", "2025-12-31")


def test_bulk_save_trades_roundtrip(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-01-03")

    trades = [
        {
            "ts_utc": "2025-01-01", "action": "HOLD",
            "btc_price": 95_000.0, "usdt_after": 10_000.0, "btc_after": 0.0,
            "portfolio_after": 10_000.0,
            "agent_signals": {"market": {"signal": "bearish", "confidence": 0.6}},
            "weights": {"market": 0.5, "news": 0.0, "economic": 0.25, "onchain": 0.25},
        },
        {
            "ts_utc": "2025-01-02", "action": "BUY",
            "btc_price": 95_500.0, "size_usdt": 2000.0, "btc_amount": 0.0209,
            "usdt_after": 8_000.0, "btc_after": 0.0209, "portfolio_after": 9_995.0,
            "fee_usdt": 2.0, "combined_score": 0.78,
        },
        {
            "ts_utc": "2025-01-03", "action": "SELL",
            "btc_price": 96_000.0, "size_usdt": 2008.0,
            "usdt_after": 10_008.0, "btc_after": 0.0, "portfolio_after": 10_008.0,
            "fee_usdt": 2.0, "pnl_usdt": 8.0,
        },
    ]
    mem.bulk_save_backtest_trades(rid, trades)

    loaded = mem.load_backtest_trades(rid, a)
    assert len(loaded) == 3
    # Ascending by date
    assert [t["ts_utc"] for t in loaded] == ["2025-01-01", "2025-01-02", "2025-01-03"]
    # JSON survived round-trip
    assert json.loads(loaded[0]["agent_signals_json"])["market"]["confidence"] == 0.6
    assert json.loads(loaded[0]["weights_json"])["market"] == 0.5
    # Numeric fields preserved
    assert loaded[1]["combined_score"] == 0.78
    assert loaded[1]["btc_amount"]     == 0.0209
    # Default fee = 0 when not specified, populated when present
    assert loaded[0]["fee_usdt"] == 0.0
    assert loaded[1]["fee_usdt"] == 2.0


def test_save_metrics_roundtrip(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    metrics = {
        "total_return_usdt":  1820.0,
        "total_return_pct":   18.2,
        "bh_return_usdt":     5210.0,
        "bh_return_pct":      52.1,
        "max_drawdown_pct":  -12.4,
        "num_trades":         47,
        "win_rate_pct":       51.0,
        "fees_paid_usdt":     94.0,
    }
    mem.save_backtest_metrics(rid, metrics)

    run = mem.load_backtest_run(rid, a)
    assert run["metrics"] is not None
    assert run["metrics"]["total_return_pct"] == 18.2
    assert run["metrics"]["num_trades"]       == 47
    assert run["metrics"]["max_drawdown_pct"] == -12.4


def test_save_metrics_is_idempotent(fresh_db):
    """Re-running a backtest should overwrite stale metrics, not append."""
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    base = {
        "total_return_usdt": 100.0, "total_return_pct": 1.0,
        "bh_return_usdt":    200.0, "bh_return_pct":    2.0,
        "max_drawdown_pct":  -5.0,  "num_trades":       10,
        "win_rate_pct":       50.0, "fees_paid_usdt":   1.0,
    }
    mem.save_backtest_metrics(rid, base)
    base["total_return_pct"] = 99.0
    mem.save_backtest_metrics(rid, base)

    run = mem.load_backtest_run(rid, a)
    assert run["metrics"]["total_return_pct"] == 99.0


def test_list_runs_newest_first(fresh_db):
    mem, a, _ = fresh_db
    r1 = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-06-30")
    r2 = mem.save_backtest_run(a, _sample_config(), 42, "2025-07-01", "2025-12-31")

    rows = mem.list_backtest_runs(a)
    assert len(rows) == 2
    # Newest started_at first — r2 was inserted second so it should lead
    assert rows[0]["id"] == r2
    assert rows[1]["id"] == r1


# ── 2. User isolation ───────────────────────────────────────────────────────

def test_user_b_cannot_read_user_a_run(fresh_db):
    mem, a, b = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    assert mem.load_backtest_run(rid, a) is not None
    assert mem.load_backtest_run(rid, b) is None


def test_user_b_cannot_read_user_a_trades(fresh_db):
    mem, a, b = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")
    mem.bulk_save_backtest_trades(rid, [{
        "ts_utc": "2025-01-01", "action": "HOLD",
        "btc_price": 95_000.0, "usdt_after": 10_000.0,
        "btc_after": 0.0, "portfolio_after": 10_000.0,
    }])

    assert len(mem.load_backtest_trades(rid, a)) == 1
    assert mem.load_backtest_trades(rid, b)      == []


def test_list_runs_scoped_per_user(fresh_db):
    mem, a, b = fresh_db
    mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")
    mem.save_backtest_run(b, _sample_config(), 42, "2025-01-01", "2025-12-31")
    mem.save_backtest_run(b, _sample_config(), 42, "2025-01-01", "2025-06-30")

    assert len(mem.list_backtest_runs(a)) == 1
    assert len(mem.list_backtest_runs(b)) == 2


# ── 3. CASCADE — run delete wipes children, user delete wipes everything ─────

def test_run_delete_cascades_to_trades_and_metrics(fresh_db):
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")
    mem.bulk_save_backtest_trades(rid, [{
        "ts_utc": "2025-01-01", "action": "HOLD",
        "btc_price": 95_000.0, "usdt_after": 10_000.0,
        "btc_after": 0.0, "portfolio_after": 10_000.0,
    }])
    mem.save_backtest_metrics(rid, {
        "total_return_usdt": 0.0, "total_return_pct": 0.0,
        "bh_return_usdt":    0.0, "bh_return_pct":    0.0,
        "max_drawdown_pct":  0.0, "num_trades":       0,
        "win_rate_pct":      0.0, "fees_paid_usdt":   0.0,
    })

    conn = mem._get_conn()
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM backtest_runs WHERE id = ?", (rid,))
        conn.commit()
        assert conn.execute(
            "SELECT COUNT(*) FROM backtest_trades  WHERE run_id = ?", (rid,)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM backtest_metrics WHERE run_id = ?", (rid,)
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_user_delete_cascades_to_backtest_runs(fresh_db):
    mem, a, _ = fresh_db
    mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    conn = mem._get_conn()
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("DELETE FROM users WHERE id = ?", (a,))
        conn.commit()
        assert conn.execute(
            "SELECT COUNT(*) FROM backtest_runs WHERE user_id = ?", (a,)
        ).fetchone()[0] == 0
    finally:
        conn.close()


# ── 4. Action CHECK constraint (BUY/SELL/HOLD only) ─────────────────────────

def test_invalid_action_is_rejected(fresh_db):
    """The CHECK constraint on `action` is the schema-level safety net for
    the live `trades` table not having one. If a buggy engine ever emits
    'WAIT' or 'SHORT', the DB rejects it instead of silently storing it."""
    import sqlite3
    mem, a, _ = fresh_db
    rid = mem.save_backtest_run(a, _sample_config(), 42, "2025-01-01", "2025-12-31")

    with pytest.raises(sqlite3.IntegrityError):
        mem.bulk_save_backtest_trades(rid, [{
            "ts_utc": "2025-01-01", "action": "WAIT",
            "btc_price": 95_000.0, "usdt_after": 10_000.0,
            "btc_after": 0.0, "portfolio_after": 10_000.0,
        }])
