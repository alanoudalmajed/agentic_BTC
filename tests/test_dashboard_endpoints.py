"""
PR1 — Dashboard endpoints + equity-series invariant.

Locks in the read-side invariants that fix the visible bugs in spec v1
(equity spikes, PnL on HOLD rows, statistical metrics shown below
sample-size floor). Each test pins one acceptance criterion from the PR1
plan.

Cases covered:
  1. /api/history nulls `pnl_usdt` on HOLD rows
  2. /api/history nulls `pnl_usdt` on errored BUY rows
  3. /api/history preserves `pnl_usdt` on executed SELL rows
  4. compute_equity_series — 0-execution accounts are flat at anchor
  5. compute_equity_series — anchor case (1): pre-window executions
  6. compute_equity_series — anchor case (2): all executions in-window
  7. _gated_period_metrics — sub-floor returns null with reason
  8. _gated_period_metrics — at-or-above floor returns numeric value
"""

import os
import tempfile
from pathlib import Path

import pytest


# Fixed test secrets so import-time auth code doesn't blow up.
os.environ.setdefault("JWT_SECRET",     "test-jwt-secret-12345678901234567890")
os.environ.setdefault("ENCRYPTION_KEY", "Wcj9vZsmRmJsa6PhfXjKQF6E9V2rMqGyRkBwMZnB-JI=")


# ── Test fixtures ───────────────────────────────────────────────────────────

@pytest.fixture
def fresh_db(monkeypatch):
    """Isolated SQLite DB + one user. Returns (user_id, mem_module)."""
    tmp_db = Path(tempfile.mkdtemp()) / "trading.db"
    import memory.trading_memory as mem
    monkeypatch.setattr(mem, "_DB_PATH", tmp_db)
    monkeypatch.setattr(mem, "_INITIALIZED", False)
    mem._get_conn().close()  # triggers schema init

    from auth.security import hash_password
    uid = mem.create_user(email="t@example.com",
                          hashed_password=hash_password("pw"))
    return uid, mem


def _insert_row(mem, user_id: int, **overrides) -> None:
    """Direct SQL insert into trades. Defaults give a minimal-but-valid row;
    tests override only the fields they care about. Bypasses save_trade so we
    can construct exact ledger states (HOLDs, errors, sequenced executions)
    without faking Binance balances.
    """
    fields: dict = {
        "user_id":              user_id,
        "date":                 "2026-01-01",
        "ts_utc":               "2026-01-01 12:00:00",
        "market_signal":        "neutral",
        "market_confidence":    0.5,
        "market_reasons":       "[]",
        "news_signal":          "neutral",
        "news_confidence":      0.5,
        "news_reasons":         "[]",
        "economic_signal":      "neutral",
        "economic_confidence":  0.5,
        "economic_reasons":     "[]",
        "onchain_signal":       "neutral",
        "onchain_confidence":   0.5,
        "onchain_reasons":      "[]",
        "market_weight":        0.25,
        "news_weight":          0.25,
        "economic_weight":      0.25,
        "onchain_weight":       0.25,
        "market_weight_prev":   None,
        "news_weight_prev":     None,
        "economic_weight_prev": None,
        "onchain_weight_prev":  None,
        "weight_changes":       "",
        "position_buy_pct":     None,
        "position_sell_pct":    None,
        "position_size_reasoning": "",
        "volatility_regime":    "",
        "combined_score":       0.5,
        "action":               "HOLD",
        "action_reason":        "test row",
        "execution_status":     "skipped",
        "order_id":             None,
        "amount":               None,
        "btc_price":            80000.0,
        "usdt_before":          10000.0,
        "btc_before":           0.0,
        "usdt_after":           10000.0,
        "btc_after":            0.0,
        "portfolio_before":     10000.0,
        "portfolio_after":      10000.0,
        "pnl_usdt":             0.0,
        "cumulative_pnl_usdt":  0.0,
        "operation_number":     1,
        "explanation_text":     "",
        "explanation_json":     "{}",
        "agent_snapshot_json":  "{}",
        "meta_snapshot_json":   "{}",
        "decision_context_json": "{}",
        "realised_pnl_usdt":    0.0,
        "open_qty":             0.0,
    }
    fields.update(overrides)
    conn = mem._get_conn()
    try:
        cols         = ", ".join(fields.keys())
        placeholders = ", ".join(["?"] * len(fields))
        conn.execute(
            f"INSERT INTO trades ({cols}) VALUES ({placeholders})",
            list(fields.values()),
        )
        conn.commit()
    finally:
        conn.close()


def _auth_headers(user_id: int, email: str = "t@example.com") -> dict:
    from auth.security import create_access_token
    token = create_access_token(user_id, email, is_admin=False)
    return {"Authorization": f"Bearer {token}"}


# ── 1–3. /api/history pnl_usdt nulling ─────────────────────────────────────

def test_history_nulls_pnl_on_hold(fresh_db):
    """HOLD row must come back with pnl_usdt=null. The DB still has a numeric
    mark-to-market delta on the row (write-time computes one for every
    save), but exposing it through the API confuses users who read it as
    realized PnL on a row that never transacted."""
    uid, mem = fresh_db
    _insert_row(mem, uid,
                action="HOLD", execution_status="skipped",
                pnl_usdt=123.45, realised_pnl_usdt=0.0)

    from fastapi.testclient import TestClient
    from api import app
    client = TestClient(app)
    r = client.get("/api/history", headers=_auth_headers(uid))

    assert r.status_code == 200
    rows = r.json()["rows"]
    assert len(rows) == 1
    assert rows[0]["action"] == "HOLD"
    assert rows[0]["pnl_usdt"] is None, \
        "HOLD row leaked pnl_usdt — UI will mislabel mark-to-market as realized"


def test_history_nulls_pnl_on_errored_buy(fresh_db):
    """Errored BUYs never filled — any non-zero pnl_usdt is meaningless and
    the spec's screenshots showed exactly this leak (-$9,748 on a BUY with
    Error status)."""
    uid, mem = fresh_db
    _insert_row(mem, uid,
                action="BUY", execution_status="error",
                pnl_usdt=-9748.60, realised_pnl_usdt=0.0)

    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).get("/api/history", headers=_auth_headers(uid))
    rows = r.json()["rows"]
    assert rows[0]["action"] == "BUY"
    assert rows[0]["execution_status"] == "error"
    assert rows[0]["pnl_usdt"] is None


def test_history_preserves_pnl_on_executed_sell(fresh_db):
    """Executed SELL legs are the only place pnl_usdt is real — closing a
    position. Make sure the nulling pass doesn't strip it."""
    uid, mem = fresh_db
    _insert_row(mem, uid,
                action="SELL", execution_status="executed",
                pnl_usdt=42.0, realised_pnl_usdt=42.0)

    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).get("/api/history", headers=_auth_headers(uid))
    rows = r.json()["rows"]
    assert rows[0]["pnl_usdt"] == 42.0


# ── 4. Equity series — 0-execution flatness ─────────────────────────────────

def test_zero_execution_series_is_flat(fresh_db):
    """Headline acceptance criterion. With 13 HOLD decisions and 0
    executions, equity must be a flat line at the user's starting balance.
    The invariant guarantees this by construction."""
    uid, mem = fresh_db
    # Three HOLDs over three days — none move money. portfolio_after is
    # deliberately set to a large bogus value on the third row to mimic
    # the testnet phantom-balance bug from the spec; the invariant must
    # ignore it.
    _insert_row(mem, uid, date="2026-01-01", ts_utc="2026-01-01 12:00:00",
                action="HOLD", portfolio_before=10000.0, portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-02", ts_utc="2026-01-02 12:00:00",
                action="HOLD", portfolio_before=10000.0, portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-03", ts_utc="2026-01-03 12:00:00",
                action="HOLD", portfolio_before=10000.0,
                portfolio_after=99999.99)   # ← phantom spike

    series = mem.compute_equity_series(uid, period_start=None, period_end=None)
    assert len(series) >= 1
    bot_values = [p["bot_value"] for p in series]
    assert all(v == 10000.0 for v in bot_values), \
        f"Equity invariant violated — HOLD-only series should be flat, got {bot_values}"


# ── 5. Anchor case (1) — executions before the window ──────────────────────

def test_anchor_case_1_executions_before_window(fresh_db):
    """Window opens AFTER the user's executions. Anchor must be the last
    pre-window execution's portfolio_after — the honest 'where the bot
    stood when the window began.'"""
    uid, mem = fresh_db
    # Pre-window: BUY then SELL, ending at $11,000.
    _insert_row(mem, uid, date="2025-11-01", ts_utc="2025-11-01 12:00:00",
                action="BUY", execution_status="executed",
                portfolio_before=10000.0, portfolio_after=10000.0,
                btc_price=80000.0)
    _insert_row(mem, uid, date="2025-11-15", ts_utc="2025-11-15 12:00:00",
                action="SELL", execution_status="executed",
                portfolio_before=10000.0, portfolio_after=11000.0,
                btc_price=88000.0)
    # In-window: a HOLD on 2026-01-15.
    _insert_row(mem, uid, date="2026-01-15", ts_utc="2026-01-15 12:00:00",
                action="HOLD", portfolio_before=11000.0, portfolio_after=11000.0,
                btc_price=92000.0)

    series = mem.compute_equity_series(uid, "2026-01-01", "2026-01-31")
    assert series[0]["bot_value"] == 11000.0, \
        f"Anchor case (1) — expected $11,000 (last pre-window exec), got {series[0]['bot_value']}"
    # HODL anchored to same value at period_start.
    assert series[0]["hodl_value"] == 11000.0


# ── 6. Anchor case (2) — all executions in-window  ─────────────────────────

def test_anchor_case_2_all_executions_in_window(fresh_db):
    """User's first execution lands inside the window. Anchor falls back to
    the first row's portfolio_before — the user's initial capital. Line is
    flat at initial capital until the first in-window execution, then
    steps to its portfolio_after.

    This is the case the supervisor's review explicitly added to the test
    plan, and it's the failure mode where (b) — anchoring to the first
    in-window row's portfolio_before — would have re-opened the bug we
    closed: a stale HOLD snapshot would set the chart's starting point.
    """
    uid, mem = fresh_db
    # All three rows sit inside the [2026-01-01, 2026-01-31] window.
    # Row 1: HOLD with a bad portfolio_after — the kind of stale value the
    #        invariant must NOT propagate to the anchor.
    _insert_row(mem, uid, date="2026-01-05", ts_utc="2026-01-05 12:00:00",
                action="HOLD", execution_status="skipped",
                portfolio_before=10000.0,
                portfolio_after=88888.0,    # ← stale/bogus snapshot
                btc_price=80000.0)
    # Row 2: first real execution at $10,500.
    _insert_row(mem, uid, date="2026-01-10", ts_utc="2026-01-10 12:00:00",
                action="BUY", execution_status="executed",
                portfolio_before=10000.0, portfolio_after=10500.0,
                btc_price=82000.0)
    # Row 3: another HOLD, equity unchanged.
    _insert_row(mem, uid, date="2026-01-20", ts_utc="2026-01-20 12:00:00",
                action="HOLD", execution_status="skipped",
                portfolio_before=10500.0,
                portfolio_after=77777.0,    # ← another stale snapshot
                btc_price=85000.0)

    series = mem.compute_equity_series(uid, "2026-01-01", "2026-01-31")

    # Anchor must be the user's initial capital ($10,000), NOT the first
    # in-window row's portfolio_before (which happens to coincide here),
    # and definitely NOT either of the bogus portfolio_after values.
    assert series[0]["bot_value"] == 10000.0, \
        f"Anchor case (2) — expected $10,000 (initial capital), got {series[0]['bot_value']}"

    # Walk the series. The HOLD points must carry forward; only the BUY
    # should step. The bogus 88,888 / 77,777 values must never appear.
    bot_values = [p["bot_value"] for p in series]
    assert 88888.0 not in bot_values, \
        "Stale HOLD snapshot leaked into equity — invariant broken"
    assert 77777.0 not in bot_values, \
        "Stale HOLD snapshot leaked into equity — invariant broken"
    assert 10500.0 in bot_values, \
        "Real BUY execution didn't step the equity"

    # First HOLD before the BUY should still read as $10,000 (anchor
    # carried forward), and the final value should be $10,500 (BUY
    # stepped, then HOLD carried).
    assert bot_values[-1] == 10500.0


# ── 7. Sample-size gating — sub-floor returns null with reason ─────────────

def test_sample_size_gating_returns_null_below_floor(fresh_db):
    """With n_executions < MIN_SAMPLES['win_rate'], the metric returns null
    with reason='insufficient_executions' — not a numeric zero. The UI uses
    this to render '— (N=2, need 5)' instead of misleading '0%'."""
    uid, mem = fresh_db
    # 2 executions only — below the win_rate floor of 5.
    _insert_row(mem, uid, date="2026-01-10", ts_utc="2026-01-10 12:00:00",
                action="BUY", execution_status="executed",
                portfolio_before=10000.0, portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-20", ts_utc="2026-01-20 12:00:00",
                action="SELL", execution_status="executed",
                portfolio_before=10000.0, portfolio_after=10500.0,
                realised_pnl_usdt=500.0)

    from api import _gated_period_metrics
    metrics = _gated_period_metrics(mem.load_history(uid))

    assert metrics["n_executions"] == 2
    assert metrics["win_rate"]["value"] is None
    assert metrics["win_rate"]["reason"] == "insufficient_executions"
    assert metrics["win_rate"]["n"]    == 2
    assert metrics["win_rate"]["need"] == 5


def test_sample_size_gating_returns_value_at_or_above_floor(fresh_db):
    """At/above MIN_SAMPLES['max_drawdown']=5, max_dd_pct returns a numeric
    value — confirming the gate is a floor, not a permanent block."""
    uid, mem = fresh_db
    # 5 executions — exactly at the max_drawdown floor.
    for i, (action, port_after) in enumerate([
        ("BUY",  10000.0),
        ("SELL", 10500.0),
        ("BUY",  10500.0),
        ("SELL", 10300.0),    # small drawdown
        ("BUY",  10300.0),
    ], start=1):
        _insert_row(mem, uid,
                    date=f"2026-01-{i:02d}",
                    ts_utc=f"2026-01-{i:02d} 12:00:00",
                    action=action, execution_status="executed",
                    portfolio_before=port_after, portfolio_after=port_after,
                    operation_number=i)

    from api import _gated_period_metrics
    metrics = _gated_period_metrics(mem.load_history(uid))

    assert metrics["n_executions"] == 5
    assert metrics["max_dd_pct"]["value"] is not None
    assert metrics["max_dd_pct"]["value"] >= 0.0


# ── HTTP smoke tests — endpoints return 200 with expected shape ────────────

def test_dashboard_state_endpoint_smoke(fresh_db):
    """Sanity check that /api/dashboard/state wires up. Verifies the top-
    level shape; deeper assertions live in the unit tests above."""
    uid, mem = fresh_db
    _insert_row(mem, uid, action="HOLD", portfolio_after=10000.0)

    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).get("/api/dashboard/state?period=30d",
                            headers=_auth_headers(uid))
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    for key in ("bot", "portfolio", "latest_decision",
                "open_position", "period_metrics", "recent_activity"):
        assert key in body, f"missing top-level key: {key}"
    assert body["period_metrics"]["period"] == "30d"
    assert body["period_metrics"]["n_executions"] == 0


def test_dashboard_series_endpoint_smoke(fresh_db):
    """Sanity check for /api/dashboard/series — returns the period plus a
    list of points, even when there's no history (empty list)."""
    uid, _mem = fresh_db
    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).get("/api/dashboard/series?period=7d",
                            headers=_auth_headers(uid))
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["period"] == "7d"
    assert isinstance(body["points"], list)
    # PR3 — endpoint also returns decisions_overlay for chart markers.
    assert isinstance(body["decisions_overlay"], list)


# ── PR3 — /api/dashboard/series decisions_overlay shape ────────────────────

def test_series_decisions_overlay_shape(fresh_db):
    """Each in-window row produces one overlay entry with the expected keys.
    Validates the contract the frontend chart relies on for marker
    rendering."""
    uid, mem = fresh_db
    _insert_row(mem, uid, date="2026-01-10", ts_utc="2026-01-10 12:00:00",
                action="BUY", execution_status="executed",
                portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-15", ts_utc="2026-01-15 12:00:00",
                action="HOLD", execution_status="skipped",
                portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-20", ts_utc="2026-01-20 12:00:00",
                action="SELL", execution_status="executed",
                portfolio_after=10500.0, realised_pnl_usdt=500.0)

    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).get(
        "/api/dashboard/series?period=all",
        headers=_auth_headers(uid),
    )
    overlay = r.json()["decisions_overlay"]

    assert len(overlay) == 3
    types = [e["type"] for e in overlay]
    assert types == ["BUY", "HOLD", "SELL"]

    for e in overlay:
        # Frontend chart's marker-builder reads exactly these four keys.
        # If the contract widens, the builder needs to be told.
        assert set(e.keys()) == {"t", "type", "executed", "source"}
        assert e["source"] in ("agent", "auto_stoploss")


def test_series_overlay_executed_flag_excludes_holds_and_errors(fresh_db):
    """HOLD and ERRORED rows must report executed=False. The frontend
    renders these as smaller / outlined markers vs. solid filled markers
    for real fills — getting the flag wrong makes a HOLD or errored row
    look like a successful trade."""
    uid, mem = fresh_db
    _insert_row(mem, uid, date="2026-01-10", ts_utc="2026-01-10 12:00:00",
                action="HOLD", execution_status="skipped")
    _insert_row(mem, uid, date="2026-01-11", ts_utc="2026-01-11 12:00:00",
                action="BUY",  execution_status="error")
    _insert_row(mem, uid, date="2026-01-12", ts_utc="2026-01-12 12:00:00",
                action="BUY",  execution_status="executed",
                portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-13", ts_utc="2026-01-13 12:00:00",
                action="SELL", execution_status="executed",
                portfolio_after=10500.0, realised_pnl_usdt=500.0)

    from fastapi.testclient import TestClient
    from api import app
    overlay = TestClient(app).get(
        "/api/dashboard/series?period=all",
        headers=_auth_headers(uid),
    ).json()["decisions_overlay"]

    by_type_status = {(e["type"], e["executed"]) for e in overlay}
    assert ("HOLD", False) in by_type_status, "HOLD must report executed=False"
    assert ("BUY",  False) in by_type_status, "Errored BUY must report executed=False"
    assert ("BUY",  True)  in by_type_status, "Executed BUY must report executed=True"
    assert ("SELL", True)  in by_type_status, "Executed SELL must report executed=True"


def test_series_overlay_marks_auto_stoploss_source(fresh_db):
    """Rows inserted by record_external_stoploss_sell carry the
    `binance_auto_record` sentinel in decision_context_json. The overlay
    discriminator surfaces this as source="auto_stoploss" so the chart
    can distinguish them from agent-driven fills."""
    uid, mem = fresh_db
    import json as _json
    # Agent-driven SELL.
    _insert_row(mem, uid, date="2026-01-10", ts_utc="2026-01-10 12:00:00",
                action="SELL", execution_status="executed",
                decision_context_json="{}")
    # Auto-recorded stop-loss SELL.
    _insert_row(mem, uid, date="2026-01-15", ts_utc="2026-01-15 12:00:00",
                action="SELL", execution_status="executed_via_stoploss",
                decision_context_json=_json.dumps({"source": "binance_auto_record",
                                                    "kind":   "stoploss"}))

    from fastapi.testclient import TestClient
    from api import app
    overlay = TestClient(app).get(
        "/api/dashboard/series?period=all",
        headers=_auth_headers(uid),
    ).json()["decisions_overlay"]

    sources = {e["source"] for e in overlay}
    assert "agent" in sources
    assert "auto_stoploss" in sources


# ── PR3 — period=24h support on /api/dashboard/series ──────────────────────

def test_series_period_24h_accepted(fresh_db):
    """Hero sparkline (Cell 1) fetches /series?period=24h. The parser must
    accept that token and return a 1-day window without erroring."""
    uid, _mem = fresh_db
    from fastapi.testclient import TestClient
    from api import app
    r = TestClient(app).get("/api/dashboard/series?period=24h",
                            headers=_auth_headers(uid))
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert body["period"] == "24h"


# ── PR4 — avg_hold_seconds (FIFO-matched, sample-size gated) ────────────────

def test_avg_hold_seconds_gated_below_floor(fresh_db):
    """With fewer than MIN_SAMPLES['avg_hold_time']=3 closed positions,
    the metric returns null with reason='insufficient_executions'. The UI
    renders '— (N=k, need 3)' instead of a misleading '0m'."""
    uid, mem = fresh_db
    # 1 BUY + 1 SELL = 1 closed position, below the floor of 3.
    _insert_row(mem, uid, date="2026-01-10", ts_utc="2026-01-10 12:00:00",
                action="BUY", execution_status="executed",
                btc_before=0.0, btc_after=0.1, portfolio_after=10000.0)
    _insert_row(mem, uid, date="2026-01-12", ts_utc="2026-01-12 12:00:00",
                action="SELL", execution_status="executed",
                btc_before=0.1, btc_after=0.0,
                portfolio_after=10500.0, realised_pnl_usdt=500.0)

    from api import _gated_period_metrics
    metrics = _gated_period_metrics(mem.load_history(uid))
    ah = metrics["avg_hold_seconds"]
    assert ah["value"] is None
    assert ah["reason"] == "insufficient_executions"
    assert ah["n"]    == 1     # one closed position
    assert ah["need"] == 3


def test_avg_hold_seconds_above_floor_returns_fifo_average(fresh_db):
    """At/above the floor, the metric returns the FIFO-matched average
    duration. With three BUY-then-SELL pairs at 1d, 2d, 3d holds, the
    expected average is 2 days = 172800 seconds."""
    uid, mem = fresh_db
    pairs = [
        # BUY date,         SELL date,         hold days
        ("2026-01-01", "2026-01-02", 1),
        ("2026-01-05", "2026-01-07", 2),
        ("2026-01-10", "2026-01-13", 3),
    ]
    op = 0
    for buy_date, sell_date, _ in pairs:
        op += 1
        _insert_row(mem, uid, date=buy_date, ts_utc=f"{buy_date} 12:00:00",
                    action="BUY", execution_status="executed",
                    btc_before=0.0, btc_after=0.1, portfolio_after=10000.0,
                    operation_number=op)
        op += 1
        _insert_row(mem, uid, date=sell_date, ts_utc=f"{sell_date} 12:00:00",
                    action="SELL", execution_status="executed",
                    btc_before=0.1, btc_after=0.0, portfolio_after=10100.0,
                    realised_pnl_usdt=100.0,
                    operation_number=op)

    from api import _gated_period_metrics
    metrics = _gated_period_metrics(mem.load_history(uid))
    ah = metrics["avg_hold_seconds"]
    assert ah["value"] is not None, "avg_hold_seconds must return numeric at floor"
    assert ah["n"] == 3
    # 1d + 2d + 3d = 6d total, 3 holds → 2d average = 172800 s.
    assert abs(ah["value"] - 172800.0) < 1.0


def test_avg_hold_seconds_fifo_partial_close(fresh_db):
    """A SELL that partially closes a BUY contributes one duration
    entry; a subsequent BUY that gets fully closed by another SELL
    contributes another. Total contributions match the spec's 'each
    closed lot is one hold-time observation' framing."""
    uid, mem = fresh_db
    # BUY 0.2 BTC, then SELL 0.1 (partial close), then BUY 0.1 more,
    # then SELL all 0.2. Both BUYs eventually close completely; FIFO
    # produces 3 hold-time entries (0.1 from BUY1 → SELL1, then 0.1
    # remaining from BUY1 → SELL2, then 0.1 from BUY2 → SELL2).
    _insert_row(mem, uid, date="2026-01-01", ts_utc="2026-01-01 12:00:00",
                action="BUY", execution_status="executed",
                btc_before=0.0, btc_after=0.2, operation_number=1)
    _insert_row(mem, uid, date="2026-01-02", ts_utc="2026-01-02 12:00:00",
                action="SELL", execution_status="executed",
                btc_before=0.2, btc_after=0.1, realised_pnl_usdt=50.0,
                operation_number=2)
    _insert_row(mem, uid, date="2026-01-03", ts_utc="2026-01-03 12:00:00",
                action="BUY", execution_status="executed",
                btc_before=0.1, btc_after=0.2, operation_number=3)
    _insert_row(mem, uid, date="2026-01-05", ts_utc="2026-01-05 12:00:00",
                action="SELL", execution_status="executed",
                btc_before=0.2, btc_after=0.0, realised_pnl_usdt=80.0,
                operation_number=4)

    from api import _gated_period_metrics
    metrics = _gated_period_metrics(mem.load_history(uid))
    ah = metrics["avg_hold_seconds"]
    # n counts CLOSED POSITIONS (i.e. SELLs), not duration entries —
    # matches the spec's "AVG HOLD — (N=0)" framing.
    assert ah["n"] == 2     # two SELLs
    # Two SELLs is below the floor of 3; metric should be gated null.
    assert ah["value"] is None
    assert ah["reason"] == "insufficient_executions"
