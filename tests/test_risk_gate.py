"""
Unit tests for graph.risk_gate — pure helper functions only.
The DB-touching `check_risk_gates` is covered indirectly by the helpers.
"""

from datetime import datetime, timezone

from graph.risk_gate import _today_pnl, _today_trade_count, _consecutive_losses


def _row(date, action, status, pnl):
    return {
        "date": date,
        "action": action,
        "execution_status": status,
        "pnl_usdt": pnl,
    }


# ── _today_pnl ───────────────────────────────────────────────────────────────

def test_today_pnl_sums_only_today():
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = [
        _row("2099-01-01", "BUY", "executed",  100),
        _row(today,        "BUY", "executed",  -50),
        _row(today,        "HOLD", "skipped",  0),     # skipped rows still count toward pnl=0
    ]
    assert _today_pnl(rows) == -50


def test_today_pnl_zero_when_no_today_rows():
    rows = [_row("2099-01-01", "BUY", "executed", 100)]
    assert _today_pnl(rows) == 0.0


def test_today_pnl_handles_bad_pnl_strings():
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = [
        _row(today, "BUY", "executed", "not-a-number"),
        _row(today, "BUY", "executed", -10),
    ]
    assert _today_pnl(rows) == -10


# ── _today_trade_count ───────────────────────────────────────────────────────

def test_today_trade_count_only_executed():
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = [
        _row(today,        "BUY",  "executed", 0),
        _row(today,        "HOLD", "skipped",  0),     # skipped doesn't count
        _row(today,        "BUY",  "error",    0),     # errors don't count
        _row("2099-01-01", "BUY",  "executed", 0),     # other day doesn't count
    ]
    assert _today_trade_count(rows) == 1


# ── _consecutive_losses ──────────────────────────────────────────────────────

def test_consecutive_losses_counts_streak_from_end():
    rows = [
        _row("2099-01-01", "BUY", "executed",  100),   # win — breaks the streak
        _row("2099-01-02", "BUY", "executed",  -10),
        _row("2099-01-03", "BUY", "executed",  -20),
        _row("2099-01-04", "BUY", "executed",  -30),   # latest 3 are all losses
    ]
    assert _consecutive_losses(rows) == 3


def test_consecutive_losses_zero_after_win():
    rows = [
        _row("2099-01-01", "BUY", "executed", -10),
        _row("2099-01-02", "BUY", "executed", -20),
        _row("2099-01-03", "BUY", "executed",  50),    # most recent is a win
    ]
    assert _consecutive_losses(rows) == 0


def test_consecutive_losses_ignores_skipped_rows():
    rows = [
        _row("2099-01-01", "BUY",  "executed", -10),
        _row("2099-01-02", "HOLD", "skipped",  0),     # skipped — must be ignored
        _row("2099-01-03", "BUY",  "executed", -20),
    ]
    assert _consecutive_losses(rows) == 2


def test_consecutive_losses_empty_history():
    assert _consecutive_losses([]) == 0
