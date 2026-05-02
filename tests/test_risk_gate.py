"""
Unit tests for graph.risk_gate — pure helper functions only.
The DB-touching `check_risk_gates` is covered indirectly by the helpers.

Note: per-user daily limits (max trades/day, daily loss cap) were removed
from the risk gate. The cumulative-drawdown floor + consecutive-losses
streak helper are all that remain.
"""

from graph.risk_gate import _consecutive_losses


def _row(date, action, status, pnl):
    return {
        "date": date,
        "action": action,
        "execution_status": status,
        "pnl_usdt": pnl,
    }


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
