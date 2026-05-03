"""
Risk Gate — pre-execution safety check.

Runs BEFORE the trading manager makes a decision. The cumulative-drawdown
floor is the only remaining gate; the per-user daily limits (max trades,
daily loss cap, loss-streak cooldown) were removed and are no longer
enforced anywhere.

Note: STOP_LOSS_PCT is re-exported here because manager_node imports it
from this module.
"""

from memory.trading_memory import load_history
from config import DRAWDOWN_LIMIT_USDT, STOP_LOSS_PCT  # noqa: F401  (re-export)


# ── Helpers (kept public — api.py uses _consecutive_losses for analytics) ────

def _executed(rows: list[dict]) -> list[dict]:
    return [r for r in rows
            if r.get("execution_status") == "executed"
            and r.get("action") in ("BUY", "SELL")]


def _cumulative_pnl(rows: list[dict]) -> float:
    """Latest cumulative P&L from EXECUTED trades only.

    Layer-1 reconciliation marks suspicious BUY rows as
    `reconciliation_pending` with `open_qty=0`, but their
    `cumulative_pnl_usdt` is the snapshot at write-time and may carry a
    phantom loss (e.g. row #7's −524.03 vs. the live drawdown limit −300).
    Reading rows[-1] blindly let those rows trip the drawdown gate and
    block all trading. Filter to executed rows and use the latest of
    those; return 0.0 if none exist.
    """
    if not rows:
        return 0.0
    last_executed = next(
        (r for r in reversed(rows) if r.get("execution_status") == "executed"),
        None,
    )
    if last_executed is None:
        return 0.0
    try:
        return float(last_executed.get("cumulative_pnl_usdt") or 0)
    except (ValueError, TypeError):
        return 0.0


def _consecutive_losses(rows: list[dict]) -> int:
    """Count consecutive losing trades from the most recent backwards."""
    streak = 0
    for r in reversed(_executed(rows)):
        try:
            pnl = float(r.get("pnl_usdt") or 0)
        except (ValueError, TypeError):
            pnl = 0.0
        if pnl < 0:
            streak += 1
        else:
            break
    return streak


# ── Public API ───────────────────────────────────────────────────────────────

def check_risk_gates(user_id: int) -> tuple[bool, str, dict]:
    """
    Cumulative-drawdown floor. If the user's all-time cumulative P&L drops
    below DRAWDOWN_LIMIT_USDT, block all trading.

    Returns:
        (passed, blocking_reason, summary)
    """
    # Drawdown gate only reads `cumulative_pnl_usdt` from the most recent
    # row, so 200 is more than enough — keeps the scan bounded.
    rows = load_history(user_id, limit=200)
    cumul_pnl = _cumulative_pnl(rows)

    summary = {
        "cumulative_pnl": cumul_pnl,
        "limits": {"drawdown": DRAWDOWN_LIMIT_USDT},
    }

    if cumul_pnl <= DRAWDOWN_LIMIT_USDT:
        return False, (
            f"Cumulative drawdown ${cumul_pnl:,.2f} <= limit ${DRAWDOWN_LIMIT_USDT:,.2f}. "
            f"All trading paused indefinitely."
        ), summary

    return True, "", summary
