"""
Risk Gate — pre-execution safety checks.

Runs BEFORE the trading manager makes a decision. If any gate is breached,
the manager forces HOLD and skips execution.

Gates (in order of evaluation):
  1. Cumulative drawdown    — total P&L across all time
  2. Daily loss cap         — losses on the current UTC day
  3. Max trades per day     — limits how often the bot can act
  4. Loss cooldown          — pauses after consecutive losses

All limits live here so they are easy to tune in one place.
"""

from datetime import datetime, timezone
from memory.trading_memory import load_history

# ── Limits ────────────────────────────────────────────────────────────────────

DRAWDOWN_LIMIT_USDT   = -300.0   # cumulative P&L floor — pause forever if breached
DAILY_LOSS_LIMIT_USDT = -100.0   # max loss in a single UTC day
MAX_TRADES_PER_DAY    = 1        # one executed BUY/SELL per day
# NOTE: raising this above 1 also requires changing the DB schema —
#       `trades.date` is a PRIMARY KEY, so multiple rows per day are
#       not possible without making the key (date, operation_number).
LOSS_COOLDOWN_TRADES  = 2        # consecutive losses needed to trigger cooldown
COOLDOWN_BARS         = 1        # number of full days to skip after a cooldown trigger

STOP_LOSS_PCT = 0.03   # exit a long position if price drops 3% below avg fill


# ── Helpers ──────────────────────────────────────────────────────────────────

def _today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _executed(rows: list[dict]) -> list[dict]:
    return [r for r in rows
            if r.get("execution_status") == "executed"
            and r.get("action") in ("BUY", "SELL")]


def _cumulative_pnl(rows: list[dict]) -> float:
    if not rows:
        return 0.0
    try:
        return float(rows[-1].get("cumulative_pnl_usdt") or 0)
    except (ValueError, TypeError):
        return 0.0


def _today_pnl(rows: list[dict]) -> float:
    today = _today_str()
    total = 0.0
    for r in rows:
        if r.get("date") != today:
            continue
        try:
            total += float(r.get("pnl_usdt") or 0)
        except (ValueError, TypeError):
            continue
    return round(total, 2)


def _today_trade_count(rows: list[dict]) -> int:
    today = _today_str()
    return sum(
        1 for r in _executed(rows)
        if r.get("date") == today
    )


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

def check_risk_gates() -> tuple[bool, str, dict]:
    """
    Run every risk gate against the current trade history.

    Returns:
        (passed, blocking_reason, summary)
        - passed: True if all gates pass, False if ANY fails
        - blocking_reason: empty string if passed, else describes the failure
        - summary: dict with current values (for logging / UI)
    """
    rows = load_history()

    cumul_pnl     = _cumulative_pnl(rows)
    today_pnl     = _today_pnl(rows)
    today_count   = _today_trade_count(rows)
    loss_streak   = _consecutive_losses(rows)

    summary = {
        "cumulative_pnl":     cumul_pnl,
        "today_pnl":          today_pnl,
        "today_trade_count":  today_count,
        "consecutive_losses": loss_streak,
        "limits": {
            "drawdown":       DRAWDOWN_LIMIT_USDT,
            "daily_loss":     DAILY_LOSS_LIMIT_USDT,
            "max_trades_day": MAX_TRADES_PER_DAY,
            "cooldown_after": LOSS_COOLDOWN_TRADES,
        },
    }

    # ── 1. Cumulative drawdown
    if cumul_pnl <= DRAWDOWN_LIMIT_USDT:
        return False, (
            f"Cumulative drawdown ${cumul_pnl:,.2f} <= limit ${DRAWDOWN_LIMIT_USDT:,.2f}. "
            f"All trading paused indefinitely."
        ), summary

    # ── 2. Daily loss cap
    if today_pnl <= DAILY_LOSS_LIMIT_USDT:
        return False, (
            f"Daily loss ${today_pnl:,.2f} <= limit ${DAILY_LOSS_LIMIT_USDT:,.2f}. "
            f"Trading paused for the rest of today."
        ), summary

    # ── 3. Max trades per day
    if today_count >= MAX_TRADES_PER_DAY:
        return False, (
            f"Daily trade cap reached ({today_count}/{MAX_TRADES_PER_DAY}). "
            f"No more trades until tomorrow."
        ), summary

    # ── 4. Loss cooldown
    if loss_streak >= LOSS_COOLDOWN_TRADES:
        return False, (
            f"Cooldown active — {loss_streak} consecutive losses "
            f"(threshold: {LOSS_COOLDOWN_TRADES}). Skipping this trade."
        ), summary

    return True, "", summary
