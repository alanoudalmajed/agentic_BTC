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
from memory.trading_memory import load_history, get_trading_limits
from config import (
    DRAWDOWN_LIMIT_USDT,
    DAILY_LOSS_LIMIT_USDT,
    MAX_TRADES_PER_DAY,
    LOSS_COOLDOWN_TRADES,
    STOP_LOSS_PCT,
)

# Number of full days to skip after a cooldown trigger (kept here — not yet wired
# to env config because it isn't actually used outside this module).
COOLDOWN_BARS = 1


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

def check_risk_gates(user_id: int) -> tuple[bool, str, dict]:
    """
    Run every risk gate against the user's trade history. Pulls per-user
    limits (max trades/day, max daily loss, cooldown) from `users` and
    falls back to the global config defaults if not set.

    Returns:
        (passed, blocking_reason, summary)
    """
    rows = load_history(user_id)
    limits = get_trading_limits(user_id)

    # Per-user where set; fall back to global defaults from config.
    daily_loss_limit = -float(limits.get("max_daily_loss_usdt") or abs(DAILY_LOSS_LIMIT_USDT))
    max_trades_day   = int(limits.get("max_trades_per_day") or MAX_TRADES_PER_DAY)
    cooldown_n       = int(limits.get("cooldown_after_losses") or LOSS_COOLDOWN_TRADES)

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
            "daily_loss":     daily_loss_limit,
            "max_trades_day": max_trades_day,
            "cooldown_after": cooldown_n,
        },
    }

    if cumul_pnl <= DRAWDOWN_LIMIT_USDT:
        return False, (
            f"Cumulative drawdown ${cumul_pnl:,.2f} <= limit ${DRAWDOWN_LIMIT_USDT:,.2f}. "
            f"All trading paused indefinitely."
        ), summary

    if today_pnl <= daily_loss_limit:
        return False, (
            f"Daily loss ${today_pnl:,.2f} <= limit ${daily_loss_limit:,.2f}. "
            f"Trading paused for the rest of today."
        ), summary

    if today_count >= max_trades_day:
        return False, (
            f"Daily trade cap reached ({today_count}/{max_trades_day}). "
            f"No more trades until tomorrow."
        ), summary

    if cooldown_n > 0 and loss_streak >= cooldown_n:
        return False, (
            f"Cooldown active — {loss_streak} consecutive losses "
            f"(threshold: {cooldown_n}). Skipping this trade."
        ), summary

    return True, "", summary
