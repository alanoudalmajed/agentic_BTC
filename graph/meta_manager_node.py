"""
Meta-Manager Agent — LangGraph node + scoring helpers (single module).

ONE responsibility: decide how much to trust each of the 4 signal agents
(produce `agent_weights`) and tune the action threshold + base position
sizes from recent performance.

Module layout (top → bottom):
  1. Imports + constants
  2. Pure scoring helpers   (_parse_weight, _get_previous_weights,
                             _score_agents, _scores_to_weights, _clamp_weights,
                             _build_trade_summary, _weight_changes)
  3. Risk calibration       (_calibrate_risk)
  4. Schedule helpers       (_lookback_rows, _is_meta_run_due)
  5. LangGraph entry point  (_reuse_last_weights, _cold_start_result,
                             meta_manager_node)

SCHEDULE:
  • Full review fires when 7+ days have elapsed since the last meta run.
  • Otherwise reuse weights from the latest meta_runs row (or last trade).

Pipeline (when due):
  1. Score each agent on directional accuracy + divergence bonus
  2. Final weights = clamp(math weights from scores)
  3. Calibrate risk (action threshold + buy/sell base sizes) from win rate
"""

from datetime import datetime, timezone

from config import (
    META_LOOKBACK_DAYS,
    WEIGHT_MIN as _WEIGHT_MIN, WEIGHT_MAX as _WEIGHT_MAX,
)
from graph.state import TradingState
from memory.trading_memory import (
    load_history, save_meta_run, load_latest_meta_run,
)

# ── Pure logic (shared with backtest engine) ─────────────────────────────────
# All scoring + calibration math lives in `graph.meta_logic` so the backtest
# engine can replay weekly weight evolution without an LLM call. We re-bind
# the legacy private names below so call-sites in api.py and tests keep
# working unchanged (`_score_agents`, `_scores_to_weights`, `_clamp_weights`,
# `_get_previous_weights`, `_weight_changes`, `_calibrate_risk`, …).
from graph.meta_logic import (
    LOOKBACK_DAYS              as _LOOKBACK_DAYS,
    EQUAL_WEIGHT               as _EQUAL_WEIGHT,
    AGENT_NAMES                as _AGENT_NAMES,
    DEFAULT_ACTION_THRESHOLD   as _DEFAULT_ACTION_THRESHOLD,
    ACTION_THRESHOLD_BOUNDS    as _ACTION_THRESHOLD_BOUNDS,
    DEFAULT_BUY_PCT_BASE       as _DEFAULT_BUY_PCT_BASE,
    BUY_PCT_BASE_BOUNDS        as _BUY_PCT_BASE_BOUNDS,
    DEFAULT_SELL_PCT_BASE      as _DEFAULT_SELL_PCT_BASE,
    SELL_PCT_BASE_BOUNDS       as _SELL_PCT_BASE_BOUNDS,
    parse_weight               as _parse_weight,
    get_previous_weights       as _get_previous_weights,
    score_agents               as _score_agents,
    scores_to_weights          as _scores_to_weights,
    clamp_weights              as _clamp_weights,
    build_trade_summary        as _build_trade_summary,
    weight_changes             as _weight_changes,
    calibrate_risk             as _calibrate_risk,
    lookback_rows              as _lookback_rows,
)
_EQUAL = _EQUAL_WEIGHT  # legacy alias used by _cold_start_result below

__all__ = [
    "meta_manager_node",
    "_lookback_rows", "_is_meta_run_due",
    "_score_agents", "_scores_to_weights", "_clamp_weights",
    "_get_previous_weights", "_weight_changes", "_build_trade_summary",
    "_calibrate_risk",
    "_LOOKBACK_DAYS", "_EQUAL_WEIGHT",
]


# ─────────────────────────────────────────────────────────────────────────────
# 2) SCHEDULE HELPER (rolling 7-day interval; calendar-day independent)
# ─────────────────────────────────────────────────────────────────────────────

def _is_meta_run_due(last_run_date) -> bool:
    """
    Returns True if 7 or more days have passed since the last
    Meta-Manager run. Uses a rolling interval independent of
    calendar day, appropriate for Bitcoin's 24/7 market.
    """
    if last_run_date is None:
        return True
    days_elapsed = (datetime.now(timezone.utc).date() - last_run_date).days
    return days_elapsed >= 7


def _last_meta_run_date(last_run: dict | None):
    """
    Pull a `date` object from the most recent meta_runs row's `run_at`.
    Returns None when there is no prior run, or the field is unparseable.
    `run_at` is stored as a SQLite datetime string ("YYYY-MM-DD HH:MM:SS").
    """
    if not last_run:
        return None
    raw = last_run.get("run_at")
    if not raw:
        return None
    try:
        # Handles both "YYYY-MM-DD HH:MM:SS" and ISO-8601 forms.
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).date()
    except (ValueError, TypeError):
        try:
            return datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
        except (ValueError, TypeError):
            return None


# ─────────────────────────────────────────────────────────────────────────────
# 4) LANGGRAPH ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

# Skip path — used when the last full run is < 7 days old. Reuses the
# previously-saved weights so calibration only changes on a real review.
def _reuse_last_weights(all_rows: list[dict], user_id: int,
                         last_run: dict | None) -> TradingState | None:
    """
    Recent run on record: reuse the user's latest meta_runs row (preferred —
    picks up forced runs) or their most recent trade row's weights. Returns
    None if nothing usable is on record yet.
    """
    pending = last_run if last_run else load_latest_meta_run(user_id)
    if pending and pending.get("market_weight") is not None:
        weights = {
            "market":   float(pending["market_weight"]),
            "news":     float(pending["news_weight"]),
            "economic": float(pending["economic_weight"]),
            "onchain":  float(pending["onchain_weight"]),
        }
        threshold = (float(pending["action_threshold"])
                     if pending.get("action_threshold") is not None
                     else _DEFAULT_ACTION_THRESHOLD)
        position_base = {
            "buy_pct":  (float(pending["position_buy_pct"])
                         if pending.get("position_buy_pct") is not None
                         else _DEFAULT_BUY_PCT_BASE),
            "sell_pct": (float(pending["position_sell_pct"])
                         if pending.get("position_sell_pct") is not None
                         else _DEFAULT_SELL_PCT_BASE),
        }
        source = f"latest meta run from {pending.get('run_at', '?')}"
    else:
        weights = _get_previous_weights(all_rows)
        if not weights:
            return None
        threshold     = _DEFAULT_ACTION_THRESHOLD
        position_base = {"buy_pct": _DEFAULT_BUY_PCT_BASE, "sell_pct": _DEFAULT_SELL_PCT_BASE}
        source = "last trade row"

    reasoning = f"Meta retunes every 7 days. Last run still fresh — using {source}."

    print(f"\n=== META-MANAGER: Skip (within 7-day window) — reusing weights ===")
    print(f"  Reusing weights: Market: {weights['market']:.0%} | News: {weights['news']:.0%} | "
          f"Economic: {weights['economic']:.0%} | OnChain: {weights.get('onchain', _EQUAL_WEIGHT):.0%}")
    print(f"  Risk calibration: threshold={threshold:.0%} | "
          f"buy_base={position_base['buy_pct']:.0%} | sell_base={position_base['sell_pct']:.0%}")
    print(f"  Source: {source}")

    meta_report = {
        "lookback_days":        _LOOKBACK_DAYS,
        "executed_trades_seen": 0,
        "previous_weights":     weights,
        "weights":               weights,
        "agent_scores":         {},
        "weight_changes":       ["Within 7-day window — no changes (next review when 7 days have elapsed)"],
        "reasoning":            reasoning,
        "skipped":              True,
        "action_threshold":     threshold,
        "position_size_base":   position_base,
    }

    return {
        "agent_weights":      weights,
        "action_threshold":   threshold,
        "position_size_base": position_base,
        "meta_report":        meta_report,
    }


# Cold-start path: only used the very first time, when there's literally no
# trade history to score from. Once a single trade lands the regular scoring
# path takes over — we no longer hold weights at equal until some arbitrary
# minimum trade count is reached.
def _cold_start_result(prev_weights):
    weights = {name: _EQUAL_WEIGHT for name in _AGENT_NAMES}
    agent_scores = {name: None for name in _AGENT_NAMES}
    reasoning = "No trades on record yet. Starting with equal weights."
    changes = _weight_changes(prev_weights, weights)
    print(f"  {reasoning}")
    return weights, agent_scores, reasoning, changes


def meta_manager_node(state: TradingState, user_id: int) -> TradingState:
    # Meta scoring uses a 30-day lookback (~180 rows at 6 slots/day) plus
    # `_get_previous_weights` which scans backwards for the last non-zero
    # weight row. 200 most-recent rows covers both with comfortable margin.
    all_rows = load_history(user_id, limit=200)

    # Pull the latest meta run once: its `run_at` drives the rolling 7-day
    # gate, and it doubles as the cached-weights source on the skip path.
    last_run      = load_latest_meta_run(user_id)
    last_run_date = _last_meta_run_date(last_run)
    is_run_due    = _is_meta_run_due(last_run_date)

    # Within the 7-day window → reuse cached weights
    if not is_run_due:
        cached = _reuse_last_weights(all_rows, user_id, last_run)
        if cached:
            return cached
        # Nothing on record yet — fall through to cold start.

    label = "Cold start — no prior data" if last_run_date is None else "Scheduled retune (7-day rolling)"
    print(f"\n=== META-MANAGER: {label} — reviewing last {_LOOKBACK_DAYS} days ===")

    recent_rows  = _lookback_rows(all_rows)
    prev_weights = _get_previous_weights(all_rows)

    executed_trades = [
        r for r in recent_rows
        if r.get("execution_status") == "executed" and r.get("action") in ("BUY", "SELL")
    ]
    executed_in_window = len(executed_trades)

    print(f"  Window: last {_LOOKBACK_DAYS} days | {len(recent_rows)} rows | "
          f"{executed_in_window} executed trades")

    if executed_in_window == 0:
        # Genuine cold start — no trades to score from. Stay at equal weights.
        weights, agent_scores, reasoning, changes = _cold_start_result(prev_weights)
    else:
        # Math-based scoring → clamped weights. The LLM layer was removed —
        # weights come straight from agent directional accuracy.
        agent_scores = _score_agents(recent_rows)
        math_weights = _scores_to_weights(agent_scores)
        for name, data in agent_scores.items():
            print(f"  {name:10}: score={data['score']:+.2f} | {data['wins']}W/{data['losses']}L")

        weights   = _clamp_weights(math_weights)
        reasoning = (
            "Weights calculated from agent directional accuracy "
            f"scores over the last {_LOOKBACK_DAYS}-day lookback window."
        )

        changes = _weight_changes(prev_weights, weights)

    for c in changes:
        print(f"  {c}")
    print(f"  Final -> Market: {weights['market']:.0%} | News: {weights['news']:.0%} | "
          f"Economic: {weights['economic']:.0%} | OnChain: {weights.get('onchain', _EQUAL_WEIGHT):.0%}")

    # Risk calibration: tune action threshold + base position sizes from the
    # last meta run as starting point. Cold-start uses defaults.
    last_run = load_latest_meta_run(user_id)
    prev_threshold = (float(last_run["action_threshold"])
                      if last_run and last_run.get("action_threshold") is not None
                      else _DEFAULT_ACTION_THRESHOLD)
    prev_buy = (float(last_run["position_buy_pct"])
                if last_run and last_run.get("position_buy_pct") is not None
                else _DEFAULT_BUY_PCT_BASE)
    prev_sell = (float(last_run["position_sell_pct"])
                 if last_run and last_run.get("position_sell_pct") is not None
                 else _DEFAULT_SELL_PCT_BASE)

    if executed_in_window > 0:
        threshold, buy_base, sell_base, calib_reason = _calibrate_risk(
            executed_trades, prev_threshold, prev_buy, prev_sell,
        )
    else:
        threshold, buy_base, sell_base = prev_threshold, prev_buy, prev_sell
        calib_reason = "no trades yet — keeping previous risk settings"

    print(f"  Risk calibration: threshold={threshold:.0%} (was {prev_threshold:.0%}) | "
          f"buy_base={buy_base:.0%} (was {prev_buy:.0%}) | "
          f"sell_base={sell_base:.0%} (was {prev_sell:.0%})")
    print(f"  Calibration: {calib_reason}")

    position_base = {"buy_pct": buy_base, "sell_pct": sell_base}

    meta_report = {
        "lookback_days":        _LOOKBACK_DAYS,
        "executed_trades_seen": executed_in_window,
        "previous_weights":     prev_weights,
        "weights":               weights,
        "agent_scores":         agent_scores if (agent_scores or {}).get("market") else {},
        "weight_changes":       changes,
        "reasoning":            reasoning,
        "action_threshold":     threshold,
        "position_size_base":   position_base,
        "calibration_reason":   calib_reason,
    }

    result: TradingState = {
        "agent_weights":      weights,
        "action_threshold":   threshold,
        "position_size_base": position_base,
        "meta_report":        meta_report,
    }

    # Log this run as PENDING so the next trade picks it up.
    try:
        triggered_by = "cold_start" if last_run_date is None else "weekly"
        run_id = save_meta_run(result, user_id, triggered_by=triggered_by)
        print(f"  Logged meta_runs row #{run_id} (pending until next trade).")
    except Exception as e:
        print(f"  WARN: could not log meta_runs row: {e}")

    return result
