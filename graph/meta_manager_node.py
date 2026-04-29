"""
Meta-Manager Agent — LangGraph orchestrator.

ONE responsibility: decide how much to trust each of the 4 signal agents
(produce `agent_weights`). Position sizing, volatility detection, lessons,
and prompt overrides used to live here too — they have moved to the
node that actually owns each concern (trading_manager / market / risk_gate).

SCHEDULE:
  • Full review only on Fridays.
  • Other days reuse weights from the latest meta_runs row (or last trade).

Pipeline (Fridays):
  1. Score each agent (math)        — meta_scoring._score_agents
  2. LLM picks new weights          — meta_scoring._llm_analyze
  3. Math fallback if the LLM fails — meta_scoring._scores_to_weights
"""

from datetime import datetime, timedelta, timezone

from graph.state import TradingState
from memory.trading_memory import (
    load_history, save_meta_run, load_latest_meta_run,
)
from graph.meta_scoring import (
    _score_agents, _scores_to_weights, _clamp_weights,
    _get_previous_weights, _weight_changes, _build_trade_summary, _llm_analyze,
)

__all__ = [
    "meta_manager_node",
    "_lookback_rows", "_is_meta_run_day",
    "_score_agents", "_scores_to_weights", "_clamp_weights",
    "_get_previous_weights", "_weight_changes",
    "_MIN_TRADES_FOR_ADJUSTMENT", "_LOOKBACK_DAYS", "_EQUAL_WEIGHT",
]

# ── Constants ────────────────────────────────────────────────────────────────

from config import META_LOOKBACK_DAYS, META_MIN_TRADES_FOR_ADJUSTMENT

_LOOKBACK_DAYS             = META_LOOKBACK_DAYS
_MIN_TRADES_FOR_ADJUSTMENT = META_MIN_TRADES_FOR_ADJUSTMENT
_EQUAL_WEIGHT              = 1 / 4
_AGENT_NAMES               = ("market", "news", "economic", "onchain")
_META_RUN_WEEKDAY          = 4   # Friday (Mon=0 ... Sun=6)

# ── Risk calibration (Meta now also tunes these every Friday) ────────────────
# All three move together: strong performance loosens (lower threshold, larger
# size), weak performance tightens (higher threshold, smaller size).
_DEFAULT_ACTION_THRESHOLD  = 0.70
_ACTION_THRESHOLD_BOUNDS   = (0.60, 1.00)

_DEFAULT_BUY_PCT_BASE      = 0.10
_BUY_PCT_BASE_BOUNDS       = (0.05, 0.40)

_DEFAULT_SELL_PCT_BASE     = 0.90
_SELL_PCT_BASE_BOUNDS      = (0.50, 1.00)


def _calibrate_risk(agent_scores: dict, executed_trades: list[dict],
                    prev_threshold: float, prev_buy: float, prev_sell: float
                    ) -> tuple[float, float, float, str]:
    """
    Adjust the action threshold and base position sizes based on recent
    performance. Loosens when agents are right + portfolio is winning,
    tightens when they're wrong. Step size is capped per week so changes
    stay gradual.

    Returns: (action_threshold, buy_pct, sell_pct, reasoning)
    """
    # Average agent score (range roughly [-1, +1] from meta_scoring)
    valid_scores = [s.get("score") for s in (agent_scores or {}).values()
                    if isinstance(s, dict) and s.get("score") is not None]
    avg_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0.0

    # Win rate over the executed window
    wins = sum(1 for r in executed_trades if (r.get("pnl_usdt") or 0) and float(r["pnl_usdt"]) > 0)
    win_rate = wins / len(executed_trades) if executed_trades else 0.0

    # Step caps per week so we never jump more than these in one tune
    threshold = prev_threshold
    buy_pct   = prev_buy
    sell_pct  = prev_sell
    factors   = [f"avg agent score {avg_score:+.2f}, win rate {win_rate:.0%}"]

    # Strong: agents calling well AND portfolio winning → be bolder
    if avg_score > 0.30 and win_rate >= 0.60:
        threshold -= 0.05
        buy_pct   *= 1.10
        sell_pct  *= 1.05
        factors.append("strong → lowered threshold, +10% buy / +5% sell")
    # Weak: agents wrong OR portfolio losing → be cautious
    elif avg_score < -0.30 or win_rate < 0.40:
        threshold += 0.05
        buy_pct   *= 0.85
        sell_pct  *= 0.90
        factors.append("weak → raised threshold, -15% buy / -10% sell")
    else:
        factors.append("neutral → no calibration change")

    # Clamp to bounds
    lo_t, hi_t = _ACTION_THRESHOLD_BOUNDS
    lo_b, hi_b = _BUY_PCT_BASE_BOUNDS
    lo_s, hi_s = _SELL_PCT_BASE_BOUNDS
    threshold = round(max(lo_t, min(hi_t, threshold)), 3)
    buy_pct   = round(max(lo_b, min(hi_b, buy_pct)),   3)
    sell_pct  = round(max(lo_s, min(hi_s, sell_pct)),  3)

    return threshold, buy_pct, sell_pct, " | ".join(factors)


def _lookback_rows(rows: list[dict]) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    return [r for r in rows if (r.get("date") or "") >= cutoff]


def _is_meta_run_day() -> bool:
    return datetime.now(timezone.utc).weekday() == _META_RUN_WEEKDAY


# ── Off-day skip path ─────────────────────────────────────────────────────────

def _reuse_last_weights(all_rows: list[dict], weekday: str) -> TradingState | None:
    """
    Non-Friday: reuse the latest meta_runs row (preferred — picks up forced
    runs) or the most recent trade row's weights. Returns None if nothing
    usable is on record yet.
    """
    pending = load_latest_meta_run()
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

    reasoning = f"Meta runs weekly on Fridays. Today is {weekday}. Using {source}."

    print(f"\n=== META-MANAGER: Off-day ({weekday}) — reusing weights ===")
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
        "weight_changes":       [f"{weekday} — no changes (weekly review on Fridays)"],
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


# ── Cold-start path ──────────────────────────────────────────────────────────

def _cold_start_result(prev_weights, executed_in_window: int):
    weights = {name: _EQUAL_WEIGHT for name in _AGENT_NAMES}
    agent_scores = {name: None for name in _AGENT_NAMES}
    reasoning = (f"Insufficient trades ({executed_in_window} < "
                 f"{_MIN_TRADES_FOR_ADJUSTMENT}). Using equal weights.")
    changes = _weight_changes(prev_weights, weights)
    print(f"  {reasoning}")
    return weights, agent_scores, reasoning, changes


# ── LangGraph node ────────────────────────────────────────────────────────────

def meta_manager_node(state: TradingState) -> TradingState:
    today_dt   = datetime.now(timezone.utc)
    is_run_day = _is_meta_run_day()
    weekday    = today_dt.strftime("%A")

    all_rows = load_history()

    # Off-day → reuse cached weights
    if not is_run_day:
        cached = _reuse_last_weights(all_rows, weekday)
        if cached:
            return cached
        # Nothing on record yet — fall through to cold start.

    label = "Weekly review (Friday)" if is_run_day else "Cold start — no prior data"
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

    if executed_in_window < _MIN_TRADES_FOR_ADJUSTMENT:
        weights, agent_scores, reasoning, changes = _cold_start_result(
            prev_weights, executed_in_window,
        )
    else:
        # Step 1: math-based scoring (baseline for the LLM)
        agent_scores = _score_agents(recent_rows)
        math_weights = _scores_to_weights(agent_scores)
        for name, data in agent_scores.items():
            print(f"  {name:10}: score={data['score']:+.2f} | {data['wins']}W/{data['losses']}L")

        # Step 2: LLM picks final weights (math fallback if it fails)
        trade_summary = _build_trade_summary(executed_trades)
        try:
            print("  Sending performance data to LLM for weight analysis...")
            llm_result = _llm_analyze(agent_scores, trade_summary, prev_weights, math_weights)
            weights    = _clamp_weights(llm_result.get("weights", math_weights))
            reasoning  = llm_result.get("reasoning", "No reasoning provided.")
            print(f"  LLM reasoning: {reasoning[:150]}...")
        except Exception as e:
            print(f"  ERROR: LLM analysis failed: {e}. Using math-based weights.")
            weights   = math_weights
            reasoning = f"LLM unavailable ({e}). Using math-based weights."

        changes = _weight_changes(prev_weights, weights)

    for c in changes:
        print(f"  {c}")
    print(f"  Final -> Market: {weights['market']:.0%} | News: {weights['news']:.0%} | "
          f"Economic: {weights['economic']:.0%} | OnChain: {weights.get('onchain', _EQUAL_WEIGHT):.0%}")

    # Risk calibration: tune action threshold + base position sizes from the
    # last meta run as starting point. Cold-start uses defaults.
    last_run = load_latest_meta_run()
    prev_threshold = (float(last_run["action_threshold"])
                      if last_run and last_run.get("action_threshold") is not None
                      else _DEFAULT_ACTION_THRESHOLD)
    prev_buy = (float(last_run["position_buy_pct"])
                if last_run and last_run.get("position_buy_pct") is not None
                else _DEFAULT_BUY_PCT_BASE)
    prev_sell = (float(last_run["position_sell_pct"])
                 if last_run and last_run.get("position_sell_pct") is not None
                 else _DEFAULT_SELL_PCT_BASE)

    if executed_in_window >= _MIN_TRADES_FOR_ADJUSTMENT:
        threshold, buy_base, sell_base, calib_reason = _calibrate_risk(
            agent_scores, executed_trades, prev_threshold, prev_buy, prev_sell,
        )
    else:
        threshold, buy_base, sell_base = prev_threshold, prev_buy, prev_sell
        calib_reason = "cold start — using defaults"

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
        run_id = save_meta_run(result, triggered_by="weekly" if is_run_day else "cold_start")
        print(f"  Logged meta_runs row #{run_id} (pending until next trade).")
    except Exception as e:
        print(f"  WARN: could not log meta_runs row: {e}")

    return result
