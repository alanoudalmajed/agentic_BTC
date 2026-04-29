"""
Meta-Manager Agent — LangGraph node + scoring helpers (single module).

ONE responsibility: decide how much to trust each of the 4 signal agents
(produce `agent_weights`) and tune the action threshold + base position
sizes from recent performance.

Module layout (top → bottom):
  1. Imports + constants
  2. Pure scoring helpers   (_parse_weight, _get_previous_weights,
                             _score_agents, _scores_to_weights, _clamp_weights,
                             _build_trade_summary, _weight_changes, _llm_analyze)
  3. Risk calibration       (_calibrate_risk)
  4. Schedule helpers       (_lookback_rows, _is_meta_run_day)
  5. LangGraph entry point  (_reuse_last_weights, _cold_start_result,
                             meta_manager_node)

SCHEDULE:
  • Full review only on Fridays.
  • Other days reuse weights from the latest meta_runs row (or last trade).

Pipeline (Fridays):
  1. Score each agent on directional accuracy + divergence bonus
  2. LLM picks final weights (math fallback if it fails)
  3. Calibrate risk (action threshold + buy/sell base sizes) from win rate
"""

import json
from datetime import datetime, timedelta, timezone

from config import (
    call_claude,
    META_LOOKBACK_DAYS, META_MIN_TRADES_FOR_ADJUSTMENT,
    WEIGHT_MIN as _WEIGHT_MIN, WEIGHT_MAX as _WEIGHT_MAX,
)
from graph.state import TradingState
from graph.utils import parse_json_safely
from memory.trading_memory import (
    load_history, save_meta_run, load_latest_meta_run,
)

__all__ = [
    "meta_manager_node",
    "_lookback_rows", "_is_meta_run_day",
    "_score_agents", "_scores_to_weights", "_clamp_weights",
    "_get_previous_weights", "_weight_changes", "_build_trade_summary",
    "_llm_analyze", "_calibrate_risk",
    "_MIN_TRADES_FOR_ADJUSTMENT", "_LOOKBACK_DAYS", "_EQUAL_WEIGHT",
]

# ── Constants ────────────────────────────────────────────────────────────────

_LOOKBACK_DAYS             = META_LOOKBACK_DAYS
_MIN_TRADES_FOR_ADJUSTMENT = META_MIN_TRADES_FOR_ADJUSTMENT
_EQUAL_WEIGHT              = 1 / 4
_EQUAL                     = _EQUAL_WEIGHT
_AGENT_NAMES               = ("market", "news", "economic", "onchain")
_META_RUN_WEEKDAY          = 4   # Friday (Mon=0 ... Sun=6)

# ── Risk calibration constants ───────────────────────────────────────────────
# All three move together: strong performance loosens (lower threshold, larger
# size), weak performance tightens (higher threshold, smaller size).
_DEFAULT_ACTION_THRESHOLD  = 0.70
_ACTION_THRESHOLD_BOUNDS   = (0.60, 1.00)

_DEFAULT_BUY_PCT_BASE      = 0.10
_BUY_PCT_BASE_BOUNDS       = (0.05, 0.40)

_DEFAULT_SELL_PCT_BASE     = 0.90
_SELL_PCT_BASE_BOUNDS      = (0.50, 1.00)


# ─────────────────────────────────────────────────────────────────────────────
# 1) PURE SCORING HELPERS (formerly graph/meta_scoring.py)
# ─────────────────────────────────────────────────────────────────────────────

def _parse_weight(v) -> float:
    """Accept either the new REAL form (0.25) or the legacy "25.0%" string."""
    if v is None or v == "":
        return 0.0
    if isinstance(v, (int, float)):
        return float(v)
    try:
        s = str(v).strip().replace("%", "")
        n = float(s)
        # Legacy strings stored values like 25 (meaning 25%), not 0.25.
        return n / 100 if n > 1.0 else n
    except (ValueError, TypeError):
        return 0.0


def _get_previous_weights(rows: list[dict]) -> dict | None:
    """Load weights from the most recent row. Renormalises so legacy 3-agent
    rows (where onchain == 0) still produce sane weights."""
    for row in reversed(rows):
        mw = _parse_weight(row.get("market_weight"))
        nw = _parse_weight(row.get("news_weight"))
        ew = _parse_weight(row.get("economic_weight"))
        ow = _parse_weight(row.get("onchain_weight"))
        total = mw + nw + ew + ow
        if total > 0:
            return {
                "market":   mw / total,
                "news":     nw / total,
                "economic": ew / total,
                "onchain":  ow / total,
            }
    return None


def _score_agents(recent: list[dict]) -> dict:
    """
    Score each agent on (a) directional accuracy vs actual BTC movement and
    (b) divergence — being right when the rest of the panel got it wrong.

    Why not use trade P&L?
      P&L bundles signal quality with execution noise (slippage, timing,
      position size, gates that vetoed the call). An agent's job is to
      predict the market, not to land the trade. We therefore compare its
      signal against where BTC actually went a few days later.

    Forward window:
      For each historical row, look ~3 days into the future (using the next
      available trade row's btc_price) and compare to the row's own price.
      If no future row exists yet (too recent), skip — we can't grade what
      hasn't happened. Rows with bad / missing prices are skipped too.

    Divergence bonus:
      When N out of 4 agents got the call right, each correct agent's reward
      is multiplied by:
        N=1 (solo)         → 2.5x
        N=2 (close call)   → 1.5x
        N=3..4 (consensus) → 1.0x
      This stops the panel from collapsing into an echo chamber: the agent
      whose unique read saved the system gets remembered.

    Reward / penalty:
       +confidence × multiplier  matched the realised direction
       -confidence               wrong direction
       (no penalty for a missing signal — counted as `skips`)
    """
    agents = {name: {"score": 0.0, "wins": 0, "losses": 0, "skips": 0}
              for name in _AGENT_NAMES}

    # Pre-sort by date so the "look ahead 3 days" lookup is a forward scan.
    # Rows missing a date or btc_price can't be graded — drop them now.
    def _to_date(s):
        try:
            return datetime.strptime((s or "")[:10], "%Y-%m-%d")
        except (ValueError, TypeError):
            return None

    rows = []
    for r in recent:
        d = _to_date(r.get("date"))
        try:
            p = float(r.get("btc_price") or 0)
        except (ValueError, TypeError):
            p = 0
        if d is not None and p > 0:
            rows.append((d, p, r))
    rows.sort(key=lambda x: x[0])

    HORIZON_DAYS    = 3
    MAX_GAP_DAYS    = 14   # trading paused for >2 weeks → can't grade reliably

    for i, (d_now, p_now, row) in enumerate(rows):
        # Find the first future row whose date is ≥ HORIZON_DAYS later
        # AND ≤ MAX_GAP_DAYS later (otherwise we're comparing across a regime
        # change, which corrupts the signal).
        p_future = None
        for j in range(i + 1, len(rows)):
            d_fut, p_fut, _ = rows[j]
            gap = (d_fut - d_now).days
            if gap < HORIZON_DAYS:
                continue
            if gap > MAX_GAP_DAYS:
                break
            p_future = p_fut
            break
        if p_future is None:
            continue   # too recent or too far apart to grade

        market_went_up = p_future > p_now

        # First pass: collect each agent's correct/incorrect/skip status
        # without mutating scores, so we can compute the divergence
        # multiplier from the count of correct agents.
        verdicts = {}                 # name → True / False / None (skip)
        confs    = {}
        for name in agents:
            signal = (row.get(f"{name}_signal") or "").lower()
            if not signal:
                verdicts[name] = None
                continue
            try:
                conf = float(row.get(f"{name}_confidence") or 0.5)
            except (ValueError, TypeError):
                conf = 0.5
            agent_bullish = signal == "bullish"
            verdicts[name] = (agent_bullish == market_went_up)
            confs[name]    = conf

        correct_count = sum(1 for v in verdicts.values() if v is True)

        # Second pass: apply scores with the divergence multiplier
        for name, v in verdicts.items():
            if v is None:
                agents[name]["skips"] += 1
                continue
            conf = confs[name]
            if v:
                if   correct_count == 1: multiplier = 2.5
                elif correct_count == 2: multiplier = 1.5
                else:                    multiplier = 1.0
                agents[name]["score"] += conf * multiplier
                agents[name]["wins"]  += 1
            else:
                agents[name]["score"] -= conf
                agents[name]["losses"] += 1

    for data in agents.values():
        data["trades"] = data["wins"] + data["losses"]

    return agents


def _scores_to_weights(agent_scores: dict) -> dict:
    """Math fallback: shift negatives, normalize, clip, renormalize."""
    scores = {k: v["score"] for k, v in agent_scores.items()}
    min_score = min(scores.values())
    if min_score < 0:
        scores = {k: v - min_score + 0.01 for k, v in scores.items()}
    else:
        scores = {k: max(v, 0.01) for k, v in scores.items()}

    total      = sum(scores.values())
    normalized = {k: v / total for k, v in scores.items()}
    clipped    = {k: max(_WEIGHT_MIN, min(_WEIGHT_MAX, v)) for k, v in normalized.items()}
    clip_total = sum(clipped.values())
    return {k: round(v / clip_total, 4) for k, v in clipped.items()}


def _clamp_weights(w: dict) -> dict:
    """
    Enforce min/max bounds AND keep sum = 1.

    Naive "clamp then normalize" can re-break the bounds (e.g. clamping
    0.99 to 0.60 then dividing by a small total yields 0.67 again). We
    use water-filling: clamp first, then redistribute any deficit/surplus
    only to weights that still have room.
    """
    weights = {
        name: max(_WEIGHT_MIN, min(_WEIGHT_MAX, float(w.get(name, _EQUAL))))
        for name in _AGENT_NAMES
    }

    # Up to 10 redistribution passes — converges in 2-3 in practice.
    for _ in range(10):
        total = sum(weights.values())
        diff  = 1.0 - total
        if abs(diff) < 1e-6:
            break

        # Pick the agents that can still absorb the diff (have room).
        if diff > 0:
            adjustable = [k for k, v in weights.items() if v < _WEIGHT_MAX]
        else:
            adjustable = [k for k, v in weights.items() if v > _WEIGHT_MIN]
        if not adjustable:
            break

        share = diff / len(adjustable)
        for k in adjustable:
            weights[k] = max(_WEIGHT_MIN, min(_WEIGHT_MAX, weights[k] + share))

    return {k: round(v, 4) for k, v in weights.items()}


def _build_trade_summary(executed: list[dict]) -> list[dict]:
    """Compact trade summary for the LLM prompt."""
    summary = []
    for r in executed:
        try:
            pnl = float(r.get("pnl_usdt") or 0)
        except (ValueError, TypeError):
            pnl = 0.0
        summary.append({
            "date":                r.get("date"),
            "action":              r.get("action"),
            "pnl_usdt":            pnl,
            "market_signal":       r.get("market_signal"),
            "market_confidence":   r.get("market_confidence"),
            "news_signal":         r.get("news_signal"),
            "news_confidence":     r.get("news_confidence"),
            "economic_signal":     r.get("economic_signal"),
            "economic_confidence": r.get("economic_confidence"),
            "onchain_signal":      r.get("onchain_signal"),
            "onchain_confidence":  r.get("onchain_confidence"),
        })
    return summary


def _weight_changes(prev: dict | None, curr: dict) -> list[str]:
    """Human-readable list of weight changes."""
    if not prev:
        return ["First weight assignment — no previous weights to compare."]
    changes = []
    for name in curr:
        delta = curr[name] - prev.get(name, _EQUAL)
        if abs(delta) < 0.005:
            changes.append(f"{name}: {curr[name]:.0%} (unchanged)")
        elif delta > 0:
            changes.append(f"{name}: {prev[name]:.0%} -> {curr[name]:.0%} +{delta:.0%}")
        else:
            changes.append(f"{name}: {prev[name]:.0%} -> {curr[name]:.0%} {delta:.0%}")
    return changes


def _llm_analyze(agent_scores: dict, trade_summary: list[dict],
                 prev_weights: dict | None, math_weights: dict) -> dict:
    """Ask Claude to choose new agent weights given recent performance."""
    prompt = f"""You are the Meta-Manager of a Bitcoin trading system.
You supervise 4 AI agents that analyze BTC and produce trading signals:
- Market Agent:   technical analysis (RSI, MACD, SMA, volume)
- News Agent:     crypto news sentiment analysis
- Economic Agent: macro indicators (stocks, interest rates, inflation, M2)
- OnChain Agent:  derivatives + on-chain (funding, OI, long/short, hashrate, mempool, tx count)

Decide how much weight each agent should have (10%-60%, must sum to 100%).

## Agent Performance Scores (math baseline)
{json.dumps(agent_scores, indent=2)}

Scoring: signal compared to actual BTC price 3 days later. Solo correct calls
get a 2.5x bonus, near-solo (2 of 4) get 1.5x, consensus gets 1.0x. Wrong gets
-confidence flat.

## Recent Trade History
{json.dumps(trade_summary, indent=2)}

## Math-Based Suggested Weights
{json.dumps(math_weights)}

## Previous Weights
{json.dumps(prev_weights) if prev_weights else "None (first run)"}

## Your Analysis
- Which agent was most accurate and WHY?
- Which agent gave misleading signals and WHY?
- Are there patterns in when agents fail?

## Rules
- Each weight must be between 0.10 and 0.60
- All 4 weights must sum to 1.0

Return ONLY valid JSON:
{{
  "weights": {{"market": 0.30, "news": 0.20, "economic": 0.25, "onchain": 0.25}},
  "reasoning": "..."
}}"""

    text = call_claude(prompt)
    return parse_json_safely(text)


# ─────────────────────────────────────────────────────────────────────────────
# 2) RISK CALIBRATION
# ─────────────────────────────────────────────────────────────────────────────

def _calibrate_risk(executed_trades: list[dict],
                    prev_threshold: float, prev_buy: float, prev_sell: float
                    ) -> tuple[float, float, float, str]:
    """
    Adjust action threshold + base position sizes from recent performance.

    One driver — win rate — feeds a single proportional step toward a target.
    A target of 0.60 win rate means: at WR ≥ 0.60 we move toward more
    aggressive (lower threshold, larger sizes); at WR ≤ 0.40 we move toward
    more conservative (higher threshold, smaller sizes). The step size is
    capped at α=0.20 per week so weekly jumps stay gradual.

    Returns: (action_threshold, buy_pct, sell_pct, reasoning)
    """
    wins = sum(1 for r in executed_trades if (r.get("pnl_usdt") or 0) and float(r["pnl_usdt"]) > 0)
    win_rate = wins / len(executed_trades) if executed_trades else 0.5
    alpha    = 0.20

    # Per-direction bound midpoints used as targets.
    lo_t, hi_t = _ACTION_THRESHOLD_BOUNDS
    lo_b, hi_b = _BUY_PCT_BASE_BOUNDS
    lo_s, hi_s = _SELL_PCT_BASE_BOUNDS

    # weight ∈ [-1, +1]: positive ⇒ loosen, negative ⇒ tighten, ≈0 ⇒ stay.
    weight = max(-1.0, min(1.0, (win_rate - 0.50) / 0.10))

    # Threshold target slides between hi (cautious) and lo (bold) as weight goes -1..+1.
    target_threshold = hi_t - (hi_t - lo_t) * (weight + 1) / 2
    # Position-size targets slide between lo (cautious) and hi (bold).
    target_buy       = lo_b + (hi_b - lo_b) * (weight + 1) / 2
    target_sell      = lo_s + (hi_s - lo_s) * (weight + 1) / 2

    threshold = prev_threshold + alpha * (target_threshold - prev_threshold)
    buy_pct   = prev_buy       + alpha * (target_buy       - prev_buy)
    sell_pct  = prev_sell      + alpha * (target_sell      - prev_sell)

    threshold = round(max(lo_t, min(hi_t, threshold)), 3)
    buy_pct   = round(max(lo_b, min(hi_b, buy_pct)),   3)
    sell_pct  = round(max(lo_s, min(hi_s, sell_pct)),  3)

    reason = (f"win rate {win_rate:.0%} → weight {weight:+.2f}, "
              f"step α={alpha}; threshold {prev_threshold:.0%}→{threshold:.0%}, "
              f"buy {prev_buy:.0%}→{buy_pct:.0%}, sell {prev_sell:.0%}→{sell_pct:.0%}")
    return threshold, buy_pct, sell_pct, reason


# ─────────────────────────────────────────────────────────────────────────────
# 3) SCHEDULE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _lookback_rows(rows: list[dict]) -> list[dict]:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    return [r for r in rows if (r.get("date") or "") >= cutoff]


def _is_meta_run_day() -> bool:
    return datetime.now(timezone.utc).weekday() == _META_RUN_WEEKDAY


# ─────────────────────────────────────────────────────────────────────────────
# 4) LANGGRAPH ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

# Off-day skip path
def _reuse_last_weights(all_rows: list[dict], weekday: str, user_id: int) -> TradingState | None:
    """
    Non-Friday: reuse the user's latest meta_runs row (preferred — picks up
    forced runs) or their most recent trade row's weights. Returns None if
    nothing usable is on record yet.
    """
    pending = load_latest_meta_run(user_id)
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


# Cold-start path
def _cold_start_result(prev_weights, executed_in_window: int):
    weights = {name: _EQUAL_WEIGHT for name in _AGENT_NAMES}
    agent_scores = {name: None for name in _AGENT_NAMES}
    reasoning = (f"Insufficient trades ({executed_in_window} < "
                 f"{_MIN_TRADES_FOR_ADJUSTMENT}). Using equal weights.")
    changes = _weight_changes(prev_weights, weights)
    print(f"  {reasoning}")
    return weights, agent_scores, reasoning, changes


def meta_manager_node(state: TradingState, user_id: int) -> TradingState:
    today_dt   = datetime.now(timezone.utc)
    is_run_day = _is_meta_run_day()
    weekday    = today_dt.strftime("%A")

    all_rows = load_history(user_id)

    # Off-day → reuse cached weights
    if not is_run_day:
        cached = _reuse_last_weights(all_rows, weekday, user_id)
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

    if executed_in_window >= _MIN_TRADES_FOR_ADJUSTMENT:
        threshold, buy_base, sell_base, calib_reason = _calibrate_risk(
            executed_trades, prev_threshold, prev_buy, prev_sell,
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
        run_id = save_meta_run(result, user_id, triggered_by="weekly" if is_run_day else "cold_start")
        print(f"  Logged meta_runs row #{run_id} (pending until next trade).")
    except Exception as e:
        print(f"  WARN: could not log meta_runs row: {e}")

    return result
