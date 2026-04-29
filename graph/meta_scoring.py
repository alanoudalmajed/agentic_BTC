"""
Meta-Manager — agent scoring + LLM weight analysis.

Pure math + a single LLM call:
  - _score_agents()       : accuracy x confidence per agent (math baseline)
  - _scores_to_weights()  : normalize scores to weights (fallback if LLM fails)
  - _llm_analyze()        : ask Claude to choose final weights
  - _clamp_weights()      : enforce 10%-60% bounds, sum = 1
  - _get_previous_weights(): parse stored weight strings from DB
  - _weight_changes()     : human-readable delta description
  - _build_trade_summary(): compact trade history for the LLM prompt
"""

import json

from config import call_claude
from graph.utils import parse_json_safely

from config import WEIGHT_MIN as _WEIGHT_MIN, WEIGHT_MAX as _WEIGHT_MAX

_AGENT_NAMES = ("market", "news", "economic", "onchain")
_EQUAL       = 1 / 4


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
    Score each agent using accuracy x confidence over the lookback window.
      +confidence       : agent was right and trade made money
      -confidence * 0.5 : right direction but trade lost (slippage/timing)
      -confidence       : wrong direction
    """
    agents = {name: {"score": 0.0, "wins": 0, "losses": 0, "skips": 0}
              for name in _AGENT_NAMES}

    executed = [r for r in recent if r.get("execution_status") == "executed"
                and r.get("action") in ("BUY", "SELL")]

    for row in executed:
        action = row["action"]
        try:
            pnl = float(row.get("pnl_usdt") or 0)
        except (ValueError, TypeError):
            continue

        profitable    = pnl > 0
        action_is_buy = action == "BUY"

        for name in agents:
            signal = (row.get(f"{name}_signal") or "").lower()
            if not signal:
                agents[name]["skips"] += 1
                continue

            try:
                conf = float(row.get(f"{name}_confidence") or 0.5)
            except (ValueError, TypeError):
                conf = 0.5

            agent_bullish = signal == "bullish"
            direction_correct = (agent_bullish and action_is_buy) or \
                                (not agent_bullish and not action_is_buy)

            if direction_correct:
                if profitable:
                    agents[name]["score"] += conf
                    agents[name]["wins"]  += 1
                else:
                    agents[name]["score"] -= conf * 0.5
                    agents[name]["losses"] += 1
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

Scoring: +confidence for correct & profitable, -confidence*0.5 for correct & loss, -confidence for wrong direction.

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
