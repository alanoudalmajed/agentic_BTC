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
    from datetime import datetime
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
