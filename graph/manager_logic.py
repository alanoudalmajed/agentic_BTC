"""
Trading Manager — pure decision logic.

Extracted from `graph/manager_node.py` so the live pipeline AND the backtest
engine can both consume the same scoring / conflict / position-sizing rules
without dragging in the wallet / DB / Binance dependencies. Every function
here is pure: it reads from the `state` dict (and an optional `history` list)
and returns Python primitives. No I/O, no network, no LLM.

The node module re-imports these names so existing call-sites and tests
(`compute_combined_score`, `_detect_conflict`, etc.) keep working unchanged.
"""

from graph.state import TradingState
from config import ACT_CONFIDENCE, CONFLICT_THRESHOLD, MIN_ACTIVE_AGENTS

# ── Decision thresholds — single, symmetric "directional confidence" bar ─────
# Configurable via env (see config.py). ACT_CONFIDENCE is the default action
# threshold; the Meta Agent can override it per state via `action_threshold`.
BUY_THRESHOLD  = 0.5 + ACT_CONFIDENCE / 2   # e.g. 0.85
SELL_THRESHOLD = 0.5 - ACT_CONFIDENCE / 2   # e.g. 0.15


def resolve_thresholds(state: TradingState) -> tuple[float, float, float]:
    """Resolve (act_confidence, buy_threshold, sell_threshold) from the
    Meta-set `action_threshold` in state, falling back to the defaults."""
    raw = state.get("action_threshold")
    try:
        act = float(raw) if raw is not None else ACT_CONFIDENCE
    except (ValueError, TypeError):
        act = ACT_CONFIDENCE
    # Clamp to [0.55, 0.65]. Mirrors Meta-Manager's _ACTION_THRESHOLD_BOUNDS.
    # Caps any stale Meta override that could push the threshold above 0.65
    # (which would block BUY/SELL even when 4 agents clearly agree).
    act = max(0.55, min(0.65, act))
    return act, 0.5 + act / 2, 0.5 - act / 2


# ── Position sizing constants ────────────────────────────────────────────────
# Meta sets the base; this module refines with three risk-aware factors.
AGENT_NAMES         = ("market", "news", "economic", "onchain")
DEFAULT_BUY_PCT     = 0.10
DEFAULT_SELL_PCT    = 0.90
BUY_PCT_BOUNDS      = (0.05, 0.40)
SELL_PCT_BOUNDS     = (0.50, 1.00)
WIN_RATE_WINDOW     = 14


def compute_position_size(
    state: TradingState,
    history: list[dict],
) -> tuple[dict, str]:
    """
    Decide BUY/SELL position size based on three risk-aware factors:
      1. Recent win rate (last 14 executed trades)
      2. Volatility regime (from market_node output, NOT a separate fetch)
      3. Today's agent agreement on direction + confidence

    Consecutive-loss damping is intentionally NOT here — risk_gate already
    forces HOLD on loss streaks, so a size discount would never apply.

    Pure: reads `state` + `history` (a list of trade dicts), returns
    (position_dict, human-readable reasoning string). No DB access — the
    backtest engine passes its own simulated history; the live node passes
    the user's `load_history(user_id)`.
    """
    # Start from Meta-calibrated base if present, else fall back to defaults.
    base = state.get("position_size_base") or {}
    try:
        buy_pct  = float(base.get("buy_pct"))  if base.get("buy_pct")  is not None else DEFAULT_BUY_PCT
        sell_pct = float(base.get("sell_pct")) if base.get("sell_pct") is not None else DEFAULT_SELL_PCT
    except (ValueError, TypeError):
        buy_pct  = DEFAULT_BUY_PCT
        sell_pct = DEFAULT_SELL_PCT
    factors  = [f"Meta base: buy {buy_pct:.0%} / sell {sell_pct:.0%}"]

    # ── Factor 1: recent win rate
    executed = [r for r in history
                if r.get("execution_status") == "executed"
                and r.get("action") in ("BUY", "SELL")]
    recent = executed[-WIN_RATE_WINDOW:]
    if len(recent) >= 3:
        wins = sum(1 for r in recent if (r.get("pnl_usdt") or 0) and float(r["pnl_usdt"]) > 0)
        win_rate = wins / len(recent)
        if win_rate > 0.60:
            mult = min(1.10, 1 + (win_rate - 0.60) * 0.25)
            buy_pct  *= mult
            sell_pct *= mult
            factors.append(f"Win rate {win_rate:.0%} ({len(recent)} trades) -> +{(mult-1):.0%} size")
        elif win_rate < 0.40:
            mult = max(0.70, 1 - (0.40 - win_rate) * 0.75)
            buy_pct  *= mult
            sell_pct *= mult
            factors.append(f"Win rate {win_rate:.0%} ({len(recent)} trades) -> {(mult-1):.0%} size")
        else:
            factors.append(f"Win rate {win_rate:.0%} ({len(recent)} trades) -> no adjustment")
    else:
        factors.append(f"Win rate: only {len(recent)} trades, not enough for adjustment")

    # ── Factor 2: volatility regime (from market_node, single source of truth)
    regime = state.get("market_volatility_regime") or "normal"
    if regime == "high":
        buy_pct  *= 0.75
        sell_pct *= 0.75
        factors.append("High volatility -> -25% size")
    elif regime == "low":
        buy_pct  *= 1.10
        sell_pct *= 1.10
        factors.append("Low volatility -> +10% size")
    else:
        factors.append("Normal volatility -> no adjustment")

    # ── Factor 3: today's agent agreement (NOT yesterday's)
    signals, confs = [], []
    for name in AGENT_NAMES:
        sig = (state.get(f"{name}_signal") or "").lower()
        if not sig:
            continue
        try:
            conf = float(state.get(f"{name}_confidence") or 0)
        except (ValueError, TypeError):
            conf = 0.0
        signals.append(sig)
        confs.append(conf)

    if len(signals) >= 3:
        all_same    = len(set(signals)) == 1
        all_high    = all(c > 0.80 for c in confs)
        agree_count = max(signals.count("bullish"), signals.count("bearish"))
        n_total     = len(AGENT_NAMES)

        if all_same and all_high and len(signals) == n_total:
            buy_pct  *= 1.15
            sell_pct *= 1.15
            factors.append(f"All {n_total} agents agree ({signals[0]}) >80% conf -> +15% size")
        elif agree_count == len(signals) // 2 + 1:
            buy_pct  *= 0.90
            sell_pct *= 0.90
            factors.append(f"Only {agree_count}/{len(signals)} agents agree -> -10% size")
        else:
            factors.append("Agent agreement: mixed -> no adjustment")
    else:
        factors.append(f"Agent agreement: only {len(signals)} signals available")

    # ── Clamp
    lo_b, hi_b = BUY_PCT_BOUNDS
    lo_s, hi_s = SELL_PCT_BOUNDS
    position = {
        "buy_pct":  round(max(lo_b, min(hi_b, buy_pct)),  2),
        "sell_pct": round(max(lo_s, min(hi_s, sell_pct)), 2),
    }
    return position, " | ".join(factors)


# ── Conflict Detector ─────────────────────────────────────────────────────────

def detect_conflict(state: TradingState) -> tuple[bool, str]:
    """
    Detect strong disagreement between agents.

    Conflict = at least one agent bullish ≥ CONFLICT_THRESHOLD
               AND at least one agent bearish ≥ CONFLICT_THRESHOLD

    Returns: (conflict: bool, description: str)
    """
    bullish_agents: list[str] = []
    bearish_agents: list[str] = []

    checks = [
        ("Market",   state.get("market_signal"),   state.get("market_confidence")),
        ("News",     state.get("news_signal"),     state.get("news_confidence")),
        ("Economic", state.get("economic_signal"), state.get("economic_confidence")),
        ("OnChain",  state.get("onchain_signal"),  state.get("onchain_confidence")),
    ]

    for name, sig, conf in checks:
        if not sig or conf is None:
            continue
        if sig == "bullish" and conf >= CONFLICT_THRESHOLD:
            bullish_agents.append(f"{name} ({conf:.0%})")
        elif sig == "bearish" and conf >= CONFLICT_THRESHOLD:
            bearish_agents.append(f"{name} ({conf:.0%})")

    if bullish_agents and bearish_agents:
        desc = (f"Strong conflict — Bullish: {', '.join(bullish_agents)} "
                f"vs Bearish: {', '.join(bearish_agents)}")
        return True, desc

    return False, ""


# ── Signal Combiner ───────────────────────────────────────────────────────────

def compute_combined_score(state: TradingState) -> tuple[float, str]:
    """
    Combine signals from all active agents using dynamic weights from Meta-Manager.
    Falls back to equal 25% across all four agents if no weights provided.

    Raw score is in [-1, +1]:
      +1 = all agents strongly bullish
      -1 = all agents strongly bearish
       0 = neutral / agents cancel out

    Normalized to [0, 1]:  (raw + 1) / 2
      1.0  = max bullish
      0.5  = neutral
      0.0  = max bearish

    Returns: (normalized_score, summary_string)
    """
    eq = 1/4
    weights = state.get("agent_weights") or {
        "market": eq, "news": eq, "economic": eq, "onchain": eq
    }
    name_map = {
        "Market":   ("market_signal",   "market_confidence",   weights.get("market",   eq)),
        "News":     ("news_signal",     "news_confidence",     weights.get("news",     eq)),
        "Economic": ("economic_signal", "economic_confidence", weights.get("economic", eq)),
        "OnChain":  ("onchain_signal",  "onchain_confidence",  weights.get("onchain",  eq)),
    }

    active = []
    for display_name, (sig_key, conf_key, weight) in name_map.items():
        if state.get(sig_key) and state.get(conf_key) is not None:
            active.append((display_name, state[sig_key], state[conf_key], weight))

    if not active:
        return 0.5, "No active agents"

    # Need a minimum quorum before we trust the score, otherwise a single
    # surviving agent (e.g. only News parsed correctly) could carry the whole
    # decision after we renormalise weights — return neutral instead.
    if len(active) < MIN_ACTIVE_AGENTS:
        return 0.5, f"Only {len(active)}/{len(name_map)} agents active (need ≥ {MIN_ACTIVE_AGENTS}) — neutral"

    weighted_sum  = sum((1 if sig == "bullish" else -1) * conf * w for _, sig, conf, w in active)
    active_weight = sum(w for _, _, _, w in active)
    raw_score     = weighted_sum / active_weight          # [-1, +1]
    normalized    = (raw_score + 1) / 2                   # [0, 1]

    contributions = [f"{n}: {s} ({c:.0%} × {w:.0%})" for n, s, c, w in active]
    summary       = f"{len(active)}/{len(name_map)} agents active — {', '.join(contributions)}"

    return round(normalized, 4), summary


# ── Decision rule (final BUY / SELL / HOLD step) ─────────────────────────────

def decide_action(
    state: TradingState,
    score: float,
    conflict: bool,
    active_agents: int,
) -> tuple[str, str]:
    """
    Apply the final decision rule given a combined score, the conflict flag
    from `detect_conflict`, and the count of agents that produced a signal.
    Returns (action, reason).

    Mirrors the Trading Manager's gates without doing any I/O so the
    backtest engine can call this verbatim.
    """
    _, buy_thr, sell_thr = resolve_thresholds(state)

    if conflict:
        return "HOLD", "Conflict — at least two agents disagree above the threshold."
    if active_agents < MIN_ACTIVE_AGENTS:
        return "HOLD", (
            f"Only {active_agents} agent{'s' if active_agents != 1 else ''} "
            f"available (need ≥ {MIN_ACTIVE_AGENTS})."
        )
    if score >= buy_thr:
        return "BUY",  f"Score {score:.0%} ≥ BUY threshold {buy_thr:.0%}."
    if score <= sell_thr:
        return "SELL", f"Score {score:.0%} ≤ SELL threshold {sell_thr:.0%}."
    return "HOLD", (
        f"Score {score:.0%} between SELL ({sell_thr:.0%}) and BUY ({buy_thr:.0%}) — "
        f"no clear direction."
    )
