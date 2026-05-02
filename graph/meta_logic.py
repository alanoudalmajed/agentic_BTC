"""
Meta-Manager — pure scoring + calibration logic.

Extracted from `graph/meta_manager_node.py` so the backtest engine can replay
weekly weight evolution without an LLM call or DB access. Every function here
is pure: reads dicts/lists, returns dicts/lists. The node module re-imports
these names so `_score_agents`, `_scores_to_weights`, `_clamp_weights`,
`_get_previous_weights`, `_weight_changes`, etc. remain available at their
original import path for tests and api.py.

Out of scope (stays in `meta_manager_node.py`): DB-backed weight reuse
(`_reuse_last_weights`) and the LangGraph node entry point itself. The
LLM weight-picking layer was removed — final weights now come straight
from the math scoring (clamped).
"""

from datetime import datetime, timedelta, timezone

from config import (
    META_LOOKBACK_DAYS,
    WEIGHT_MIN as _WEIGHT_MIN, WEIGHT_MAX as _WEIGHT_MAX,
)

# ── Constants ────────────────────────────────────────────────────────────────

LOOKBACK_DAYS = META_LOOKBACK_DAYS
EQUAL_WEIGHT  = 1 / 4
AGENT_NAMES   = ("market", "news", "economic", "onchain")
# Meta-Manager retunes on a rolling 7-day interval driven by the most recent
# meta_runs.run_at — not a fixed weekday. See `_is_meta_run_due` in
# graph/meta_manager_node.py.

# ── Risk calibration constants ───────────────────────────────────────────────
# All three move together: strong performance loosens (lower threshold, larger
# size), weak performance tightens (higher threshold, smaller size).
DEFAULT_ACTION_THRESHOLD  = 0.60
ACTION_THRESHOLD_BOUNDS   = (0.55, 0.65)

DEFAULT_BUY_PCT_BASE      = 0.10
BUY_PCT_BASE_BOUNDS       = (0.05, 0.40)

DEFAULT_SELL_PCT_BASE     = 0.90
SELL_PCT_BASE_BOUNDS      = (0.50, 1.00)


# ── Pure scoring helpers ─────────────────────────────────────────────────────

def parse_weight(v) -> float:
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


def get_previous_weights(rows: list[dict]) -> dict | None:
    """Load weights from the most recent row. Renormalises so legacy 3-agent
    rows (where onchain == 0) still produce sane weights."""
    for row in reversed(rows):
        mw = parse_weight(row.get("market_weight"))
        nw = parse_weight(row.get("news_weight"))
        ew = parse_weight(row.get("economic_weight"))
        ow = parse_weight(row.get("onchain_weight"))
        total = mw + nw + ew + ow
        if total > 0:
            return {
                "market":   mw / total,
                "news":     nw / total,
                "economic": ew / total,
                "onchain":  ow / total,
            }
    return None


def score_agents(recent: list[dict]) -> dict:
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

    Divergence bonus (continuous):
      Among the agents that issued a signal, let `consensus_rate` be the
      fraction that got it right. Each correct agent's reward is multiplied
      by  multiplier = 1 + (1 - consensus_rate)  — i.e. the more lonely the
      correct call, the bigger the bonus, on a smooth ramp:
        1 of 4 correct → 1.75x
        2 of 4 correct → 1.50x
        3 of 4 correct → 1.25x
        4 of 4 correct → 1.00x  (full consensus, no bonus)

    Reward / penalty:
       +confidence × multiplier  matched the realised direction
       -confidence               wrong direction
       (no penalty for a missing signal — counted as `skips`)
    """
    agents = {name: {"score": 0.0, "wins": 0, "losses": 0, "skips": 0}
              for name in AGENT_NAMES}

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

    HORIZON_DAYS = 3
    MAX_GAP_DAYS = 14

    for i, (d_now, p_now, row) in enumerate(rows):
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
            continue

        market_went_up = p_future > p_now

        verdicts = {}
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

        # Continuous divergence multiplier: 1 + (1 - consensus_rate). Consensus
        # is measured over agents that ISSUED a signal (None verdicts excluded)
        # so a single skipped agent doesn't deflate the bonus for the rest.
        signals_issued = [v for v in verdicts.values() if v is not None]
        correct_count  = sum(1 for v in signals_issued if v is True)
        total_agents   = len(signals_issued)
        consensus_rate = correct_count / total_agents if total_agents > 0 else 1.0
        multiplier     = 1 + (1 - consensus_rate)

        for name, v in verdicts.items():
            if v is None:
                agents[name]["skips"] += 1
                continue
            conf = confs[name]
            if v:
                agents[name]["score"] += conf * multiplier
                agents[name]["wins"]  += 1
            else:
                agents[name]["score"] -= conf
                agents[name]["losses"] += 1

    for data in agents.values():
        data["trades"] = data["wins"] + data["losses"]

    return agents


def scores_to_weights(agent_scores: dict) -> dict:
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


def clamp_weights(w: dict) -> dict:
    """
    Enforce min/max bounds AND keep sum = 1.

    Naive "clamp then normalize" can re-break the bounds (e.g. clamping
    0.99 to 0.60 then dividing by a small total yields 0.67 again). We
    use water-filling: clamp first, then redistribute any deficit/surplus
    only to weights that still have room.
    """
    weights = {
        name: max(_WEIGHT_MIN, min(_WEIGHT_MAX, float(w.get(name, EQUAL_WEIGHT))))
        for name in AGENT_NAMES
    }

    for _ in range(10):
        total = sum(weights.values())
        diff  = 1.0 - total
        if abs(diff) < 1e-6:
            break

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


def renormalise_active(weights: dict, disabled: set[str]) -> dict:
    """
    Backtest helper — when one or more agents are permanently disabled
    (e.g. News in backtest, no historical news API), set their weight to
    exactly 0 and renormalise the others to sum to 1. Per the user
    decision: news_disabled_strategy = "renormalize_active_agents".

    `disabled` is a set of agent ids. Active agents keep their *relative*
    weights, just rescaled. If every agent ended up disabled (degenerate),
    return equal weights across the remaining names so downstream code
    doesn't divide by zero.
    """
    out: dict = {name: 0.0 for name in AGENT_NAMES}
    active_total = sum(
        float(weights.get(name, 0.0))
        for name in AGENT_NAMES if name not in disabled
    )
    if active_total <= 0:
        # Fall back to equal split across active agents.
        active = [n for n in AGENT_NAMES if n not in disabled]
        if not active:
            return out
        share = 1.0 / len(active)
        for name in active:
            out[name] = round(share, 4)
        return out

    for name in AGENT_NAMES:
        if name in disabled:
            out[name] = 0.0
        else:
            out[name] = round(float(weights.get(name, 0.0)) / active_total, 4)
    return out


def build_trade_summary(executed: list[dict]) -> list[dict]:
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


def weight_changes(prev: dict | None, curr: dict) -> list[str]:
    """Human-readable list of weight changes."""
    if not prev:
        return ["First weight assignment — no previous weights to compare."]
    changes = []
    for name in curr:
        delta = curr[name] - prev.get(name, EQUAL_WEIGHT)
        if abs(delta) < 0.005:
            changes.append(f"{name}: {curr[name]:.0%} (unchanged)")
        elif delta > 0:
            changes.append(f"{name}: {prev[name]:.0%} -> {curr[name]:.0%} +{delta:.0%}")
        else:
            changes.append(f"{name}: {prev[name]:.0%} -> {curr[name]:.0%} {delta:.0%}")
    return changes


# ── Risk calibration ─────────────────────────────────────────────────────────

def calibrate_risk(
    executed_trades: list[dict],
    prev_threshold: float,
    prev_buy: float,
    prev_sell: float,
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

    lo_t, hi_t = ACTION_THRESHOLD_BOUNDS
    lo_b, hi_b = BUY_PCT_BASE_BOUNDS
    lo_s, hi_s = SELL_PCT_BASE_BOUNDS

    weight = max(-1.0, min(1.0, (win_rate - 0.50) / 0.10))

    target_threshold = hi_t - (hi_t - lo_t) * (weight + 1) / 2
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


# ── Schedule helper ──────────────────────────────────────────────────────────

def lookback_rows(rows: list[dict]) -> list[dict]:
    """Return only the rows whose date falls within the configured lookback
    window. Pure aside from `now()`; backtest callers can substitute by
    pre-filtering before calling."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    return [r for r in rows if (r.get("date") or "") >= cutoff]
