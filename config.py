"""
Project-wide configuration.

Single source of truth for: model name, trading symbol, Anthropic client.
Anything users may want to tune lives here so we never grep across files.
"""

import os
from functools import lru_cache

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# ── Models (split agents vs meta-side narrative for cost/quality tradeoff) ──
# Specialized agents do narrow, single-source analysis with a strict JSON
# contract → Sonnet 4.6 is the right tier (≈5× cheaper than Opus, same JSON
# fidelity). The meta-side analytical review (rolling 7-day cadence) reasons
# across many trades and benefits from Opus 4.7. Both env-driven so ops can
# A/B without redeploying.
AGENT_MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-4-6")
META_MODEL  = os.getenv("META_MODEL",  "claude-opus-4-7")

# Backward-compat alias. Older imports may still reference MODEL_NAME; keep
# it pointing at the meta model so any unmigrated call site falls back to
# the more capable tier rather than silently downgrading.
MODEL_NAME = META_MODEL

# ── Trading symbol (Binance perpetual / spot pair)
TRADING_SYMBOL = "BTCUSDT"

# ── Default token cap per LLM call. Big enough for a multi-paragraph
# meta-review or a long JSON `reasons` array; tuneable per call site.
DEFAULT_MAX_TOKENS = 4096


# ── Trading risk knobs (env-overridable so ops can tune without code changes) ─
def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# Risk gate (used by graph/risk_gate.py). Per-user daily limits were removed;
# the only remaining hard floor is the cumulative-drawdown gate.
DRAWDOWN_LIMIT_USDT   = _env_float("DRAWDOWN_LIMIT_USDT",   -300.0)
STOP_LOSS_PCT         = _env_float("STOP_LOSS_PCT",         0.03)

# Trading manager thresholds (used by graph/manager_node.py)
# ACT_CONFIDENCE drives BUY_THRESHOLD = 0.5 + ACT/2 and SELL_THRESHOLD = 0.5 - ACT/2.
# Lowered from 0.70 -> 0.60 so when all 4 agents agree at moderate-to-strong
# confidence (~0.65–0.75), the combined score crosses the action threshold
# (BUY at 0.80) instead of getting stuck in HOLD just below 0.85.
ACT_CONFIDENCE     = _env_float("ACT_CONFIDENCE",     0.60)
CONFLICT_THRESHOLD = _env_float("CONFLICT_THRESHOLD", 0.70)
MIN_ACTIVE_AGENTS  = _env_int("MIN_ACTIVE_AGENTS",    3)

# Meta-Manager (used by graph/meta_manager_node.py)
META_LOOKBACK_DAYS = _env_int("META_LOOKBACK_DAYS", 30)
WEIGHT_MIN         = _env_float("WEIGHT_MIN", 0.10)
WEIGHT_MAX         = _env_float("WEIGHT_MAX", 0.60)

# Binance (used by wallet/binance_executor.py)
MIN_NOTIONAL_USDT = _env_float("MIN_NOTIONAL_USDT", 10.0)


# ── Sample-size floors for dashboard performance metrics ─────────────────────
# A user with 2 closed trades doesn't have a statistically meaningful win
# rate; rendering "Win rate 0%" next to "Annualized --" implies one is real
# and the other isn't. Below the floor, the API returns null with a reason
# field so the UI can render "— (N=2, need 5)" instead of a misleading zero.
# Tune via env without code changes when we accumulate more data and want to
# loosen the gates.
MIN_SAMPLES: dict[str, int] = {
    "win_rate":          _env_int("MIN_SAMPLES_WIN_RATE",          5),
    "sharpe":            _env_int("MIN_SAMPLES_SHARPE",            20),
    "annualized_return": _env_int("MIN_SAMPLES_ANNUALIZED_RETURN", 30),
    "max_drawdown":      _env_int("MIN_SAMPLES_MAX_DRAWDOWN",      5),
    "avg_hold_time":     _env_int("MIN_SAMPLES_AVG_HOLD_TIME",     3),
}


@lru_cache(maxsize=1)
def get_anthropic_client() -> Anthropic:
    """Return a singleton Anthropic client (cached for the process lifetime)."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY is missing. Add it to your .env file:\n"
            "    ANTHROPIC_API_KEY=sk-ant-..."
        )
    return Anthropic(api_key=api_key)


def call_claude(
    prompt: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    model: str | None = None,
) -> str:
    """
    Send a single prompt to Claude and return the response text.

    `model` selects between AGENT_MODEL (Sonnet) and META_MODEL (Opus). When
    omitted, falls back to AGENT_MODEL — the cheaper tier — so any new call
    site has to opt into the expensive model deliberately.
    """
    text, _ = call_claude_with_meta(prompt, max_tokens, model=model)
    return text


def call_claude_with_meta(
    prompt: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    model: str | None = None,
) -> tuple[str, dict]:
    """
    Same call as `call_claude`, but also returns operational metadata captured
    around the SDK round-trip. Lets the admin "Agent Inspector" surface
    latency / model / token counts without callers having to instrument every
    site themselves.

    Returns (text, meta) where meta = {
        "model": "claude-sonnet-4-6",
        "latency_ms": 1234,
        "tokens_in":  321,
        "tokens_out": 145,
        "max_tokens": 1024,
        "stop_reason": "end_turn"  # whatever the SDK emits
    }
    """
    import time
    selected_model = model or AGENT_MODEL
    client = get_anthropic_client()
    t0 = time.perf_counter()
    response = client.messages.create(
        model      = selected_model,
        max_tokens = max_tokens,
        messages   = [{"role": "user", "content": prompt}],
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)

    text = ""
    for block in response.content:
        if block.type == "text":
            text = block.text
            break

    # `usage` and `model` are guaranteed by the Anthropic SDK; wrap in getattr
    # to stay tolerant of future SDK shape changes (e.g. mock responses in tests).
    usage = getattr(response, "usage", None)
    meta = {
        "model":       getattr(response, "model", selected_model),
        "latency_ms":  latency_ms,
        "tokens_in":   getattr(usage, "input_tokens", None)  if usage else None,
        "tokens_out":  getattr(usage, "output_tokens", None) if usage else None,
        "max_tokens":  max_tokens,
        "stop_reason": getattr(response, "stop_reason", None),
    }
    return text, meta
