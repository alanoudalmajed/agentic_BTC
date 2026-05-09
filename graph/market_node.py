"""
Market Analysis Agent — LangGraph node.

INPUT  (from data layer):  90-day BTC OHLCV + indicators via fetch_market_window()
PROCESS:                   summarize → LLM prompt → parse response
OUTPUT (to TradingState):  market_signal, market_confidence, market_reasons
"""

import json
import pandas as pd
from data.market import fetch_market_window
from graph.state import TradingState
from graph.agent_helpers import run_signal_agent


# ── Volatility classifier ────────────────────────────────────────────────────

def classify_volatility(df: pd.DataFrame) -> tuple[str, float, float]:
    """
    Classify current market volatility from ATR-14.

    Returns: (regime, current_atr, avg_atr)
      regime is "high" if current ATR > 1.3× the 30-day average,
              "low"  if current ATR < 0.7× that average,
              "normal" otherwise.
    """
    if "atr_14" not in df.columns or df["atr_14"].dropna().empty:
        return "normal", 0.0, 0.0

    current_atr = float(df["atr_14"].iloc[-1])
    avg_atr     = float(df["atr_14"].tail(30).mean())
    if avg_atr <= 0:
        return "normal", current_atr, 0.0

    ratio = current_atr / avg_atr
    if ratio > 1.3:
        regime = "high"
    elif ratio < 0.7:
        regime = "low"
    else:
        regime = "normal"
    return regime, round(current_atr, 2), round(avg_atr, 2)


# ── Summarizer ────────────────────────────────────────────────────────────────

def summarize_window(df: pd.DataFrame) -> dict:
    """
    Compress 90-day DataFrame into a clean dict for the LLM.
    Cheaper and cleaner than sending all 90 raw rows.
    """
    current_price = float(df.iloc[-1]["close"])
    latest        = df.iloc[-1]

    last_7 = df.tail(7)[["date", "open", "high", "low", "close", "volume"]].copy()
    last_7 = last_7.astype({c: float for c in ["open", "high", "low", "close", "volume"]})
    last_7["date"] = last_7["date"].astype(str)

    # Golden/Death Cross: did SMA20 cross SMA50 in the last 5 days?
    recent     = df.tail(5)
    sma_cross  = "none"
    if recent["sma_20"].notna().all() and recent["sma_50"].notna().all():
        was_above  = recent["sma_20"].iloc[0]  > recent["sma_50"].iloc[0]
        is_above   = recent["sma_20"].iloc[-1] > recent["sma_50"].iloc[-1]
        if not was_above and is_above:
            sma_cross = "golden_cross"
        elif was_above and not is_above:
            sma_cross = "death_cross"

    return {
        "latest_date":    str(latest["date"]),
        "current_price":  round(current_price, 2),
        "return_90d_pct": round((current_price - float(df.iloc[0]["close"]))   / float(df.iloc[0]["close"])   * 100, 2),
        "return_30d_pct": round((current_price - float(df.iloc[-30]["close"])) / float(df.iloc[-30]["close"]) * 100, 2),
        "return_7d_pct":  round((current_price - float(df.iloc[-7]["close"]))  / float(df.iloc[-7]["close"])  * 100, 2),
        "rsi_14":         round(float(latest["rsi_14"]), 2) if pd.notna(latest["rsi_14"]) else None,
        "atr_14":         round(float(latest["atr_14"]), 2) if pd.notna(latest["atr_14"]) else None,
        "sma_20":         round(float(latest["sma_20"]), 2) if pd.notna(latest["sma_20"]) else None,
        "sma_50":         round(float(latest["sma_50"]), 2) if pd.notna(latest["sma_50"]) else None,
        "macd":           round(float(latest["macd"]), 2)        if pd.notna(latest["macd"])        else None,
        "macd_signal":    round(float(latest["macd_signal"]), 2) if pd.notna(latest["macd_signal"]) else None,
        "macd_hist":      round(float(latest["macd_hist"]), 2)   if pd.notna(latest["macd_hist"])   else None,
        "macd_cross":     (
            "bullish" if pd.notna(latest["macd"]) and pd.notna(latest["macd_signal"])
                      and float(latest["macd"]) > float(latest["macd_signal"])
            else "bearish" if pd.notna(latest["macd"]) and pd.notna(latest["macd_signal"])
            else "unknown"
        ),
        "avg_volume_7d":   round(float(df.tail(7)["volume"].mean()), 2),
        "avg_volume_30d":  round(float(df.tail(30)["volume"].mean()), 2),
        "volume_trend":    (
            "increasing" if df.tail(7)["volume"].mean() > df.tail(30)["volume"].mean()
            else "decreasing"
        ),
        "sma_cross":      sma_cross,
        "price_vs_sma20": (
            "above" if pd.notna(latest["sma_20"]) and current_price > float(latest["sma_20"])
            else "below" if pd.notna(latest["sma_20"])
            else "unknown"
        ),
        "price_vs_sma50": (
            "above" if pd.notna(latest["sma_50"]) and current_price > float(latest["sma_50"])
            else "below" if pd.notna(latest["sma_50"])
            else "unknown"
        ),
        "last_7_candles": last_7.round(2).to_dict(orient="records"),
    }


# ── Prompt builder ────────────────────────────────────────────────────────────

def build_market_prompt(summary: dict) -> str:
    """
    Build the Market agent's LLM prompt from a summarized indicator dict.
    Exposed as a standalone function so the backtester reuses the exact same
    prompt as production — no drift between live and historical replay.
    """
    return f"""
ROLE
You are an objective financial analyst. Analyze the 90 days of BTC price action,
momentum, and volume below and produce a directional call for the next 1–3
trading days. Anchor on `latest_date` as "now". Your output must reflect what
the data actually suggests — nothing else.

JUDGMENT PRINCIPLES
- Base every decision only on the provided indicators.
- Do not assume direction without evidence.
- Do not aim to be conservative; do not aim to be aggressive; do not balance
  outcomes for appearance.

DECISION
- Pick "bullish" or "bearish" based on the dominant evidence.
- If signals are mixed, choose the side with stronger support.
- Reflect uncertainty through lower confidence — not through hesitation in the call.

CONFIDENCE
Confidence must reflect how strong and consistent the signals are. Let it emerge
naturally from:
- signal strength
- agreement between indicators
- clarity of the setup

Strong agreement across multiple indicators IS strong evidence on its own — do
not under-rate confluence. When trend, momentum, and volume all point the same
direction, your confidence MUST be at least 0.70. When trend + momentum agree
without a contradicting indicator, confidence must be at least 0.65. Only weak
or contested setups belong in 0.40–0.55. Use the full range; do not cluster in
the middle when the data is actually clear.

INDICATOR REFERENCE
- sma_cross:        golden_cross = SMA20 crossed above SMA50 in last 5d
                    death_cross  = SMA20 crossed below SMA50 in last 5d
                    none         = no recent crossover
- MACD:             macd > macd_signal -> positive momentum; otherwise -> negative
- Price vs SMAs:    above both = uptrend structure; below both = downtrend
- RSI_14:           > 70 overbought; < 30 oversold; 30–70 neutral range
- Volume trend:     rising volume confirms a move; falling volume weakens it
- 7d / 30d returns: extended moves (>15% in 7d) historically precede reversals

REASONING (2–3 items)
Each reason must:
- be tied to a specific indicator value from the summary
- be clear and specific (not vague)
- not repeat another reason
- use direct language; avoid unnecessary hedging

SELF-CHECK (do this before emitting JSON)
- Is the decision fully supported by the data?
- Does the confidence match the actual strength of evidence?
- Am I introducing any bias or assumption beyond what the data shows?
If any answer is unclear, correct before finalizing.

OUTPUT (strict JSON only — no preamble, no fences, no trailing text)
{{
  "signal": "bullish" | "bearish",
  "confidence": <float in 0..1>,
  "reasons": ["...", "..."]
}}

DATA
{json.dumps(summary, indent=2)}
"""


# ── LangGraph Node ────────────────────────────────────────────────────────────

def market_analysis_node(state: TradingState) -> TradingState:
    backtest_date = state.get("backtest_date")
    label = f" (as of {backtest_date})" if backtest_date else ""
    print(f"\n=== MARKET NODE: Fetching data from Binance...{label} ===")

    try:
        window_df = fetch_market_window(for_date=backtest_date)
    except Exception as e:
        print(f"  ERROR: Market data fetch failed: {e}")
        return {
            "market_signal":         None,
            "market_confidence":     None,
            "market_reasons":        [f"Market data unavailable: {e}"],
            "btc_price_at_decision": None,
        }

    print(f"  Window: {window_df['date'].min()} -> {window_df['date'].max()} ({len(window_df)} days)")

    summary = summarize_window(window_df)
    print(f"  Current price: ${summary['current_price']:,.2f} | RSI: {summary['rsi_14']} | "
          f"vs SMA20: {summary['price_vs_sma20']} | vs SMA50: {summary['price_vs_sma50']}")

    prompt = build_market_prompt(summary)
    signal, confidence, reasons, raw, meta = run_signal_agent(prompt, "Market")

    # Market is the single source of truth for market facts (incl. volatility).
    vol_regime, atr_now, atr_avg = classify_volatility(window_df)
    print(f"  Volatility regime: {vol_regime} (ATR {atr_now:.2f} vs 30d avg {atr_avg:.2f})")

    return {
        "market_signal":            signal,
        "market_confidence":        confidence,
        "market_reasons":           reasons,
        "btc_price_at_decision":    summary["current_price"],
        "market_volatility_regime": vol_regime,
        "market_atr_14":            atr_now,
        "market_trace": {
            "source": "Binance OHLCV (90 days)",
            "input":  summary,
            "prompt": prompt,
            "raw":    raw,
            "meta":   meta,
        },
    }
