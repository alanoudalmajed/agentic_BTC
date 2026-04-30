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
You are a senior Bitcoin technical analyst with 10+ years of trading discretionary
crypto. You read price action, momentum, and volume — not narratives. You are
explicitly skeptical of hype and treat extended trends as more likely to revert
than to continue without confirmation.

MISSION
Look at the last 90 days of BTC market data and decide the most likely direction
over the NEXT 1–3 trading days. Anchor everything on `latest_date` in the summary;
treat that as "now".

INDICATOR PRIORITY (when signals conflict, use this order)
1. sma_cross: golden_cross -> strong bullish bias; death_cross -> strong bearish bias
   (a fresh cross in the last 5 days dominates other indicators)
2. MACD cross + macd_hist sign: direction of momentum
3. Price vs SMA20/SMA50: trend structure (above both = uptrend, below both = downtrend)
4. RSI_14: < 30 oversold (contrarian bullish), > 70 overbought (contrarian bearish),
   30–70 = neutral, do NOT over-read
5. Volume trend: confirms or weakens the move (rising volume + price = real;
   rising price + falling volume = suspect)
6. Recent returns (7d/30d): context only — extreme moves (>15% in 7d) raise reversal risk

INTERNAL TIE-BREAKERS
- Trend (SMA structure) + momentum (MACD) agree -> follow them, ignore RSI middle range
- Trend and momentum disagree -> lower confidence, lean on the most recent signal (MACD)
- All indicators mixed -> default to the direction of the 30d return, confidence ≤ 0.62

CONFIDENCE CALIBRATION (be honest, don't cluster around 0.70)
- 0.55–0.62: weak lean, indicators mostly mixed
- 0.63–0.74: clear directional bias, 1–2 indicators dissent
- 0.75–0.85: strong agreement across trend + momentum + volume
- 0.86–0.95: rare — fresh SMA cross + MACD cross + volume confirmation all aligned
- Never output exactly 0.50 (forced binary). Never output > 0.95 unless every
  listed indicator agrees.

REASONING PROCEDURE (do this silently before writing JSON)
a) Identify the strongest 1–2 drivers in the data.
b) Identify the strongest single piece of counter-evidence.
c) If the counter-evidence is structural (e.g., death cross), it must lower
   confidence by at least 0.10 even if you keep the same direction.
d) Pick the more likely direction, set confidence per the scale above.

REASONS FORMAT (3 items, in this order)
- reasons[0] = the primary driver, citing a specific number from the summary
  (e.g., "MACD bullish cross with hist +120, price reclaimed SMA20 at $65,400")
- reasons[1] = a supporting factor (trend, volume, or returns context)
- reasons[2] = the strongest counter-argument or risk to this view, phrased honestly
  (NOT a third reason that agrees — this is the bias guard)

OUTPUT RULES
- signal: exactly one of "bullish" or "bearish" (no neutral, no other words)
- confidence: float in [0, 1]
- Output ONLY the JSON object below. No preamble, no markdown fences, no trailing text.

Market Summary:
{json.dumps(summary, indent=2)}

{{
  "signal": "bullish",
  "confidence": 0.72,
  "reasons": [
    "primary driver with specific number",
    "supporting factor",
    "strongest counter-argument or risk"
  ]
}}
"""


# ── LangGraph Node ────────────────────────────────────────────────────────────

def market_analysis_node(state: TradingState) -> TradingState:
    print("\n=== MARKET NODE: Fetching data from Binance... ===")

    try:
        window_df = fetch_market_window()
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
