"""
On-Chain Analysis Agent — LangGraph node.

INPUT  (from data layer):  On-chain + derivatives indicators via fetch_onchain_indicators()
PROCESS:                   format summary → LLM prompt → parse response
OUTPUT (to TradingState):  onchain_signal, onchain_confidence, onchain_reasons
"""

import json
from data.onchain import fetch_onchain_indicators
from graph.state import TradingState
from graph.agent_helpers import run_signal_agent


# ── LangGraph Node ────────────────────────────────────────────────────────────

def onchain_analysis_node(state: TradingState) -> TradingState:
    print("\n=== ON-CHAIN NODE: Fetching derivatives + network indicators... ===")

    try:
        summary = fetch_onchain_indicators()
    except Exception as e:
        print(f"  ERROR: On-chain data fetch failed: {e}")
        return {
            "onchain_signal":     None,
            "onchain_confidence": None,
            "onchain_reasons":    [f"On-chain data unavailable: {e}"],
        }

    if all(v is None for v in summary.values()):
        print("  All on-chain indicators failed — skipping signal")
        return {
            "onchain_signal":     None,
            "onchain_confidence": None,
            "onchain_reasons":    ["No on-chain indicators available"],
        }

    prompt = f"""
You are a senior on-chain and derivatives analyst who reads BTC positioning,
leverage, and network health for a living. You are explicitly contrarian on
crowded positioning: extreme funding and lopsided long/short ratios are
reversal signals, not trend signals. You distinguish short-term flow from
structural network health.

MISSION
Analyze derivatives + on-chain indicators below and decide the more likely BTC
direction. Derivatives drive the NEXT 1–3 days; network indicators give
structural conviction over a longer horizon — combine both, but weight
derivatives more for the short-term call.

INDICATOR PRIORITY (when signals conflict)
Derivatives (short-term, weight HIGHER):
1. Funding Rate
   - > +0.05% per 8h = crowded longs, contrarian BEARISH
   - Negative = crowded shorts, contrarian BULLISH
   - Near zero (-0.01% to +0.02%) = balanced, no edge
2. Open Interest (OI) + price action
   - Rising OI + rising price = healthy uptrend, bullish
   - Rising OI + falling price = shorts building, bearish
   - Falling OI = de-risking, ambiguous (lower confidence)
3. Long/Short Account Ratio
   - > 2.5 = excessive bullishness, contrarian bearish
   - < 1.0 = excessive bearishness, contrarian bullish
   - 1.0–2.5 = neutral, no edge

Network (structural, weight LOWER for short-term):
4. Hash Rate
   - Rising = miners committing capital, structurally bullish
   - Sharp drop (>5% week) = miner stress, structurally bearish
5. Mempool size + 24h tx count
   - Both rising = real demand, bullish confirmation
   - Both falling = activity cooling, mild bearish

INTERNAL TIE-BREAKERS
- Funding extreme (very high or very low) overrides Long/Short ratio
- If derivatives say bearish but hash rate is rising strongly, lower confidence
  by 0.05–0.10 but keep the derivatives direction (short-term wins)
- If indicators are missing (null), drop them silently and reweight; if more
  than half are missing, cap confidence at 0.62
- All derivatives flat + network flat -> pick the direction of the most recent
  funding sign, confidence ≤ 0.60

CONFIDENCE CALIBRATION (be honest, don't cluster around 0.70)
- 0.55–0.62: indicators mixed, or many missing
- 0.63–0.74: clear derivatives signal, network neutral or mildly aligned
- 0.75–0.85: derivatives + network both aligned
- 0.86–0.95: rare — extreme funding/ratio reversal setup with network confirmation
- Never output exactly 0.50.

REASONING PROCEDURE (do this silently before writing JSON)
a) Read derivatives first: what is positioning saying for the next 1–3 days?
b) Read network: does it confirm or contradict?
c) Identify the strongest counter-evidence to your read.
d) Apply contrarian discipline: if funding or L/S ratio is extreme, your
   signal should usually be against the crowd, not with it.
e) Pick the more likely direction; set confidence per the scale.

REASONS FORMAT (3 items, in this order)
- reasons[0] = the dominant derivatives read, citing the actual number
  (e.g., "Funding +0.08% per 8h with L/S ratio at 2.8 — crowded longs, reversal risk")
- reasons[1] = network confirmation OR a second derivatives factor (OI, price)
- reasons[2] = the strongest counter-signal or unresolved risk
  (NOT a third aligned point — this is the bias guard)

OUTPUT RULES
- signal: exactly one of "bullish" or "bearish" (no neutral, no other words)
- confidence: float in [0, 1]
- Output ONLY the JSON object below. No preamble, no markdown fences, no trailing text.

On-chain & Derivatives Data:
{json.dumps(summary, indent=2)}

{{
  "signal": "bullish",
  "confidence": 0.65,
  "reasons": [
    "dominant derivatives read with specific number",
    "network confirmation or second derivatives factor",
    "strongest counter-signal or risk"
  ]
}}
"""

    signal, confidence, reasons, raw, meta = run_signal_agent(prompt, "On-chain")

    return {
        "onchain_signal":     signal,
        "onchain_confidence": confidence,
        "onchain_reasons":    reasons,
        "onchain_trace": {
            "source": "Binance Futures + on-chain APIs",
            "input":  summary,
            "prompt": prompt,
            "raw":    raw,
            "meta":   meta,
        },
    }
