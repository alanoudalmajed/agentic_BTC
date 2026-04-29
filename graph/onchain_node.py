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
You are a Bitcoin on-chain & derivatives analyst agent.

Analyze the following on-chain and derivatives indicators and return a trading signal for Bitcoin TODAY.
Indicators explained:

Derivatives (Binance Futures):
- Funding Rate (perpetual swaps): cost paid by longs to shorts every 8h.
    > Highly positive (> 0.05%) = over-leveraged longs, often a bearish reversal signal.
    > Negative                  = shorts dominant, contrarian bullish.
    > Near zero                  = balanced positioning.
- Open Interest (OI): total BTC value held in open contracts.
    > Rising OI + rising price = healthy uptrend.
    > Rising OI + falling price = bearish (shorts piling in).
- Long/Short Account Ratio: ratio of long accounts to short accounts.
    > > 2.5 = excessive bullishness, contrarian bearish.
    > < 1.0 = excessive bearishness, contrarian bullish.

On-chain Network:
- Hash rate: total computing power securing the network (TH/s).
    > Rising = miners committing capital, structurally bullish.
    > Sharp drop = miner capitulation, sometimes near cyclical bottoms.
- Mempool size: number of pending transactions waiting confirmation.
    > Rising = high demand for blockspace, network congestion (bullish activity).
    > Low    = low usage.
- 24h Transaction Count: total on-chain transactions in past 24h.
    > Rising = increasing user activity, demand growing.
    > Falling = activity cooling.

Rules:
- signal must be ONLY one of: bullish or bearish
- do NOT return neutral — if uncertain, pick the more likely direction and lower the confidence
- confidence must be a float between 0 and 1
- weigh derivatives indicators more heavily for short-term direction (next 1-3 days)
- weigh network indicators more for structural conviction
- if any indicator is null/missing, ignore it and weigh the rest

On-chain & Derivatives Data:
{json.dumps(summary, indent=2)}

Return ONLY valid JSON:
{{
  "signal": "bullish",
  "confidence": 0.65,
  "reasons": ["reason 1", "reason 2", "reason 3"]
}}
"""

    signal, confidence, reasons = run_signal_agent(prompt, "On-chain")

    return {
        "onchain_signal":     signal,
        "onchain_confidence": confidence,
        "onchain_reasons":    reasons,
    }
