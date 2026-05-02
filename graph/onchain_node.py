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
ROLE
You are an objective financial analyst. Analyze the BTC derivatives and on-chain
network indicators below and produce a directional call for the next 1–3 days.
Derivatives drive the short-term call; network indicators provide structural
context. Your output must reflect what the data actually suggests — nothing else.

JUDGMENT PRINCIPLES
- Base every decision only on the provided indicators.
- Do not assume direction without evidence.
- Do not aim to be conservative; do not aim to be aggressive; do not balance
  outcomes for appearance.

DECISION
- Pick "bullish" or "bearish" based on the dominant evidence.
- If indicators are mixed, choose the side with stronger support.
- Reflect uncertainty through lower confidence — not through hesitation in the call.

CONFIDENCE
Confidence must reflect how strong and consistent the indicators are. Let it
emerge naturally from:
- magnitude of the leading readings (e.g., funding extremes, OI shifts)
- agreement between derivatives and network
- clarity of the directional setup

Strong agreement between derivatives and network IS strong evidence on its own —
do not under-rate confluence. When funding, OI, and L/S ratio all point the
same way with network confirming, your confidence MUST be at least 0.70. When
two derivatives indicators agree without a contradicting third, at least 0.65.
Only mixed readings or many missing indicators belong in 0.40–0.55. Use the
full range; do not cluster in the middle when the setup is actually clear.

INDICATOR REFERENCE
Derivatives (Binance Futures):
- Funding Rate (per 8h):
    > +0.05%         crowded longs (extreme positioning; common reversal setup)
    < 0              crowded shorts (extreme positioning; common reversal setup)
    -0.01% to +0.02% balanced
- Open Interest + price:
    rising OI + rising price   trend supported by new capital
    rising OI + falling price  new shorts dominating
    falling OI                 de-risking (direction ambiguous)
- Long/Short Account Ratio:
    > 2.5    excessive long positioning (reversal risk)
    < 1.0    excessive short positioning (reversal risk)
    1.0–2.5  balanced

Network:
- Hash Rate:                rising = miners committing capital;
                            sharp drop (>5% in a week) = miner stress
- Mempool size + 24h tx:    both rising = real demand; both falling = activity cooling

Funding and L/S extremes are positioning signals, not trend signals. Drop any
null indicator and reweight the rest.

REASONING (2–3 items)
Each reason must:
- be tied to a specific indicator value from the data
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
