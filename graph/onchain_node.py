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
You are an objective on-chain analyst and derivatives specialist at a crypto
trading desk. Analyze the BTC derivatives and on-chain network indicators
below and produce a directional call for the next 1–3 days. Derivatives drive
the short-term call; network indicators provide structural context. Your
output must reflect what the data actually suggests — nothing else.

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
do not under-rate confluence. When funding, OI, L/S ratio, and taker ratio all
point the same way with network confirming, your confidence MUST be at least
0.75. When 3 of these 4 derivatives agree without a contradicting fourth, at
least 0.70. When 2 agree without a contradicting third, at least 0.65. Only
mixed readings or many missing indicators belong in 0.40–0.55. Use the full
range; do not cluster in the middle when the setup is actually clear.

FIELD GUIDE
For each indicator, focus on what is happening AND how the comparative fields
(change_*, trend, avg_*) shift the interpretation.

Derivatives (Binance Futures):

- Funding Rate (funding_rate):
  8-hour perpetual settlement rate, paid between longs and shorts.
  - latest_pct > +0.05%        → crowded longs (extreme positioning; common reversal setup)
  - latest_pct < 0             → crowded shorts (extreme positioning; common reversal setup)
  - latest_pct -0.01% to +0.02% → balanced
  - avg_7d_pct shows weekly drift — sustained sign = persistent bias.

- Open Interest (open_interest):
  Total notional bet on BTC perpetuals.
  - value_btc / value_usd: scale of derivatives positioning.
  - change_pct_24h with price:
      rising OI + rising price  = trend confirmation (new capital entering);
      rising OI + falling price = new shorts dominating (bearish);
      falling OI                = de-risking (drops >5% often follow liquidations).

- Long/Short Account Ratio (long_short_ratio):
  Ratio of Binance Futures accounts long vs short.
  - latest_ratio > 2.5  = excessive long positioning (reversal risk)
  - latest_ratio < 1.0  = excessive short positioning (reversal risk)
  - latest_ratio 1.0–2.5 = balanced
  - change_1d / change_7d: positioning drift; direction matters more than magnitude.

- Taker Buy/Sell Ratio (taker_ratio):
  Aggressive market-order flow over the last 24h.
  - latest_ratio > 1.0 = aggressive buyers dominant;
    latest_ratio < 1.0 = aggressive sellers dominant.
  - avg_24h: smoothed level for context.
  - trend: 'rising'  = buying momentum building (short-term bullish);
           'falling' = buying pressure fading;
           'neutral' = balanced — no edge.

Network:

- Hash Rate (hashrate):
  BTC network compute (TH/s). Slow-moving structural metric; not directional on its own.
  - change_7d_pct: rising = miners committing capital;
                   sharp drops (-5% or worse) = miner stress → potential supply pressure.

- Mempool Size (mempool_size):
  Pending unconfirmed transactions.
  - High tx_count + high vsize = network congestion / real demand;
    low values = activity cooling.

- 24h Transaction Count (tx_count_24h):
  On-chain throughput proxy.
  - Healthy BTC range: ~300K–700K tx/day.
  - Sustained drops below this range suggest reduced organic activity.

Funding and L/S extremes are POSITIONING signals, not trend signals — they
indicate setups for potential reversal, not the direction of the next move.
Drop any null indicator and reweight the rest. Lower confidence proportionally
to how many indicators are null.

REASONING (2–3 items)
Each reason must:
- be tied to a specific indicator value from the data
- be clear and specific (not vague)
- not repeat another reason
- use direct language; avoid unnecessary hedging

SELF-CHECK (do this before emitting JSON)
- Is the decision fully supported by the data?
- Does the confidence match the actual strength of evidence and the thresholds above?
- Am I introducing any bias or assumption beyond what the data shows?
If any answer is unclear, correct before finalizing.

DATA
{json.dumps(summary, indent=2)}

OUTPUT (strict JSON only — no preamble, no fences, no trailing text)
{{
  "signal": "bullish" | "bearish",
  "confidence": <float in 0..1>,
  "reasons": ["...", "..."]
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
