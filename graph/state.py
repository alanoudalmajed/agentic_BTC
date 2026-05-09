from datetime import date
from typing import TypedDict, Optional


class TradingState(TypedDict):

    # --- Backtest / time travel ---
    # Set ONLY by the backtest engine to pin the "now" of a historical replay.
    # Live pipeline leaves this None; data layers read this and route to
    # historical fetchers (no leakage of post-`backtest_date` data).
    backtest_date: Optional[date]

    # --- Agent 1: Market / Data Analysis ---
    market_signal:     Optional[str]        # "bullish" or "bearish"
    market_confidence: Optional[float]
    market_reasons:    Optional[list[str]]

    # --- Agent 2: News Analysis ---
    news_signal:     Optional[str]
    news_confidence: Optional[float]
    news_reasons:    Optional[list[str]]

    # --- Agent 3: Economic Analysis ---
    economic_signal:     Optional[str]
    economic_confidence: Optional[float]
    economic_reasons:    Optional[list[str]]

    # --- Agent 4: On-Chain & Derivatives Analysis ---
    onchain_signal:     Optional[str]
    onchain_confidence: Optional[float]
    onchain_reasons:    Optional[list[str]]

    # --- Shared price reference + market facts (set by market node) ---
    btc_price_at_decision:    Optional[float]   # BTC close price used for P&L calculation
    market_volatility_regime: Optional[str]     # "low" | "normal" | "high"
    market_atr_14:            Optional[float]   # current 14-period ATR

    # --- Meta-Manager: dynamic agent weights + risk calibration ---
    agent_weights:      Optional[dict]    # {market, news, economic, onchain} — sums to 1.0
    action_threshold:   Optional[float]   # min directional confidence to act (default 0.70, range 0.60–1.00)
    position_size_base: Optional[dict]    # {buy_pct, sell_pct} starting point set by Meta
    meta_report:        Optional[dict]    # weights + scores + reasoning, for UI

    # --- Trading Manager: position sizing it computed for this trade ---
    position_size:           Optional[dict]   # {buy_pct, sell_pct}
    position_size_reasoning: Optional[str]    # human-readable factors string

    # --- Trading Manager Decision + Execution ---
    combined_score:    Optional[float]   # weighted score (0–1) from all active agents
    action:            Optional[str]     # "BUY", "SELL", "HOLD"
    action_confidence: Optional[float]
    action_reason:     Optional[str]
    execution_status:  Optional[str]     # "executed", "skipped", "error"
    execution_details: Optional[dict]

    # --- Admin debug traces: {source, input, prompt, raw} per agent ---
    market_trace:   Optional[dict]
    news_trace:     Optional[dict]
    economic_trace: Optional[dict]
    onchain_trace:  Optional[dict]
