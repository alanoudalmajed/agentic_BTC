"""
Trading Manager — LangGraph node.

INPUT  (from TradingState): signals from all 4 agents + dynamic weights from Meta-Manager
PROCESS:
  1. Risk gate            — cumulative-drawdown floor
  2. Conflict detection   — detect strong agent disagreement, flag as HOLD (Conflict)
  3. Combine signals      — weighted score using Meta-Manager weights
  4. Decide              — BUY / SELL / HOLD
  5. Execute             — place order + stop-loss on Binance
OUTPUT (to TradingState):  combined_score, action, action_confidence, action_reason,
                           execution_status, execution_details
"""

from graph.state import TradingState
from graph.risk_gate import check_risk_gates, STOP_LOSS_PCT
from memory.trading_memory import save_trade, load_history
from wallet.binance_executor import (
    get_balances, place_market_order, place_stop_loss_order, cancel_open_stop_orders,
)
from notifications.email_notify import send_trade_notification

# ── Decision thresholds — single, symmetric "directional confidence" bar ─────
# Configurable via env (see config.py). ACT_CONFIDENCE is the default action
# threshold; the Meta Agent can override it per state via `action_threshold`.
from config import ACT_CONFIDENCE, CONFLICT_THRESHOLD, MIN_ACTIVE_AGENTS

BUY_THRESHOLD  = 0.5 + ACT_CONFIDENCE / 2   # e.g. 0.85
SELL_THRESHOLD = 0.5 - ACT_CONFIDENCE / 2   # e.g. 0.15


def _thresholds_from_state(state: TradingState) -> tuple[float, float, float]:
    """Resolve (act_confidence, buy_threshold, sell_threshold) from the
    Meta-set `action_threshold` in state, falling back to the defaults."""
    raw = state.get("action_threshold")
    try:
        act = float(raw) if raw is not None else ACT_CONFIDENCE
    except (ValueError, TypeError):
        act = ACT_CONFIDENCE
    act = max(0.60, min(1.00, act))
    return act, 0.5 + act / 2, 0.5 - act / 2

# ── Position sizing (Meta sets the base; Manager refines with risk factors) ──
_AGENT_NAMES         = ("market", "news", "economic", "onchain")
_DEFAULT_BUY_PCT     = 0.10
_DEFAULT_SELL_PCT    = 0.90
_BUY_PCT_BOUNDS      = (0.05, 0.40)
_SELL_PCT_BOUNDS     = (0.50, 1.00)
_WIN_RATE_WINDOW     = 14


def _compute_position_size(state: TradingState, history: list[dict]) -> tuple[dict, str]:
    """
    Decide BUY/SELL position size based on three risk-aware factors:
      1. Recent win rate (last 14 executed trades)
      2. Volatility regime (from market_node output, NOT a separate fetch)
      3. Today's agent agreement on direction + confidence

    Consecutive-loss damping is intentionally NOT here — risk_gate already
    forces HOLD on loss streaks, so a size discount would never apply.
    Returns: (position_dict, human-readable reasoning string)
    """
    # Start from Meta-calibrated base if present, else fall back to defaults.
    base = state.get("position_size_base") or {}
    try:
        buy_pct  = float(base.get("buy_pct"))  if base.get("buy_pct")  is not None else _DEFAULT_BUY_PCT
        sell_pct = float(base.get("sell_pct")) if base.get("sell_pct") is not None else _DEFAULT_SELL_PCT
    except (ValueError, TypeError):
        buy_pct  = _DEFAULT_BUY_PCT
        sell_pct = _DEFAULT_SELL_PCT
    factors  = [f"Meta base: buy {buy_pct:.0%} / sell {sell_pct:.0%}"]

    # ── Factor 1: recent win rate
    executed = [r for r in history
                if r.get("execution_status") == "executed"
                and r.get("action") in ("BUY", "SELL")]
    recent = executed[-_WIN_RATE_WINDOW:]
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
    for name in _AGENT_NAMES:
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
        n_total     = len(_AGENT_NAMES)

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
    lo_b, hi_b = _BUY_PCT_BOUNDS
    lo_s, hi_s = _SELL_PCT_BOUNDS
    position = {
        "buy_pct":  round(max(lo_b, min(hi_b, buy_pct)),  2),
        "sell_pct": round(max(lo_s, min(hi_s, sell_pct)), 2),
    }
    return position, " | ".join(factors)


# ── Shared helper for HOLD/skip rows ─────────────────────────────────────────

def _save_hold_safely(result: dict, user_id: int) -> dict:
    """Persist a HOLD/skip row without corrupting today's executed trade.

    If today already has an executed BUY/SELL on record for this user we skip
    the save (would otherwise overwrite via INSERT OR REPLACE). Otherwise we
    snapshot the current wallet so cumulative P&L stays anchored to a real
    portfolio value rather than zero balances. We also backfill a live BTC
    price when the upstream agents didn't populate one — Meta's directional
    scorer skips rows with no price, so a missing price would silently keep
    the HOLD signals out of the trust-weight retune.
    """
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    rows = load_history(user_id)
    today_executed = any(
        r.get("date") == today
        and r.get("execution_status") == "executed"
        and r.get("action") in ("BUY", "SELL")
        for r in rows
    )

    if today_executed:
        print("  Skipping DB save — today's executed trade is already on record.")
        return result

    details = dict(result.get("execution_details") or {})
    if "balance_before" not in details or "balance_after" not in details:
        try:
            current = get_balances(user_id)
            details.setdefault("balance_before", current)
            details.setdefault("balance_after",  current)
        except Exception as bal_err:
            print(f"  WARNING: balance fetch failed ({bal_err}) — saving without snapshot.")
        result = {**result, "execution_details": details}

    # Backfill BTC price if the agents didn't set one (e.g. market node failed
    # to fetch candles). Without this, the row's btc_price is NULL and Meta's
    # scorer drops it from the directional-accuracy review.
    if not result.get("btc_price_at_decision"):
        try:
            import httpx
            r = httpx.get(
                "https://api.binance.com/api/v3/ticker/price",
                params={"symbol": "BTCUSDT"}, timeout=5,
            )
            r.raise_for_status()
            result = {**result, "btc_price_at_decision": float(r.json()["price"])}
        except Exception as price_err:
            print(f"  WARNING: BTC price fetch failed ({price_err}) — "
                  f"row will be saved without a price (Meta will skip it).")

    save_trade(result, user_id)
    return result


# ── Conflict Detector ─────────────────────────────────────────────────────────

def _detect_conflict(state: TradingState) -> tuple[bool, str]:
    """
    Detect strong disagreement between agents.

    Conflict = at least one agent bullish ≥ CONFLICT_THRESHOLD
               AND at least one agent bearish ≥ CONFLICT_THRESHOLD

    Returns: (conflict: bool, description: str)
    """
    bullish_agents = []
    bearish_agents = []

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
    Falls back to equal 33.3% if no weights provided.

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


# ── LangGraph Node ────────────────────────────────────────────────────────────

def trading_manager_node(state: TradingState, user_id: int, override: dict | None = None) -> TradingState:
    """
    Args:
        state:    TradingState from agents
        user_id:  the user this trade belongs to (scopes risk gate / wallet / DB)
        override: optional user override, e.g.
                  {"action": "BUY", "position_pct": 0.15}
    """

    # ── Step 1: Risk gate — cumulative drawdown floor ──
    passed, gate_reason, gate_summary = check_risk_gates(user_id)
    if not passed:
        reason = f"HOLD — Risk gate triggered. {gate_reason}"
        print(f"\n=== MANAGER: RISK GATE TRIGGERED ===")
        print(f"  Cumulative P&L : ${gate_summary['cumulative_pnl']:,.2f}")
        print(f"  Reason         : {gate_reason}")

        result = {
            **state,
            "combined_score":    0.0,
            "action":            "HOLD",
            "action_confidence": 0.0,
            "action_reason":     reason,
            "execution_status":  "skipped",
            "execution_details": {"reason": reason, "risk_gate": gate_summary},
        }
        return _save_hold_safely(result, user_id)

    # ── Step 2: Conflict detection ────────────────────────────────
    conflict, conflict_desc = _detect_conflict(state)

    # ── Step 3: Combine signals ───────────────────────────────────
    score, agent_summary = compute_combined_score(state)

    # ── Step 4: Decide ────────────────────────────────────────────
    # score is normalized [0, 1]: 0.5 = neutral, >0.5 = bullish, <0.5 = bearish
    print("\n=== MANAGER DECISION ===")

    # Resolve thresholds from Meta-set state (falls back to defaults).
    act_conf, buy_thr, sell_thr = _thresholds_from_state(state)

    if override:
        # User manual override
        action = override["action"]
        position_pct = override.get("position_pct", 0.10)
        auto_action = "BUY" if score >= buy_thr else "SELL" if score <= sell_thr else "HOLD"
        reason = (f"Manual {action} — user override at {position_pct:.0%} position size. "
                  f"System recommendation was {auto_action} (score {score:.0%}). "
                  f"{agent_summary}")
        print(f"  USER OVERRIDE: {action} at {position_pct:.0%}")
        print(f"  Original score: {score:.0%}")
    elif conflict:
        action = "HOLD"
        position_pct = None
        reason = f"HOLD (Conflict) — {conflict_desc}. {agent_summary}"
        print(f"  Conflict detected: {conflict_desc}")
        print(f"  Action : HOLD (Conflict)")

    elif score >= buy_thr:
        action = "BUY"
        position_pct = None
        reason = f"Score {score:.0%} ≥ {buy_thr:.0%} (bullish). {agent_summary}"

    elif score <= sell_thr:
        action = "SELL"
        position_pct = None
        reason = f"Score {score:.0%} ≤ {sell_thr:.0%} (bearish). {agent_summary}"

    else:
        action = "HOLD"
        position_pct = None
        reason = f"Score {score:.0%} in neutral zone ({sell_thr:.0%}–{buy_thr:.0%}). {agent_summary}"

    print(f"  Action : {action}")
    print(f"  Score  : {score:.0%} (0%=bearish, 50%=neutral, 100%=bullish)")
    print(f"  Agents : {agent_summary}")
    if state.get("market_volatility_regime"):
        print(f"  Volatility: {state['market_volatility_regime']}")
    if state.get("position_size_reasoning"):
        print(f"  Position reasoning: {state['position_size_reasoning'][:120]}")

    # ── Step 5: Execute ───────────────────────────────────────────
    if action == "HOLD":
        print("=== WALLET: No trade placed (HOLD) ===")
        result = {
            **state,
            "combined_score":    score,
            "action":            action,
            "action_confidence": score,
            "action_reason":     reason,
            "execution_status":  "skipped",
            "execution_details": {"reason": reason},
        }
        return _save_hold_safely(result, user_id)

    balances_before: dict | None = None
    try:
        balances_before = get_balances(user_id)
        print(f"\n=== WALLET: Balance before ===")
        print(f"  USDT : {balances_before['USDT']:,.2f}")
        print(f"  BTC  : {balances_before['BTC']:.6f}")

        if position_pct is not None:
            # User-specified position size
            if action == "BUY":
                amount = round(balances_before["USDT"] * position_pct, 2)
                print(f"  Position size  : {position_pct:.0%} of {balances_before['USDT']:.2f} USDT = {amount:.2f} USDT (manual)")
            else:
                amount = round(balances_before["BTC"] * position_pct, 6)
                print(f"  Position size  : {position_pct:.0%} of {balances_before['BTC']:.6f} BTC = {amount:.6f} BTC (manual)")
        else:
            # Position sizing computed here, using win-rate + volatility + today's agreement.
            pos, size_reasoning = _compute_position_size(state, load_history(user_id))
            print(f"  Position factors: {size_reasoning}")
            if action == "BUY":
                pct = pos["buy_pct"]
                amount = round(balances_before["USDT"] * pct, 2)
                print(f"  Position size  : {pct:.0%} of {balances_before['USDT']:.2f} USDT = {amount:.2f} USDT")
            else:
                pct = pos["sell_pct"]
                amount = round(balances_before["BTC"] * pct, 6)
                print(f"  Position size  : {pct:.0%} of {balances_before['BTC']:.6f} BTC = {amount:.6f} BTC")
            # Stash for save_trade.
            state = {**state, "position_size": pos, "position_size_reasoning": size_reasoning}

        # Cancel any leftover stop-losses from previous BUYs before opening
        # a new position or exiting the current one.
        cancelled = cancel_open_stop_orders(user_id)
        if cancelled:
            print(f"  Cancelled {len(cancelled)} stale stop-loss order(s): {cancelled}")

        print(f"\n=== WALLET: Placing {action} on Binance ===")
        order = place_market_order(side=action, amount=amount, user_id=user_id)

        balances_after = get_balances(user_id)
        print(f"\n=== WALLET: Balance after ===")
        print(f"  USDT : {balances_after['USDT']:,.2f}")
        print(f"  BTC  : {balances_after['BTC']:.6f}")
        print(f"  Order ID : {order.get('orderId')} | Status: {order.get('status')}")

        # ── Place protective stop-loss on every BUY ──────────────────────
        # If the SL fails we roll back the BUY (immediate market SELL of the
        # filled qty) instead of leaving the user with a naked long position.
        stop_loss_info = None
        if action == "BUY":
            fills      = order.get("fills") or []
            qty_filled = sum(float(f.get("qty", 0)) for f in fills)
            cost_total = sum(float(f.get("qty", 0)) * float(f.get("price", 0)) for f in fills)
            avg_fill   = (cost_total / qty_filled) if qty_filled > 0 else 0.0
            # Binance pays the maker/taker fee in BTC by default — subtract it
            # so the stop-loss never asks for more BTC than we actually own.
            fee_btc    = sum(float(f.get("commission", 0))
                             for f in fills if f.get("commissionAsset") == "BTC")
            qty_for_sl = max(0.0, qty_filled - fee_btc)

            if qty_for_sl > 0 and avg_fill > 0:
                stop_price = round(avg_fill * (1 - STOP_LOSS_PCT), 2)
                try:
                    sl_order = place_stop_loss_order(qty_for_sl, stop_price, user_id)
                    stop_loss_info = {
                        "order_id":   sl_order.get("orderId"),
                        "stop_price": stop_price,
                        "limit_price": round(stop_price * 0.998, 2),
                        "qty":        qty_for_sl,
                        "avg_fill":   round(avg_fill, 2),
                        "stop_pct":   STOP_LOSS_PCT,
                    }
                    print(f"  Stop-Loss : SELL @ ${stop_price:,.2f} ({STOP_LOSS_PCT:.0%} below avg fill ${avg_fill:,.2f})")
                    print(f"  SL Order  : {sl_order.get('orderId')}")
                except Exception as sl_err:
                    print(f"  ERROR: stop-loss failed ({sl_err}) — rolling back the BUY.")
                    rollback_info: dict | None = None
                    try:
                        rollback_order = place_market_order(
                            side="SELL", amount=qty_for_sl, user_id=user_id,
                        )
                        balances_after = get_balances(user_id)
                        rollback_info = {
                            "rolled_back": True,
                            "rollback_order_id": rollback_order.get("orderId"),
                        }
                        action = "HOLD"
                        reason = (f"Rolled back BUY — stop-loss failed ({sl_err}). "
                                  f"Sold {qty_for_sl} BTC to restore flat position.")
                    except Exception as rb_err:
                        # Unrecoverable — surface loudly and STOP. The user has
                        # an unprotected long; manual intervention required.
                        print(f"  CRITICAL: rollback ALSO failed: {rb_err}")
                        rollback_info = {"rolled_back": False, "rollback_error": str(rb_err)}
                        reason = (f"BUY executed but stop-loss AND rollback failed. "
                                  f"User holds unprotected position. "
                                  f"sl_err={sl_err} rb_err={rb_err}")
                    stop_loss_info = {"error": str(sl_err), **(rollback_info or {})}

        result = {
            **state,
            "combined_score":    score,
            "action":            action,
            "action_confidence": score,
            "action_reason":     reason,
            "execution_status":  "executed",
            "execution_details": {
                "order_id":       order.get("orderId"),
                "side":           order.get("side"),
                "status":         order.get("status"),
                "symbol":         order.get("symbol"),
                "amount":         amount,
                "position_pct":   position_pct,
                "balance_before": balances_before,
                "balance_after":  balances_after,
                "stop_loss":      stop_loss_info,
                "risk_gate":      gate_summary,
            },
        }
        save_trade(result, user_id)
        send_trade_notification(result)
        return result

    except Exception as e:
        print(f"\n=== WALLET ERROR: {e} ===")
        # Include balances if we managed to capture them — otherwise the saved
        # row would have portfolio=0 and pollute the cumulative P&L.
        err_details = {"error": str(e)}
        if balances_before is not None:
            err_details["balance_before"] = balances_before
            err_details["balance_after"]  = balances_before  # order didn't fill
        result = {
            **state,
            "combined_score":    score,
            "action":            action,
            "action_confidence": score,
            "action_reason":     reason,
            "execution_status":  "error",
            "execution_details": err_details,
        }
        save_trade(result, user_id)
        send_trade_notification(result)
        return result
