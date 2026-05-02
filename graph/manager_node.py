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

# ── Pure decision logic (shared with backtest engine) ────────────────────────
# All scoring / conflict / position-sizing rules live in `graph.manager_logic`
# so the backtest can apply identical decisions without importing wallet or
# DB code. We re-bind the names below so existing call-sites and tests
# (`compute_combined_score`, `_detect_conflict`, BUY_THRESHOLD, …) keep
# working unchanged.
from config import ACT_CONFIDENCE, CONFLICT_THRESHOLD, MIN_ACTIVE_AGENTS
from graph.manager_logic import (
    BUY_THRESHOLD, SELL_THRESHOLD,
    resolve_thresholds       as _thresholds_from_state,
    compute_position_size    as _compute_position_size,
    detect_conflict          as _detect_conflict,
    compute_combined_score,
    AGENT_NAMES              as _AGENT_NAMES,
    DEFAULT_BUY_PCT          as _DEFAULT_BUY_PCT,
    DEFAULT_SELL_PCT         as _DEFAULT_SELL_PCT,
    BUY_PCT_BOUNDS           as _BUY_PCT_BOUNDS,
    SELL_PCT_BOUNDS          as _SELL_PCT_BOUNDS,
    WIN_RATE_WINDOW          as _WIN_RATE_WINDOW,
)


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

    # Only need recent rows to find a "today_executed" — limit keeps this
    # query bounded as history grows.
    rows = load_history(user_id, limit=200)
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

        # ── Layer 2 SELL gate ────────────────────────────────────────
        # Before any SELL, confirm DB SUM(open_qty) matches Binance's live
        # BTC. If they diverge, FIFO would consume phantom BTC (or, worse,
        # try to sell BTC the user doesn't actually have). Block the SELL
        # with a clear reason and surface it as 'skipped'. Reusing the
        # `balances_before["BTC"]` we just fetched — no extra API call.
        # Layer 1 prevents most divergence at write time; Layer 2 catches
        # the testnet-revert / between-trades case (which row #7 hit).
        if action == "SELL":
            from memory.trading_memory import reconcile_open_qty
            recon = reconcile_open_qty(user_id, balances_before.get("BTC", 0.0))
            if recon:
                gate_reason = (
                    f"SELL blocked — open positions out of sync with wallet. "
                    f"Recorded open: {recon['sum_open_qty']} BTC, "
                    f"Binance shows: {recon['live_btc']} BTC, "
                    f"diff: {recon['diff_btc']:+.8f} BTC. "
                    f"Reconcile via /api/reconcile/btc before trading again."
                )
                print(f"\n=== MANAGER: SELL BLOCKED BY RECONCILIATION GATE ===")
                print(f"  {gate_reason}")
                result = {
                    **state,
                    "combined_score":    score,
                    "action":            "HOLD",   # downgrade — no order placed
                    "action_confidence": score,
                    "action_reason":     gate_reason,
                    "execution_status":  "skipped",
                    "execution_details": {
                        "reason":         gate_reason,
                        "gate":           "reconciliation",
                        "reconciliation": recon,
                    },
                }
                return _save_hold_safely(result, user_id)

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
            # compute_position_size only looks at the last 14 executed trades,
            # so 200 most-recent rows is comfortably more than enough.
            pos, size_reasoning = _compute_position_size(state, load_history(user_id, limit=200))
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

        # Pass the fills array through to save_trade so it can cross-check
        # the balance delta against Binance's authoritative qty_filled
        # (Layer 1 reconciliation safeguard, see save_trade).
        order_fills = order.get("fills") or []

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
                "fills":          order_fills,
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
