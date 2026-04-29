"""
Backtester — DEMO ONLY. Does NOT match the live strategy.

What this does:
  - Fetches OHLCV history (same fetch_market_window the Market agent uses)
  - For each day, derives a heuristic signal from indicator values
    (NOT the LLM Market agent — heuristic rules only, for speed/cost)
  - Simulates BUY/SELL/HOLD with a fixed 20% position size
  - Compares against a buy-and-hold benchmark

LIMITATIONS — read before trusting the numbers:
  - LLM agents (Market/News/Economic/OnChain) are NOT used; results don't
    reflect what the live system would do.
  - News + Economic + OnChain agents have no historical API → not backtestable.
  - Meta-Manager weights and dynamic position sizing are ignored.
  - No fees, slippage, or stop-loss simulation.

Usage:
  python backtest.py                  # prints results to terminal
  python backtest.py --days 180       # test last 180 days
"""

import argparse
from datetime import datetime, timedelta, timezone

from data.market import fetch_market_window

CONFIDENCE_THRESHOLD = 0.70
STARTING_USDT        = 10_000.0   # simulated starting capital
POSITION_PCT         = 0.20       # use 20% of available USDT per BUY


def _technical_signal(row: dict) -> tuple[str, float]:
    """
    Derive a signal from indicator values for one day.
    Returns (signal, confidence) using the same logic the market LLM would consider.

    Rules (heuristic — not LLM):
      Bullish points:  price > SMA20, price > SMA50, RSI 40–70, MACD > signal, golden cross
      Bearish points:  price < SMA20, price < SMA50, RSI > 75 or < 30, MACD < signal, death cross

    Confidence = agreement ratio (0.5–1.0)
    """
    score = 0
    total = 0
    close     = row.get("close")
    sma20     = row.get("sma_20")
    sma50     = row.get("sma_50")
    rsi       = row.get("rsi_14")
    macd      = row.get("macd")
    macd_sig  = row.get("macd_signal")
    sma_cross = row.get("sma_cross", "none")

    if close is not None and sma20 is not None:
        score += 1 if close > sma20 else -1; total += 1
    if close is not None and sma50 is not None:
        score += 1 if close > sma50 else -1; total += 1
    if rsi is not None:
        if 40 <= rsi <= 70:  score += 1
        elif rsi > 75:       score -= 2   # overbought
        elif rsi < 30:       score += 1   # oversold — potential reversal
        total += 1
    if macd is not None and macd_sig is not None:
        score += 1 if macd > macd_sig else -1; total += 1
    if sma_cross == "golden_cross":
        score += 2; total += 2
    elif sma_cross == "death_cross":
        score -= 2; total += 2

    if total == 0:
        return "bullish", 0.5

    ratio      = score / total            # -1 to +1
    direction  = "bullish" if ratio >= 0 else "bearish"
    confidence = 0.5 + abs(ratio) * 0.5  # map to 0.5–1.0
    confidence = round(min(1.0, max(0.5, confidence)), 4)

    return direction, confidence


def run_backtest(days: int = 90) -> dict:
    """
    Run backtest over the last `days` days of BTC data.

    Returns a dict with:
      - daily_results: list of per-day records
      - summary: overall stats
    """
    # Fetch enough data for indicator warm-up (extra 70 days)
    from datetime import datetime, timedelta, timezone
    start = (datetime.now(timezone.utc) - timedelta(days=days + 70)).strftime("%Y-%m-%d")
    df    = fetch_market_window(start_date=start)

    # Only test the last `days` rows
    df = df.tail(days).reset_index(drop=True)

    usdt     = STARTING_USDT
    btc      = 0.0
    trades   = []
    daily    = []

    for i, row in df.iterrows():
        close     = float(row["close"])
        date_str  = str(row["date"])
        portfolio = round(usdt + btc * close, 2)

        signal, confidence = _technical_signal(row.to_dict())

        # Decide
        if signal == "bullish" and confidence >= CONFIDENCE_THRESHOLD:
            action = "BUY"
        elif signal == "bearish" and confidence >= CONFIDENCE_THRESHOLD:
            action = "SELL"
        else:
            action = "HOLD"

        if action == "BUY" and usdt >= 10:
            spend    = round(usdt * POSITION_PCT, 2)
            btc_buy  = spend / close
            usdt    -= spend
            btc     += btc_buy
            trades.append({"date": date_str, "action": "BUY", "price": close, "amount_usdt": spend})

        elif action == "SELL" and btc > 0:
            proceeds = round(btc * close, 2)
            usdt    += proceeds
            btc      = 0.0
            trades.append({"date": date_str, "action": "SELL", "price": close, "amount_usdt": proceeds})

        portfolio_after = round(usdt + btc * close, 2)

        daily.append({
            "date":           date_str,
            "close":          round(close, 2),
            "signal":         signal,
            "confidence":     round(confidence, 4),
            "action":         action,
            "usdt":           round(usdt, 2),
            "btc":            round(btc, 6),
            "portfolio":      portfolio_after,
            "pnl_vs_prev":    round(portfolio_after - portfolio, 2),
        })

    final_portfolio  = round(usdt + btc * float(df.iloc[-1]["close"]), 2)
    bh_portfolio     = round(STARTING_USDT / float(df.iloc[0]["close"]) * float(df.iloc[-1]["close"]), 2)
    total_pnl        = round(final_portfolio - STARTING_USDT, 2)
    bh_pnl           = round(bh_portfolio - STARTING_USDT, 2)
    executed_trades  = [t for t in trades]
    win_trades       = []

    # Compute trade-level P&L (buy→sell pairs)
    buy_price = None
    for t in executed_trades:
        if t["action"] == "BUY":
            buy_price = t["price"]
        elif t["action"] == "SELL" and buy_price:
            win_trades.append(t["price"] > buy_price)
            buy_price = None

    win_rate = round(sum(win_trades) / len(win_trades) * 100, 1) if win_trades else 0.0

    return {
        "config": {
            "days":             days,
            "starting_capital": STARTING_USDT,
            "position_pct":     POSITION_PCT,
            "threshold":        CONFIDENCE_THRESHOLD,
        },
        "summary": {
            "final_portfolio":       final_portfolio,
            "total_pnl":             total_pnl,
            "total_pnl_pct":         round(total_pnl / STARTING_USDT * 100, 2),
            "buy_and_hold_pnl":      bh_pnl,
            "buy_and_hold_pnl_pct":  round(bh_pnl / STARTING_USDT * 100, 2),
            "num_trades":            len(executed_trades),
            "win_rate_pct":          win_rate,
            "outperforms_bh":        total_pnl > bh_pnl,
        },
        "daily":  daily,
        "trades": executed_trades,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()

    from dotenv import load_dotenv
    load_dotenv()

    print(f"\nRunning backtest over last {args.days} days...\n")
    result = run_backtest(args.days)
    s = result["summary"]
    c = result["config"]

    print(f"{'='*50}")
    print(f"  BACKTEST RESULTS ({c['days']} days)")
    print(f"{'='*50}")
    print(f"  Starting capital   : ${c['starting_capital']:,.2f}")
    print(f"  Final portfolio    : ${s['final_portfolio']:,.2f}")
    print(f"  Strategy P&L       : {'+' if s['total_pnl']>=0 else ''}${s['total_pnl']:,.2f} ({s['total_pnl_pct']:+.1f}%)")
    print(f"  Buy & Hold P&L     : {'+' if s['buy_and_hold_pnl']>=0 else ''}${s['buy_and_hold_pnl']:,.2f} ({s['buy_and_hold_pnl_pct']:+.1f}%)")
    print(f"  Outperforms B&H    : {'✅ Yes' if s['outperforms_bh'] else '❌ No'}")
    print(f"  Trades executed    : {s['num_trades']}")
    print(f"  Win rate           : {s['win_rate_pct']}%")
    print(f"{'='*50}\n")
