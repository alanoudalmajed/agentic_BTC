"""
Backtester v2 — Honest ablation testing for the BTC trading system.

What this does
--------------
  - Replays the live trading pipeline day-by-day on historical BTC data.
  - Supports per-agent enable/disable (--agents market,news,...) for ablation.
  - Reuses the EXACT same prompts and combine logic as the live system —
    Market: build_market_prompt(); News/Economic/OnChain: their node functions.
    No drift between backtest and production.
  - Saves every run to memory/backtest_runs.db (separate from trading.db so
    backtests never pollute live trade history).

Truthfulness
------------
  ✅ Market agent: full historical OHLCV from Binance — true point-in-time replay.
  ⚠️ News / Economic / OnChain: external APIs don't expose history. If enabled,
      they receive CURRENT-DAY snapshots for every backtest day (biased).
      Use these only for forward-walk testing (run once per day live), NOT for
      conclusions about past performance. Script prints a warning when this
      mode is used.

Storage
-------
  memory/backtest_runs.db
    backtest_runs   — one row per run (config + summary metrics)
    backtest_days   — one row per simulated day (signals, action, P&L)

Usage
-----
  # Honest historical backtest (Market only):
  python backtest_v2.py --agents market --days 60 --label market_only_v1

  # Heuristic smoke test (no LLM — fast, doesn't burn credits):
  python backtest_v2.py --agents market --days 60 --no-llm --label smoke

  # Full pipeline (current snapshots for non-Market — biased):
  python backtest_v2.py --agents market,news,economic,onchain --days 30 \\
      --label full_today_pseudo

  # Compare runs:
  python backtest_v2.py --list
"""

import argparse
import json
import math
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Imports below load env-dependent clients — keep after load_dotenv()
from data.market import _add_indicators, _load_btc_daily_data
from graph.agent_helpers import run_signal_agent
from graph.manager_node import (
    BUY_THRESHOLD,
    CONFLICT_THRESHOLD,
    SELL_THRESHOLD,
)
from graph.market_node import build_market_prompt, summarize_window

# ── Constants ────────────────────────────────────────────────────────────────

_AGENT_NAMES = ("market", "news", "economic", "onchain")
_DB_PATH = Path(__file__).parent / "memory" / "backtest_runs.db"

_STARTING_USDT = 10_000.0
_FEE_BPS       = 10.0    # 0.10% per trade — Binance spot taker fee
_BUY_PCT       = 0.20    # 20% of USDT per BUY
_SELL_PCT      = 1.00    # 100% of BTC per SELL


_SCHEMA = """
CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id           TEXT PRIMARY KEY,
    label            TEXT,
    enabled_agents   TEXT,
    days             INTEGER,
    starting_capital REAL,
    fee_bps          REAL,
    buy_pct          REAL,
    sell_pct         REAL,
    use_llm          INTEGER,
    created_at       TEXT DEFAULT (datetime('now')),

    final_portfolio  REAL,
    total_pnl        REAL,
    total_pnl_pct    REAL,
    sharpe_annual    REAL,
    max_drawdown_pct REAL,
    win_rate_pct     REAL,
    n_trades         INTEGER,
    bh_pnl           REAL,
    bh_pnl_pct       REAL
);

CREATE TABLE IF NOT EXISTS backtest_days (
    run_id              TEXT,
    date                TEXT,
    btc_close           REAL,

    market_signal       TEXT,
    market_confidence   REAL,
    news_signal         TEXT,
    news_confidence     REAL,
    economic_signal     TEXT,
    economic_confidence REAL,
    onchain_signal      TEXT,
    onchain_confidence  REAL,

    combined_score      REAL,
    action              TEXT,
    reason              TEXT,

    usdt_after          REAL,
    btc_after           REAL,
    portfolio_after     REAL,
    pnl_today           REAL,
    pnl_cumulative      REAL,

    PRIMARY KEY (run_id, date)
);
"""


# ── Storage ───────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


# ── Heuristic fallback (no-LLM smoke test) ────────────────────────────────────

def _market_heuristic_signal(summary: dict) -> tuple[str, float]:
    """Mirrors the legacy backtest.py heuristic — for fast smoke tests."""
    score = total = 0
    close    = summary.get("current_price")
    sma20    = summary.get("sma_20")
    sma50    = summary.get("sma_50")
    rsi      = summary.get("rsi_14")
    macd     = summary.get("macd")
    macd_sig = summary.get("macd_signal")
    cross    = summary.get("sma_cross", "none")

    if close is not None and sma20 is not None:
        score += 1 if close > sma20 else -1; total += 1
    if close is not None and sma50 is not None:
        score += 1 if close > sma50 else -1; total += 1
    if rsi is not None:
        if 40 <= rsi <= 70: score += 1
        elif rsi > 75:      score -= 2
        elif rsi < 30:      score += 1
        total += 1
    if macd is not None and macd_sig is not None:
        score += 1 if macd > macd_sig else -1; total += 1
    if cross == "golden_cross":  score += 2; total += 2
    elif cross == "death_cross": score -= 2; total += 2

    if total == 0:
        return "bullish", 0.5
    ratio = score / total
    direction = "bullish" if ratio >= 0 else "bearish"
    confidence = round(min(1.0, max(0.5, 0.5 + abs(ratio) * 0.5)), 4)
    return direction, confidence


# ── Per-day agent runners ─────────────────────────────────────────────────────

def _run_market(window_df: pd.DataFrame, use_llm: bool) -> dict:
    """Run Market agent on the 90-day historical window ending at the test day."""
    summary = summarize_window(window_df)
    if not use_llm:
        sig, conf = _market_heuristic_signal(summary)
        return {"signal": sig, "confidence": conf, "reasons": ["(heuristic mode)"]}

    sig, conf, reasons = run_signal_agent(build_market_prompt(summary), "Market")
    return {"signal": sig, "confidence": conf, "reasons": reasons}


def _run_pseudo_agent(name: str) -> dict:
    """
    News / Economic / OnChain — call the live node, which fetches the
    CURRENT-day snapshot. Biased for historical backtests; honest only for
    forward-walk testing.
    """
    if name == "news":
        from graph.news_node import news_analysis_node
        out = news_analysis_node({})
    elif name == "economic":
        from graph.economic_node import economic_analysis_node
        out = economic_analysis_node({})
    elif name == "onchain":
        from graph.onchain_node import onchain_analysis_node
        out = onchain_analysis_node({})
    else:
        raise ValueError(f"Unknown pseudo agent: {name}")

    return {
        "signal":     out.get(f"{name}_signal"),
        "confidence": out.get(f"{name}_confidence"),
        "reasons":    out.get(f"{name}_reasons") or [],
    }


# ── Decision logic — mirrors graph.manager_node combine + conflict ────────────

def _decide(signals: dict, enabled: list[str]) -> tuple[str, float, str]:
    """
    Equal-weight combination of enabled agents. Returns (action, score, reason).

    Equal weights (not Meta-Manager): Meta is a separate ablation dimension
    that we test once we know the per-agent value.
    """
    bullish_strong, bearish_strong = [], []
    weighted_sum = 0.0
    n_active = 0
    contributions = []

    for name in enabled:
        s = signals.get(name) or {}
        sig, conf = s.get("signal"), s.get("confidence")
        if not sig or conf is None:
            continue
        n_active += 1
        weighted_sum += (1 if sig == "bullish" else -1) * conf
        contributions.append(f"{name}:{sig}({conf:.0%})")
        if conf >= CONFLICT_THRESHOLD:
            (bullish_strong if sig == "bullish" else bearish_strong).append(
                f"{name}({conf:.0%})"
            )

    if n_active == 0:
        return "HOLD", 0.5, "No active agents (all None)"

    raw   = weighted_sum / n_active     # [-1, +1]
    score = (raw + 1) / 2               # [0, 1]
    summary = " ".join(contributions)

    if bullish_strong and bearish_strong:
        return "HOLD", score, f"Conflict: {bullish_strong} vs {bearish_strong} | {summary}"
    if score >= BUY_THRESHOLD:
        return "BUY", score, f"Score {score:.0%} ≥ {BUY_THRESHOLD:.0%} | {summary}"
    if score <= SELL_THRESHOLD:
        return "SELL", score, f"Score {score:.0%} ≤ {SELL_THRESHOLD:.0%} | {summary}"
    return "HOLD", score, f"Score {score:.0%} in neutral zone | {summary}"


# ── Wallet simulation ────────────────────────────────────────────────────────

def _apply_trade(usdt: float, btc: float, action: str, price: float,
                 buy_pct: float, sell_pct: float, fee_bps: float
                 ) -> tuple[float, float, float]:
    """Apply a trade with fees. Returns (new_usdt, new_btc, traded_amount_usd)."""
    fee = fee_bps / 10_000
    if action == "BUY" and usdt >= 10:
        spend = usdt * buy_pct
        btc_received = (spend * (1 - fee)) / price
        return usdt - spend, btc + btc_received, spend
    if action == "SELL" and btc > 1e-8:
        sell_btc = btc * sell_pct
        proceeds = sell_btc * price * (1 - fee)
        return usdt + proceeds, btc - sell_btc, proceeds
    return usdt, btc, 0.0


# ── Metrics ───────────────────────────────────────────────────────────────────

def _compute_metrics(daily_portfolios: list[float], start: float,
                     test_df: pd.DataFrame, n_trades: int) -> dict:
    """Total return, annualised Sharpe, max drawdown, win-day rate, B&H baseline."""
    final = daily_portfolios[-1]

    # Daily returns
    rets, prev = [], start
    for v in daily_portfolios:
        rets.append((v - prev) / prev if prev > 0 else 0.0)
        prev = v

    avg = sum(rets) / len(rets) if rets else 0
    var = sum((r - avg) ** 2 for r in rets) / len(rets) if rets else 0
    sd  = math.sqrt(var)
    sharpe = (avg / sd * math.sqrt(252)) if sd > 0 else 0.0

    # Max drawdown
    peak = start
    mdd = 0.0
    for v in daily_portfolios:
        peak = max(peak, v)
        dd = (v - peak) / peak if peak > 0 else 0
        mdd = min(mdd, dd)

    win_days = sum(1 for r in rets if r > 0)
    win_rate = round(win_days / len(rets) * 100, 1) if rets else 0.0

    # Buy & Hold baseline using actual close prices over the same window
    p0 = float(test_df.iloc[0]["close"])
    p1 = float(test_df.iloc[-1]["close"])
    bh_final = start * (p1 / p0) if p0 > 0 else start
    bh_pnl = bh_final - start

    return {
        "final":      round(final, 2),
        "pnl":        round(final - start, 2),
        "pnl_pct":    round((final - start) / start * 100, 2),
        "sharpe":     round(sharpe, 2),
        "mdd_pct":    round(mdd * 100, 2),
        "win_rate":   win_rate,
        "bh_pnl":     round(bh_pnl, 2),
        "bh_pnl_pct": round(bh_pnl / start * 100, 2),
        "n_trades":   n_trades,
    }


# ── Main loop ────────────────────────────────────────────────────────────────

def run_backtest(
    enabled: list[str],
    days: int,
    label: str,
    use_llm: bool,
    starting_usdt: float = _STARTING_USDT,
    buy_pct: float = _BUY_PCT,
    sell_pct: float = _SELL_PCT,
    fee_bps: float = _FEE_BPS,
) -> str:
    """Run a backtest end-to-end. Returns the run_id."""

    for a in enabled:
        if a not in _AGENT_NAMES:
            raise ValueError(f"Unknown agent: {a!r}. Valid: {_AGENT_NAMES}")
    if not enabled:
        raise ValueError("At least one agent must be enabled.")
    if not use_llm and any(a != "market" for a in enabled):
        raise ValueError("--no-llm only supports --agents market (others need real APIs).")

    pseudo = [a for a in enabled if a != "market" and use_llm]
    if pseudo:
        print(f"\n⚠️  WARNING: {pseudo} have no historical API.")
        print(f"   They will receive CURRENT-DAY snapshots on every backtest day.")
        print(f"   Use only for forward-walk testing — NOT for historical conclusions.\n")

    # Need: 50 (SMA50 warmup) + 90 (window) + days + buffer
    start = (datetime.now(timezone.utc) - timedelta(days=days + 90 + 60)
             ).strftime("%Y-%m-%d")
    print(f"Loading BTC OHLCV from {start} ...")
    df_full = _add_indicators(_load_btc_daily_data(start))
    if len(df_full) < days + 90:
        raise ValueError(f"Not enough data: need {days + 90}, got {len(df_full)}")

    test_df = df_full.tail(days).reset_index(drop=True)

    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    print(f"\n{'='*60}")
    print(f"  Backtest run_id : {run_id}")
    print(f"  Label           : {label}")
    print(f"  Agents          : {enabled}")
    print(f"  Days            : {days}")
    print(f"  LLM             : {use_llm}")
    print(f"  Starting USDT   : ${starting_usdt:,.2f}")
    print(f"  Fee             : {fee_bps} bps")
    print(f"  Buy / Sell pct  : {buy_pct:.0%} / {sell_pct:.0%}")
    print(f"{'='*60}\n")

    conn = _conn()
    conn.execute(
        """INSERT INTO backtest_runs
           (run_id, label, enabled_agents, days, starting_capital, fee_bps,
            buy_pct, sell_pct, use_llm)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, label, json.dumps(enabled), days, starting_usdt, fee_bps,
         buy_pct, sell_pct, 1 if use_llm else 0),
    )
    conn.commit()

    usdt = starting_usdt
    btc  = 0.0
    daily_portfolios: list[float] = []
    n_trades = 0

    for i in range(days):
        row      = test_df.iloc[i]
        date_str = str(row["date"])
        close    = float(row["close"])

        # Strict point-in-time: only data up to and including today.
        window_df = (df_full[df_full["date"] <= row["date"]]
                     .tail(90).reset_index(drop=True))

        signals: dict = {}
        if "market" in enabled:
            signals["market"] = _run_market(window_df, use_llm)
        for name in ("news", "economic", "onchain"):
            if name in enabled:
                try:
                    signals[name] = _run_pseudo_agent(name)
                except Exception as e:
                    print(f"  {name} agent failed: {e}")
                    signals[name] = {"signal": None, "confidence": None, "reasons": [str(e)]}

        action, score, reason = _decide(signals, enabled)

        usdt, btc, traded = _apply_trade(usdt, btc, action, close,
                                         buy_pct, sell_pct, fee_bps)
        if traded > 0:
            n_trades += 1

        portfolio_after = usdt + btc * close
        prev_portfolio  = daily_portfolios[-1] if daily_portfolios else starting_usdt
        pnl_today       = portfolio_after - prev_portfolio
        pnl_cum         = portfolio_after - starting_usdt
        daily_portfolios.append(portfolio_after)

        print(f"[{i+1:>3}/{days}] {date_str}  ${close:>10,.2f}  "
              f"score={score:.2f}  →  {action:<4}  "
              f"port=${portfolio_after:>10,.2f}  pnl={pnl_today:>+8.2f}")

        conn.execute(
            """INSERT INTO backtest_days VALUES
               (?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?, ?)""",
            (
                run_id, date_str, close,
                signals.get("market", {}).get("signal"),
                signals.get("market", {}).get("confidence"),
                signals.get("news", {}).get("signal"),
                signals.get("news", {}).get("confidence"),
                signals.get("economic", {}).get("signal"),
                signals.get("economic", {}).get("confidence"),
                signals.get("onchain", {}).get("signal"),
                signals.get("onchain", {}).get("confidence"),
                round(score, 4), action, reason[:200],
                round(usdt, 2), round(btc, 6), round(portfolio_after, 2),
                round(pnl_today, 2), round(pnl_cum, 2),
            ),
        )
        conn.commit()

    metrics = _compute_metrics(daily_portfolios, starting_usdt, test_df, n_trades)
    conn.execute(
        """UPDATE backtest_runs SET
             final_portfolio = ?, total_pnl = ?, total_pnl_pct = ?,
             sharpe_annual = ?, max_drawdown_pct = ?, win_rate_pct = ?,
             n_trades = ?, bh_pnl = ?, bh_pnl_pct = ?
           WHERE run_id = ?""",
        (metrics["final"], metrics["pnl"], metrics["pnl_pct"],
         metrics["sharpe"], metrics["mdd_pct"], metrics["win_rate"],
         metrics["n_trades"], metrics["bh_pnl"], metrics["bh_pnl_pct"], run_id),
    )
    conn.commit()
    conn.close()

    _print_summary(run_id, label, enabled, days, metrics)
    return run_id


def _print_summary(run_id: str, label: str, agents: list[str], days: int, m: dict) -> None:
    print(f"\n{'='*60}")
    print(f"  RESULTS: {label}  ({run_id})")
    print(f"{'='*60}")
    print(f"  Agents          : {agents}")
    print(f"  Days            : {days}")
    print(f"  Final portfolio : ${m['final']:,.2f}")
    print(f"  Strategy P&L    : {'+' if m['pnl']>=0 else ''}${m['pnl']:,.2f} ({m['pnl_pct']:+.2f}%)")
    print(f"  Buy & Hold P&L  : {'+' if m['bh_pnl']>=0 else ''}${m['bh_pnl']:,.2f} ({m['bh_pnl_pct']:+.2f}%)")
    print(f"  vs Buy & Hold   : {'+' if m['pnl']>m['bh_pnl'] else ''}{m['pnl']-m['bh_pnl']:+,.2f} USDT")
    print(f"  Sharpe (annual) : {m['sharpe']:.2f}")
    print(f"  Max drawdown    : {m['mdd_pct']:+.2f}%")
    print(f"  Win-day rate    : {m['win_rate']:.1f}%")
    print(f"  Trades executed : {m['n_trades']}")
    print(f"  Outperforms B&H : {'✅' if m['pnl'] > m['bh_pnl'] else '❌'}")
    print(f"{'='*60}\n")


# ── List previous runs ────────────────────────────────────────────────────────

def _list_runs() -> None:
    conn = _conn()
    rows = conn.execute(
        """SELECT run_id, label, enabled_agents, days, use_llm,
                  total_pnl_pct, bh_pnl_pct, sharpe_annual, max_drawdown_pct,
                  win_rate_pct, n_trades, created_at
             FROM backtest_runs
             ORDER BY created_at DESC"""
    ).fetchall()
    conn.close()
    if not rows:
        print("No backtest runs in DB yet.")
        return

    print(f"\n{'='*120}")
    print(f"  {'date':<20} {'label':<25} {'agents':<35} {'days':>4} {'pnl%':>7} {'B&H%':>7} {'Sharpe':>7} {'MDD%':>7} {'WR%':>5} {'tr':>3}")
    print(f"{'='*120}")
    for r in rows:
        agents_str = json.dumps(json.loads(r["enabled_agents"]))[:34]
        print(f"  {r['created_at']:<20} {(r['label'] or '')[:25]:<25} "
              f"{agents_str:<35} {r['days']:>4} "
              f"{r['total_pnl_pct'] or 0:>+6.2f} {r['bh_pnl_pct'] or 0:>+6.2f} "
              f"{r['sharpe_annual'] or 0:>+6.2f} {r['max_drawdown_pct'] or 0:>+6.2f} "
              f"{r['win_rate_pct'] or 0:>4.1f} {r['n_trades'] or 0:>3}")
    print(f"{'='*120}\n")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Backtest v2 — agent ablation testing.")
    p.add_argument("--agents", default="market",
                   help="Comma-separated agent list (market,news,economic,onchain)")
    p.add_argument("--days", type=int, default=30, help="Number of days to backtest")
    p.add_argument("--label", default="adhoc", help="Human-readable label")
    p.add_argument("--no-llm", action="store_true",
                   help="Use heuristic Market signal (skips LLM, market-only)")
    p.add_argument("--list", action="store_true", help="List previous runs and exit")
    args = p.parse_args()

    if args.list:
        _list_runs()
    else:
        enabled = [a.strip().lower() for a in args.agents.split(",") if a.strip()]
        run_backtest(
            enabled=enabled,
            days=args.days,
            label=args.label,
            use_llm=not args.no_llm,
        )
