"""
On-chain data layer — Binance Futures + blockchain.info + mempool.space.

Responsibilities:
  - Fetch derivatives signals (no API key needed):
      Funding Rate                 — latest + 7d average (Binance Futures)
      Open Interest                — value_btc + value_usd + 24h change %
                                     (Binance Futures snapshot + history + price)
      Long/Short Account Ratio     — latest + 1d & 7d change (Binance Futures, 7d window)
      Taker Buy/Sell Ratio         — latest + 24h average + trend
                                     (Binance Futures, 24×1h window)
  - Fetch on-chain network metrics (no API key needed):
      Hash rate                    — value_ths + 7d change %
                                     (api.blockchain.info chart endpoint)
      Mempool size                 — pending tx count + vsize (mempool.space)
      24h transaction count        — blockchain.info
  - Return clean summary dict ready for LLM analysis

Note: True on-chain analytics like SOPR, Exchange Net Flow, and
Miner Reserve require paid APIs (CryptoQuant / Glassnode) and are
not included here. The free indicators below offer an effective
proxy for derivatives positioning + network activity.

Used by: graph/onchain_node.py
"""

import time
import requests
from datetime import datetime, timezone

# ── Constants ─────────────────────────────────────────────────────────────────

_BINANCE_FUTURES_BASE     = "https://fapi.binance.com"
_BLOCKCHAIN_INFO_BASE     = "https://blockchain.info"
_BLOCKCHAIN_INFO_API_BASE = "https://api.blockchain.info"
_MEMPOOL_SPACE_BASE       = "https://mempool.space"

_MAX_RETRIES = 3
_RETRY_DELAY = 5
_TIMEOUT     = 15


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_json(url: str, params: dict | None = None) -> dict | list:
    """GET request returning JSON, with retry on transient failure."""
    for attempt in range(_MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=_TIMEOUT)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"  Request failed for {url} (attempt {attempt + 1}/{_MAX_RETRIES}): {e}")
            if attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(_RETRY_DELAY)


def _get_text(url: str) -> str:
    """GET request returning plain text, with retry."""
    for attempt in range(_MAX_RETRIES):
        try:
            response = requests.get(url, timeout=_TIMEOUT)
            response.raise_for_status()
            return response.text.strip()
        except requests.exceptions.RequestException as e:
            print(f"  Request failed for {url} (attempt {attempt + 1}/{_MAX_RETRIES}): {e}")
            if attempt == _MAX_RETRIES - 1:
                raise
            time.sleep(_RETRY_DELAY)


# ── Indicator fetchers ───────────────────────────────────────────────────────

def _fetch_funding_rate() -> dict | None:
    """
    Fetch the latest BTC perpetual funding rate from Binance Futures.
    Returns latest + 7-period average (last week, since funding settles every 8h).
    """
    try:
        data = _get_json(
            f"{_BINANCE_FUTURES_BASE}/fapi/v1/fundingRate",
            {"symbol": "BTCUSDT", "limit": 21},   # 21 = ~7 days (3 settlements/day)
        )
        if not isinstance(data, list) or not data:
            return None
        latest = float(data[-1]["fundingRate"])
        avg_7d = sum(float(r["fundingRate"]) for r in data) / len(data)
        ts     = int(data[-1]["fundingTime"]) // 1000
        result = {
            "latest_pct":  round(latest * 100, 4),
            "avg_7d_pct":  round(avg_7d * 100, 4),
            "samples":     len(data),
            "as_of":       datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        }
        print(f"  funding_rate    : {result['latest_pct']:+.4f}%  | 7d avg: {result['avg_7d_pct']:+.4f}%")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch funding rate: {e}")
        return None


def _fetch_open_interest() -> dict | None:
    """
    Fetch open interest with USD value and 24h change %.
    value_btc comes from real-time snapshot; change_pct_24h from daily history.
    Returns None only if the snapshot itself fails — USD/change degrade to null.
    """
    try:
        snapshot = _get_json(
            f"{_BINANCE_FUTURES_BASE}/fapi/v1/openInterest",
            {"symbol": "BTCUSDT"},
        )
        value_btc = round(float(snapshot.get("openInterest") or 0), 2)
    except Exception as e:
        print(f"  Warning: could not fetch open interest snapshot: {e}")
        return None

    value_usd = None
    try:
        price_data = _get_json(
            f"{_BINANCE_FUTURES_BASE}/fapi/v1/ticker/price",
            {"symbol": "BTCUSDT"},
        )
        price = float(price_data.get("price") or 0)
        if price > 0:
            value_usd = int(round(value_btc * price))
    except Exception as e:
        print(f"  Warning: could not fetch BTC price for OI USD value: {e}")

    change_pct_24h = None
    try:
        hist = _get_json(
            f"{_BINANCE_FUTURES_BASE}/futures/data/openInterestHist",
            {"symbol": "BTCUSDT", "period": "1d", "limit": 3},
        )
        if isinstance(hist, list) and len(hist) >= 2:
            today_oi     = float(hist[-1]["sumOpenInterest"])
            yesterday_oi = float(hist[-2]["sumOpenInterest"])
            if yesterday_oi > 0:
                change_pct_24h = round(((today_oi - yesterday_oi) / yesterday_oi) * 100, 2)
    except Exception as e:
        print(f"  Warning: could not fetch open interest history: {e}")

    result = {
        "value_btc":      value_btc,
        "value_usd":      value_usd,
        "change_pct_24h": change_pct_24h,
    }
    usd_str = f"${value_usd/1e9:.2f}B" if value_usd is not None else "n/a"
    chg_str = f"{change_pct_24h:+.2f}%" if change_pct_24h is not None else "n/a"
    print(f"  open_interest   : {value_btc:,.0f} BTC  | {usd_str}  | 24h: {chg_str}")
    return result


def _fetch_long_short_ratio() -> dict | None:
    """
    Fetch global long/short account ratio (last 7 days).
    > 1 = more longs than shorts; < 1 = shorts dominant.
    """
    try:
        data = _get_json(
            f"{_BINANCE_FUTURES_BASE}/futures/data/globalLongShortAccountRatio",
            {"symbol": "BTCUSDT", "period": "1d", "limit": 7},
        )
        if not isinstance(data, list) or not data:
            return None
        latest_ratio = float(data[-1]["longShortRatio"])

        # change_1d compares yesterday (data[-2]) to today (data[-1]);
        # change_7d compares 7-day-ago (data[0]) to today. The 7d guard
        # requires a full 7-entry window — a shorter window would be a
        # different baseline mislabeled as "7d" and mislead the LLM.
        change_1d = (round(latest_ratio - float(data[-2]["longShortRatio"]), 3)
                     if len(data) >= 2 else None)
        change_7d = (round(latest_ratio - float(data[0]["longShortRatio"]), 3)
                     if len(data) >= 7 else None)

        result = {
            "latest_ratio":   round(latest_ratio, 3),
            "long_account":   round(float(data[-1]["longAccount"])  * 100, 2),
            "short_account":  round(float(data[-1]["shortAccount"]) * 100, 2),
            "change_1d":      change_1d,
            "change_7d":      change_7d,
        }
        chg_1d = f"{change_1d:+.3f}" if change_1d is not None else "n/a"
        chg_7d = f"{change_7d:+.3f}" if change_7d is not None else "n/a"
        print(f"  long_short_ratio: {result['latest_ratio']}  "
              f"| long: {result['long_account']}%  short: {result['short_account']}%  "
              f"| 1d: {chg_1d}  7d: {chg_7d}")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch long/short ratio: {e}")
        return None


def _fetch_taker_ratio() -> dict | None:
    """
    Fetch hourly taker buy/sell volume ratio (last 24 hours).
    > 1.0 = aggressive buyers dominant; < 1.0 = aggressive sellers dominant.
    Trend compares avg(last 6h) vs avg(first 6h) with a 0.02 dead-zone.
    """
    try:
        data = _get_json(
            f"{_BINANCE_FUTURES_BASE}/futures/data/takerlongshortRatio",
            {"symbol": "BTCUSDT", "period": "1h", "limit": 24},
        )
        if not isinstance(data, list) or len(data) < 12:
            return None
        ratios = [float(r["buySellRatio"]) for r in data]
        latest_ratio = round(ratios[-1], 3)
        avg_24h      = round(sum(ratios) / len(ratios), 3)

        first_6_avg = sum(ratios[:6])  / 6
        last_6_avg  = sum(ratios[-6:]) / 6
        diff        = last_6_avg - first_6_avg
        if diff > 0.02:
            trend = "rising"
        elif diff < -0.02:
            trend = "falling"
        else:
            trend = "neutral"

        result = {
            "latest_ratio": latest_ratio,
            "avg_24h":      avg_24h,
            "trend":        trend,
        }
        print(f"  taker_ratio     : {latest_ratio}  | 24h avg: {avg_24h}  | trend: {trend}")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch taker ratio: {e}")
        return None


def _fetch_hashrate() -> dict | None:
    """
    Fetch BTC network hash rate (TH/s) with 7-day change %.
    Uses api.blockchain.info chart endpoint. The legacy /q/hashrate
    fallback was removed because that endpoint now returns HTTP 404
    after blockchain.info migrated their public API.
    """
    try:
        chart = _get_json(
            f"{_BLOCKCHAIN_INFO_API_BASE}/charts/hash-rate",
            {"timespan": "8days", "format": "json", "sampled": "true"},
        )
        values = chart.get("values") if isinstance(chart, dict) else None
        if not values or len(values) < 2:
            return None
        current_ghps  = float(values[-1]["y"])
        baseline_ghps = float(values[0]["y"])
        current_ths   = round(current_ghps / 1000, 2)
        change_7d_pct = (round(((current_ghps - baseline_ghps) / baseline_ghps) * 100, 2)
                         if baseline_ghps > 0 else None)
        result = {
            "value_ths":     current_ths,
            "change_7d_pct": change_7d_pct,
        }
        chg_str = f"{change_7d_pct:+.2f}%" if change_7d_pct is not None else "n/a"
        print(f"  hashrate        : {current_ths:,.0f} TH/s  | 7d: {chg_str}")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch hash rate: {e}")
        return None


def _fetch_mempool_size() -> dict | None:
    """Fetch mempool size (pending tx count + virtual size in vBytes) from mempool.space."""
    try:
        data = _get_json(f"{_MEMPOOL_SPACE_BASE}/api/mempool")
        result = {
            "tx_count": int(data.get("count", 0)),
            "vsize":    int(data.get("vsize", 0)),
        }
        print(f"  mempool_size    : {result['tx_count']:,} pending tx  | vsize: {result['vsize']:,}")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch mempool size: {e}")
        return None


def _fetch_tx_count_24h() -> dict | None:
    """
    Fetch 24-hour transaction count from blockchain.info.
    The /q/ endpoint occasionally returns 0 silently (HTTP 200, body "0")
    instead of raising. We treat 0 as a failure sentinel since BTC never
    has zero transactions in a 24h window — letting it through would
    mislead the LLM into thinking network activity collapsed.
    """
    try:
        count = int(_get_text(f"{_BLOCKCHAIN_INFO_BASE}/q/24hrtransactioncount"))
        if count == 0:
            print("  Warning: tx_count_24h returned 0 (treating as failure)")
            return None
        result = {"value": count}
        print(f"  tx_count_24h    : {count:,}")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch 24h tx count: {e}")
        return None


# ── Public API ────────────────────────────────────────────────────────────────

def fetch_onchain_indicators() -> dict:
    """
    Fetch on-chain + derivatives indicators for the on-chain agent.

    Returns:
        {
          "funding_rate":     {latest_pct, avg_7d_pct, samples, as_of} | None,
          "open_interest":    {value_btc, value_usd, change_pct_24h} | None,
          "long_short_ratio": {latest_ratio, long_account, short_account, change_1d, change_7d} | None,
          "taker_ratio":      {latest_ratio, avg_24h, trend} | None,
          "hashrate":         {value_ths, change_7d_pct} | None,
          "mempool_size":     {tx_count, vsize} | None,
          "tx_count_24h":     {value} | None,
        }
    """
    print("  Fetching on-chain + derivatives indicators...")
    return {
        "funding_rate":     _fetch_funding_rate(),
        "open_interest":    _fetch_open_interest(),
        "long_short_ratio": _fetch_long_short_ratio(),
        "taker_ratio":      _fetch_taker_ratio(),
        "hashrate":         _fetch_hashrate(),
        "mempool_size":     _fetch_mempool_size(),
        "tx_count_24h":     _fetch_tx_count_24h(),
    }
