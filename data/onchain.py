"""
On-chain data layer — Binance Futures + blockchain.info + mempool.space.

Responsibilities:
  - Fetch derivatives signals (no API key needed):
      Funding Rate (Binance Futures)
      Open Interest (Binance Futures)
      Long/Short Account Ratio (Binance Futures)
  - Fetch on-chain network metrics (no API key needed):
      Hash rate (blockchain.info)
      Mempool size (mempool.space)
      24h transaction count (blockchain.info)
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

_BINANCE_FUTURES_BASE = "https://fapi.binance.com"
_BLOCKCHAIN_INFO_BASE = "https://blockchain.info"
_MEMPOOL_SPACE_BASE   = "https://mempool.space"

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
    """Fetch current open interest in BTC perpetual futures."""
    try:
        data = _get_json(
            f"{_BINANCE_FUTURES_BASE}/fapi/v1/openInterest",
            {"symbol": "BTCUSDT"},
        )
        oi = float(data.get("openInterest") or 0)
        result = {
            "value_btc": round(oi, 2),
        }
        print(f"  open_interest   : {oi:,.0f} BTC")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch open interest: {e}")
        return None


def _fetch_long_short_ratio() -> dict | None:
    """
    Fetch global long/short account ratio (last 2 days).
    > 1 = more longs than shorts; < 1 = shorts dominant.
    """
    try:
        data = _get_json(
            f"{_BINANCE_FUTURES_BASE}/futures/data/globalLongShortAccountRatio",
            {"symbol": "BTCUSDT", "period": "1d", "limit": 2},
        )
        if not isinstance(data, list) or not data:
            return None
        latest = data[-1]
        prev   = data[0] if len(data) >= 2 else None
        result = {
            "latest_ratio":   round(float(latest["longShortRatio"]), 3),
            "long_account":   round(float(latest["longAccount"])  * 100, 2),
            "short_account":  round(float(latest["shortAccount"]) * 100, 2),
            "change_1d":      (round(float(latest["longShortRatio"]) - float(prev["longShortRatio"]), 3)
                               if prev else None),
        }
        print(f"  long_short_ratio: {result['latest_ratio']}  "
              f"| long: {result['long_account']}%  short: {result['short_account']}%")
        return result
    except Exception as e:
        print(f"  Warning: could not fetch long/short ratio: {e}")
        return None


def _fetch_hashrate() -> dict | None:
    """Fetch BTC network hash rate (TH/s) from blockchain.info."""
    try:
        latest = float(_get_text(f"{_BLOCKCHAIN_INFO_BASE}/q/hashrate"))   # GH/s
        latest_ths = round(latest / 1000, 2)   # convert GH/s -> TH/s
        result = {
            "value_ths": latest_ths,
        }
        print(f"  hashrate        : {latest_ths:,.0f} TH/s")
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
    """Fetch 24-hour transaction count from blockchain.info."""
    try:
        count = int(_get_text(f"{_BLOCKCHAIN_INFO_BASE}/q/24hrtransactioncount"))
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
          "open_interest":    {value_btc} | None,
          "long_short_ratio": {latest_ratio, long_account, short_account, change_1d} | None,
          "hashrate":         {value_ths} | None,
          "mempool_size":     {tx_count, vsize} | None,
          "tx_count_24h":     {value} | None,
        }
    """
    print("  Fetching on-chain + derivatives indicators...")
    return {
        "funding_rate":     _fetch_funding_rate(),
        "open_interest":    _fetch_open_interest(),
        "long_short_ratio": _fetch_long_short_ratio(),
        "hashrate":         _fetch_hashrate(),
        "mempool_size":     _fetch_mempool_size(),
        "tx_count_24h":     _fetch_tx_count_24h(),
    }
