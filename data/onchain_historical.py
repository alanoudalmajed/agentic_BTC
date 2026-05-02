"""
On-chain historical data layer — bulk fetch for backtesting.

Responsibilities:
  - Bulk-fetch all historical on-chain + derivatives metrics in 5-6 API calls
  - Cache results in Parquet so repeat backtests are free + instant
  - Return a single DataFrame indexed by date, ready for backtest iteration

Coverage by source (verified 2026-04):
  - Binance Funding Rate           : ~330 days per call (paginated to any depth)
  - Binance Open Interest          : ONLY 30 days (Binance hard limit) — see derivatives_history.py
  - Binance Long/Short Ratio       : ONLY 30 days (Binance hard limit) — see derivatives_history.py
  - blockchain.info Hashrate       : 2 years per call
  - blockchain.info 24h Tx Count   : 2 years per call
  - mempool.space                  : NOT backtestable (live snapshot only)

Used by: backtest.py
"""

import time
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta, timezone

# ── Constants ─────────────────────────────────────────────────────────────────

_BINANCE_FUTURES_BASE = "https://fapi.binance.com"
_BLOCKCHAIN_INFO_BASE = "https://api.blockchain.info"

_CACHE_DIR  = Path(__file__).parent.parent / "data" / "_cache"
_TIMEOUT    = 30
_RETRY      = 3
_RETRY_WAIT = 5


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_json(url: str, params: dict | None = None) -> dict | list:
    for attempt in range(_RETRY):
        try:
            r = requests.get(url, params=params, timeout=_TIMEOUT)
            r.raise_for_status()
            return r.json()
        except requests.exceptions.RequestException as e:
            print(f"  Request failed for {url} (attempt {attempt + 1}/{_RETRY}): {e}")
            if attempt == _RETRY - 1:
                raise
            time.sleep(_RETRY_WAIT)


# ── Bulk fetchers ─────────────────────────────────────────────────────────────

def _fetch_funding_rate_history(start_ms: int, end_ms: int) -> pd.DataFrame:
    """Paginate Binance funding rate (3 records/day, 1000 max per call)."""
    rows  = []
    cur   = start_ms
    while cur < end_ms:
        batch = _get_json(
            f"{_BINANCE_FUTURES_BASE}/fapi/v1/fundingRate",
            {"symbol": "BTCUSDT", "startTime": cur, "endTime": end_ms, "limit": 1000},
        )
        if not batch:
            break
        rows.extend(batch)
        last = int(batch[-1]["fundingTime"])
        if last <= cur or len(batch) < 1000:
            break
        cur = last + 1

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "funding_rate_pct"])
    df["date"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True).dt.date
    df["funding_rate_pct"] = df["fundingRate"].astype(float) * 100
    daily = df.groupby("date", as_index=False)["funding_rate_pct"].mean()
    return daily


def _fetch_blockchain_chart(chart: str, days: int) -> pd.DataFrame:
    """Fetch a blockchain.info chart series. `chart` e.g. 'hash-rate', 'n-transactions'."""
    timespan = f"{max(int(days / 30), 1)}months" if days < 365 else f"{max(int(days / 365), 1)}years"
    data = _get_json(
        f"{_BLOCKCHAIN_INFO_BASE}/charts/{chart}",
        {"timespan": timespan, "format": "json", "sampled": "false"},
    )
    values = data.get("values", [])
    if not values:
        return pd.DataFrame(columns=["date", chart])
    df = pd.DataFrame(values)
    df["date"] = pd.to_datetime(df["x"], unit="s", utc=True).dt.date
    df = df.rename(columns={"y": chart})
    return df[["date", chart]]


def _fetch_local_derivatives_snapshot() -> pd.DataFrame:
    """Load any locally collected OI / Long-Short snapshots (built by scripts/collect_derivatives_snapshot.py)."""
    snapshot_db = _CACHE_DIR / "derivatives_snapshots.parquet"
    if not snapshot_db.exists():
        print("  Note: no local derivatives snapshots yet (run scripts/collect_derivatives_snapshot.py daily)")
        return pd.DataFrame(columns=["date", "open_interest_btc", "long_short_ratio"])
    df = pd.read_parquet(snapshot_db)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df[["date", "open_interest_btc", "long_short_ratio"]]


# ── Public API ────────────────────────────────────────────────────────────────

def fetch_onchain_history(days: int = 365, refresh: bool = False) -> pd.DataFrame:
    """
    Fetch all on-chain + derivatives history needed for backtest.

    Args:
        days    : how many days of history to load
        refresh : if True, ignore the on-disk cache and re-fetch

    Returns DataFrame indexed by date with columns:
        funding_rate_pct, hash_rate, n_transactions,
        open_interest_btc (if local snapshots exist), long_short_ratio (idem)
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _CACHE_DIR / f"onchain_history_{days}d.parquet"

    if cache_path.exists() and not refresh:
        age = time.time() - cache_path.stat().st_mtime
        if age < 86400:
            print(f"  Loading on-chain history from cache (age: {age/3600:.1f}h)")
            return pd.read_parquet(cache_path)

    print(f"  Fetching {days} days of on-chain history (5-6 API calls)...")
    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)

    funding   = _fetch_funding_rate_history(start_ms, end_ms)
    print(f"    funding rate     : {len(funding)} days")
    hashrate  = _fetch_blockchain_chart("hash-rate", days)
    print(f"    hash rate        : {len(hashrate)} days")
    txcount   = _fetch_blockchain_chart("n-transactions", days)
    print(f"    tx count         : {len(txcount)} days")
    deriv     = _fetch_local_derivatives_snapshot()
    print(f"    OI + L/S (local) : {len(deriv)} days")

    df = funding.merge(hashrate, on="date", how="outer") \
                .merge(txcount,  on="date", how="outer") \
                .merge(deriv,    on="date", how="outer") \
                .sort_values("date") \
                .reset_index(drop=True)

    df.to_parquet(cache_path, index=False)
    print(f"  Cached to {cache_path}")
    return df


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()

    df = fetch_onchain_history(days=args.days, refresh=args.refresh)
    print()
    print(df.tail(10).to_string(index=False))
    print(f"\nTotal rows: {len(df)}")
    print(f"Date range : {df['date'].min()} → {df['date'].max()}")
