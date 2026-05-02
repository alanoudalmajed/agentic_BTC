"""
Daily collector — appends today's Open Interest + Long/Short ratio to a Parquet file.

Why this exists:
  Binance limits OI and Long/Short historical endpoints to 30 days max.
  By snapshotting daily, you build your own multi-year history for free.

Run via cron / scheduler once per day:
    0 8 * * *  cd /path/to/btc_agentic_project && python scripts/collect_derivatives_snapshot.py

Output:
    data/_cache/derivatives_snapshots.parquet
    Columns: date, open_interest_btc, long_short_ratio, long_account_pct, short_account_pct

Used by: data/onchain_historical.py (merges into the backtest DataFrame).
"""

import sys
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

_BINANCE = "https://fapi.binance.com"
_OUT     = Path(__file__).parent.parent / "data" / "_cache" / "derivatives_snapshots.parquet"


def _get(url: str, params: dict) -> list | dict:
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def collect_today() -> dict:
    """Fetch the latest 1-day OI + Long/Short ratio for BTCUSDT."""
    oi_hist = _get(
        f"{_BINANCE}/futures/data/openInterestHist",
        {"symbol": "BTCUSDT", "period": "1d", "limit": 1},
    )
    ls_hist = _get(
        f"{_BINANCE}/futures/data/globalLongShortAccountRatio",
        {"symbol": "BTCUSDT", "period": "1d", "limit": 1},
    )
    if not oi_hist or not ls_hist:
        raise RuntimeError("Empty response from Binance")

    today = datetime.now(timezone.utc).date()
    return {
        "date":              today,
        "open_interest_btc": float(oi_hist[-1]["sumOpenInterest"]),
        "long_short_ratio":  float(ls_hist[-1]["longShortRatio"]),
        "long_account_pct":  float(ls_hist[-1]["longAccount"])  * 100,
        "short_account_pct": float(ls_hist[-1]["shortAccount"]) * 100,
    }


def append_snapshot(row: dict) -> None:
    """Append today's row, replacing any existing row for the same date."""
    _OUT.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row])

    if _OUT.exists():
        existing = pd.read_parquet(_OUT)
        existing["date"] = pd.to_datetime(existing["date"]).dt.date
        existing = existing[existing["date"] != row["date"]]
        merged = pd.concat([existing, new_df], ignore_index=True)
    else:
        merged = new_df

    merged = merged.sort_values("date").reset_index(drop=True)
    merged.to_parquet(_OUT, index=False)


def main() -> int:
    try:
        row = collect_today()
        append_snapshot(row)
        print(f"  {row['date']} | OI: {row['open_interest_btc']:>12,.0f} BTC | "
              f"L/S: {row['long_short_ratio']:.3f}  "
              f"(long {row['long_account_pct']:.1f}% / short {row['short_account_pct']:.1f}%)")
        return 0
    except Exception as e:
        print(f"  Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
