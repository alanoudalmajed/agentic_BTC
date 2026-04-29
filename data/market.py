"""
Market data layer — Binance API.

Responsibilities:
  - Fetch raw OHLCV candles from Binance
  - Compute technical indicators (SMA, RSI, ATR)
  - Return a clean 90-day decision window

Used by: graph/market_node.py
"""

import time
import threading
import requests
import pandas as pd
from datetime import datetime, timedelta, timezone

# ── Constants ─────────────────────────────────────────────────────────────────

_BINANCE_BASE_URL   = "https://api.binance.com"
_KLINES_ENDPOINT    = "/api/v3/klines"
_LIVE_LOOKBACK_DAYS = 160   # SMA50 warm-up (50) + 90-day window + buffer

# ── Cache (avoids duplicate Binance calls when multiple nodes run in parallel) ─
_cache_lock = threading.Lock()
_cache_data: pd.DataFrame | None = None
_cache_time: float = 0.0
_CACHE_TTL  = 300   # 5 minutes


# ── Helpers ───────────────────────────────────────────────────────────────────

def _default_start_date() -> str:
    """Today minus 160 days — enough for live trading."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=_LIVE_LOOKBACK_DAYS)
    return cutoff.strftime("%Y-%m-%d")


def _get_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1d",
    start_time_ms: int | None = None,
    end_time_ms: int | None = None,
    limit: int = 1000,
    max_retries: int = 3,
) -> list:
    """Raw paginated call to Binance klines endpoint with retry."""
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    if start_time_ms is not None:
        params["startTime"] = start_time_ms
    if end_time_ms is not None:
        params["endTime"] = end_time_ms

    for attempt in range(max_retries):
        try:
            response = requests.get(
                f"{_BINANCE_BASE_URL}{_KLINES_ENDPOINT}",
                params=params,
                timeout=90,
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Request failed (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                raise
            time.sleep(10)


def _load_btc_daily_data(start_date: str) -> pd.DataFrame:
    """Fetch BTCUSDT daily candles from Binance from start_date until now."""
    start_dt   = datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    end_dt     = datetime.now(timezone.utc)
    start_ms   = int(start_dt.timestamp() * 1000)
    end_ms     = int(end_dt.timestamp() * 1000)
    one_day_ms = 24 * 60 * 60 * 1000

    all_rows = []
    while start_ms < end_ms:
        date_str = datetime.fromtimestamp(start_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        print(f"Fetching BTCUSDT daily data starting from: {date_str}")

        klines = _get_binance_klines(
            symbol="BTCUSDT", interval="1d",
            start_time_ms=start_ms, end_time_ms=end_ms, limit=1000,
        )
        if not klines:
            print("No more data returned from Binance.")
            break

        all_rows.extend(klines)
        start_ms = klines[-1][0] + one_day_ms

        if len(klines) < 1000:
            print("Finished loading all available data.")
            break

    columns = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore",
    ]
    df = pd.DataFrame(all_rows, columns=columns)
    if df.empty:
        raise ValueError("No data was returned from Binance.")

    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.date
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return (
        df[["date", "open", "high", "low", "close", "volume"]]
        .sort_values("date")
        .drop_duplicates(subset="date")
        .reset_index(drop=True)
    )


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add SMA20, SMA50, RSI14, ATR14, MACD to the dataframe."""
    df = df.copy()

    df["sma_20"] = df["close"].rolling(window=20).mean()
    df["sma_50"] = df["close"].rolling(window=50).mean()

    delta    = df["close"].diff()
    avg_gain = delta.clip(lower=0).rolling(window=14).mean()
    avg_loss = (-delta.clip(upper=0)).rolling(window=14).mean()
    rs = avg_gain / avg_loss.replace(0, float("nan"))
    df["rsi_14"] = (100 - (100 / (1 + rs))).fillna(100.0)

    prev_close = df["close"].shift(1)
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"]  - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = true_range.rolling(window=14).mean()

    # MACD: difference between 12-day and 26-day exponential moving averages
    ema_12         = df["close"].ewm(span=12, adjust=False).mean()
    ema_26         = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]     = ema_12 - ema_26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"]   = df["macd"] - df["macd_signal"]

    return df


# ── Public API ────────────────────────────────────────────────────────────────

def fetch_market_window(start_date: str | None = None) -> pd.DataFrame:
    """
    Fetch BTC market data and return the 90-day decision window with indicators.

    Results are cached for 5 minutes (live mode only) so that parallel nodes
    (market_node + meta_manager) share a single Binance API call.

    Args:
        start_date: "YYYY-MM-DD" to start from.
                    Defaults to today - 160 days for live trading.

    Returns:
        DataFrame with columns: date, open, high, low, close, volume,
                                sma_20, sma_50, rsi_14, atr_14
        Always exactly 90 rows.
    """
    global _cache_data, _cache_time

    use_cache = start_date is None

    if use_cache:
        with _cache_lock:
            if _cache_data is not None and (time.time() - _cache_time) < _CACHE_TTL:
                print("  (Using cached Binance data)")
                return _cache_data.copy()

    if start_date is None:
        start_date = _default_start_date()

    df = _load_btc_daily_data(start_date)
    df = _add_indicators(df)

    if len(df) < 90:
        raise ValueError(f"Not enough data. Required: 90, available: {len(df)}")

    result = df.tail(90).copy()

    if use_cache:
        with _cache_lock:
            _cache_data = result.copy()
            _cache_time = time.time()

    return result
