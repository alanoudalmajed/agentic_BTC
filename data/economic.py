"""
Economic data layer — yfinance + FRED API.

Responsibilities:
  - Fetch 5 market prices via yfinance (no API key needed):
      Dow Jones, Nasdaq, S&P 500, Brent Oil, Gold
  - Fetch 2 macro rates via FRED API (free key):
      Inflation Rate (CPI YoY), Interest Rate (Fed Funds Rate)
  - Return clean summary dict ready for LLM analysis

Used by: graph/economic_node.py
"""

import os
import time
import requests
import yfinance as yf
from datetime import date, datetime, timedelta, timezone

# ── Constants ─────────────────────────────────────────────────────────────────

_FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"
_LOOKBACK_DAYS = 35   # enough for 30d return calculation

# yfinance tickers
_MARKET_TICKERS = {
    "dow_jones":  "^DJI",
    "nasdaq":     "^IXIC",
    "sp500":      "^GSPC",
    "brent_oil":  "BZ=F",
    "gold":       "GC=F",
}

# FRED series IDs
_FRED_SERIES = {
    "inflation_rate": "CPIAUCSL",   # Consumer Price Index (monthly, YoY computed)
    "interest_rate":  "FEDFUNDS",   # Federal Funds Effective Rate (monthly)
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fetch_market_prices(for_date: date | None = None) -> dict:
    """Fetch Dow, Nasdaq, S&P, Brent Oil, Gold via yfinance. Returns current, 7d/30d returns, and last 7 daily closes.

    Backtest: when for_date is set, the window ends at for_date (inclusive)
    so we never read prices from days after the decision day.
    """
    result = {}
    if for_date is None:
        start = (datetime.now(timezone.utc) - timedelta(days=_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        end   = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    else:
        # yfinance `end` is exclusive — add 1 day so for_date itself is included.
        start = (for_date - timedelta(days=_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        end   = (for_date + timedelta(days=1)).strftime("%Y-%m-%d")

    for name, symbol in _MARKET_TICKERS.items():
        try:
            df    = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
            close = df["Close"].dropna().squeeze()
            if close.empty:
                result[name] = None
                continue

            current = float(close.iloc[-1])

            # Last 7 daily closes with dates
            last_7 = close.tail(7)
            last_7_series = [
                {"date": str(date.date()), "close": round(float(val), 2)}
                for date, val in zip(last_7.index, last_7.values)
            ]

            prev   = float(close.iloc[-2]) if len(close) >= 2 else None
            ret_7d = round((current - float(close.iloc[-7]))  / float(close.iloc[-7])  * 100, 2) if len(close) >= 7  else None
            ret_30d= round((current - float(close.iloc[-30])) / float(close.iloc[-30]) * 100, 2) if len(close) >= 30 else None

            result[name] = {
                "current":       round(current, 2),
                "change_today":  round(current - prev, 2)          if prev is not None else None,
                "change_pct_today": round((current - prev) / prev * 100, 2) if prev is not None else None,
                "trend_7d":      "up" if ret_7d and ret_7d > 0 else "down" if ret_7d and ret_7d < 0 else "flat",
                "return_7d":     ret_7d,
                "return_30d":    ret_30d,
                "last_7_days":   last_7_series,
            }
            r = result[name]
            today_str = f" | today: {r['change_pct_today']:+.2f}%" if r['change_pct_today'] is not None else ""
            week_str  = f" | 7d: {r['return_7d']:+.2f}%"          if r['return_7d']         is not None else ""
            print(f"  {name:15}: {current:>10,.2f}{today_str}{week_str}")
        except Exception as e:
            print(f"  Warning: could not fetch {name} ({symbol}): {e}")
            result[name] = None

    return result


def _fetch_fred_series(series_id: str, api_key: str, limit: int = 13,
                       max_retries: int = 3, for_date: date | None = None) -> list[dict]:
    """Fetch last N observations from FRED for a given series, with retry.

    Backtest leakage rule (point-in-time vintage): when for_date is set we
    pin BOTH realtime_start AND realtime_end to for_date. This returns the
    single vintage of each observation that was active on for_date — i.e.,
    the values a contemporary observer would have seen on that day, exactly
    once each. We also cap `observation_end=for_date` so unreleased period
    dates cannot appear (e.g. June CPI dated 2023-06-01 but published
    2023-07-12 cannot reach a 2023-06-15 backtest).

    Why both bounds: setting only `realtime_end` made FRED span every vintage
    from series-start through for_date. For daily series like DGS10 that's
    >2000 vintages and FRED rejects with HTTP 400. For monthly series it
    silently broke `limit=N + sort=desc` — each row came back at its own
    latest vintage, so `obs[12]` was no longer 12 months back, and YoY math
    was wrong (CPI YoY at 2023-06-15 returned 2.28% vs the true 4.13%).
    Pinning realtime_start=realtime_end fixes both.
    """
    params = {
        "series_id":       series_id,
        "api_key":         api_key,
        "file_type":       "json",
        "sort_order":      "desc",
        "limit":           limit,
    }
    if for_date is not None:
        d = for_date.strftime("%Y-%m-%d")
        params["realtime_start"]  = d
        params["realtime_end"]    = d
        params["observation_end"] = d

    for attempt in range(max_retries):
        try:
            response = requests.get(_FRED_BASE_URL, params=params, timeout=15)
            response.raise_for_status()
            return response.json().get("observations", [])
        except requests.exceptions.RequestException as e:
            print(f"  FRED request failed for {series_id} (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                raise
            time.sleep(5)


def _fetch_fred_indicators(for_date: date | None = None) -> dict:
    """
    Fetch Inflation Rate and Interest Rate from FRED.

    Inflation Rate: computed as YoY % change in CPI
    Interest Rate:  Fed Funds Rate (latest monthly value)
    """
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError("FRED_API_KEY missing in .env")

    result = {}

    # ── Inflation Rate (CPI YoY) ──────────────────────────────────────────
    try:
        obs = _fetch_fred_series("CPIAUCSL", api_key, limit=14, for_date=for_date)
        # obs[0] = most recent, obs[12] = same month one year ago
        valid = [o for o in obs if o["value"] != "."]
        if len(valid) >= 13:
            latest_cpi    = float(valid[0]["value"])
            year_ago_cpi  = float(valid[12]["value"])
            inflation_yoy = round((latest_cpi - year_ago_cpi) / year_ago_cpi * 100, 2)
            result["inflation_rate"] = {
                "value_pct_yoy": inflation_yoy,
                "period":        valid[0]["date"],
            }
            print(f"  inflation_rate :      {inflation_yoy:+.2f}% YoY  ({valid[0]['date']})")
        else:
            result["inflation_rate"] = None
    except Exception as e:
        print(f"  Warning: could not fetch inflation rate: {e}")
        result["inflation_rate"] = None

    # ── Interest Rate (Fed Funds Rate) ────────────────────────────────────
    try:
        obs = _fetch_fred_series("FEDFUNDS", api_key, limit=2, for_date=for_date)
        valid = [o for o in obs if o["value"] != "."]
        if valid:
            current_rate = float(valid[0]["value"])
            result["interest_rate"] = {
                "value_pct": current_rate,
                "period":    valid[0]["date"],
                "change":    round(current_rate - float(valid[1]["value"]), 2) if len(valid) >= 2 else None,
            }
            print(f"  interest_rate  :      {current_rate:.2f}%        ({valid[0]['date']})")
        else:
            result["interest_rate"] = None
    except Exception as e:
        print(f"  Warning: could not fetch interest rate: {e}")
        result["interest_rate"] = None

    # ── Unemployment Rate ─────────────────────────────────────────────────
    try:
        obs = _fetch_fred_series("UNRATE", api_key, limit=2, for_date=for_date)
        valid = [o for o in obs if o["value"] != "."]
        if valid:
            current_unrate = float(valid[0]["value"])
            result["unemployment_rate"] = {
                "value_pct": current_unrate,
                "period":    valid[0]["date"],
                "change":    round(current_unrate - float(valid[1]["value"]), 2) if len(valid) >= 2 else None,
            }
            print(f"  unemployment   :      {current_unrate:.1f}%        ({valid[0]['date']})")
        else:
            result["unemployment_rate"] = None
    except Exception as e:
        print(f"  Warning: could not fetch unemployment rate: {e}")
        result["unemployment_rate"] = None

    # ── M2 Money Supply (YoY % change) ───────────────────────────────────
    try:
        obs = _fetch_fred_series("M2SL", api_key, limit=14, for_date=for_date)
        valid = [o for o in obs if o["value"] != "."]
        if len(valid) >= 13:
            latest_m2   = float(valid[0]["value"])
            year_ago_m2 = float(valid[12]["value"])
            m2_yoy      = round((latest_m2 - year_ago_m2) / year_ago_m2 * 100, 2)
            result["m2_money_supply"] = {
                "value_billions": round(latest_m2, 1),
                "growth_yoy_pct": m2_yoy,
                "period":         valid[0]["date"],
            }
            print(f"  m2_supply      :      ${latest_m2:,.0f}B  | YoY: {m2_yoy:+.2f}%  ({valid[0]['date']})")
        else:
            result["m2_money_supply"] = None
    except Exception as e:
        print(f"  Warning: could not fetch M2 money supply: {e}")
        result["m2_money_supply"] = None

    # ── 10-Year Treasury Yield ────────────────────────────────────────────
    try:
        obs = _fetch_fred_series("DGS10", api_key, limit=8, for_date=for_date)
        valid = [o for o in obs if o["value"] != "."]
        if valid:
            current_yield = float(valid[0]["value"])
            result["treasury_10y"] = {
                "value_pct": current_yield,
                "period":    valid[0]["date"],
                "change_7d": round(current_yield - float(valid[-1]["value"]), 2) if len(valid) >= 7 else None,
            }
            print(f"  treasury_10y   :      {current_yield:.2f}%        ({valid[0]['date']})")
        else:
            result["treasury_10y"] = None
    except Exception as e:
        print(f"  Warning: could not fetch 10Y treasury yield: {e}")
        result["treasury_10y"] = None

    return result


# ── Public API ────────────────────────────────────────────────────────────────

def fetch_macro_indicators(for_date: date | None = None) -> dict:
    """
    Fetch all macro indicators for the economic agent.

    Args:
        for_date: if set, return only data publicly available on or before
                  this date (backtest mode). yfinance prices are clipped to
                  for_date; FRED uses `realtime_end=for_date` so unreleased
                  series vintages cannot leak into the snapshot.

    Returns:
        {
          "dow_jones":      { current, return_7d, return_30d },
          "nasdaq":         { current, return_7d, return_30d },
          "sp500":          { current, return_7d, return_30d },
          "brent_oil":      { current, return_7d, return_30d },
          "gold":           { current, return_7d, return_30d },
          "inflation_rate": { value (% YoY), unit, period },
          "interest_rate":  { value (%), unit, period, change },
        }
    """
    prices = _fetch_market_prices(for_date=for_date)
    rates  = _fetch_fred_indicators(for_date=for_date)

    return {**prices, **rates}
