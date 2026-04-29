import os
import hmac
import hashlib
import time
from functools import lru_cache

import requests
from dotenv import load_dotenv

from config import TRADING_SYMBOL, MIN_NOTIONAL_USDT

load_dotenv()

LIVE_BASE    = "https://api.binance.com"
TESTNET_BASE = "https://testnet.binance.vision"
SYMBOL       = TRADING_SYMBOL

_MIN_NOTIONAL_USDT = MIN_NOTIONAL_USDT   # Binance minimum order size

# Cache lifetime for the credentials lookup (seconds). Short enough that a key
# update via Settings → Binance API Keys is picked up quickly, long enough to
# avoid hammering the DB on every order/balance call.
_CREDENTIAL_TTL_SECS = 60.0


def _get_credentials_cache_key() -> int:
    """Bucket the current time into 60s windows so lru_cache invalidates itself."""
    return int(time.time() // _CREDENTIAL_TTL_SECS)


@lru_cache(maxsize=4)
def _credentials_for_window(_window: int) -> tuple[str, str, str]:
    return _resolve_credentials()


def _get_credentials() -> tuple[str, str, str]:
    """Cached entry point — re-reads the DB at most once per minute."""
    return _credentials_for_window(_get_credentials_cache_key())


def _resolve_credentials() -> tuple[str, str, str]:
    """
    Resolve Binance credentials + base URL.
    Priority:
      1. Admin user's stored keys (Settings → Binance API Keys), respecting use_testnet.
      2. Fallback to BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_SECRET_KEY in .env (testnet).
    Returns: (api_key, secret, base_url)
    """
    try:
        from memory.trading_memory import _get_conn
        from auth.security import decrypt_secret

        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT binance_api_key, binance_secret, use_testnet "
                "FROM users "
                "WHERE is_admin = 1 AND binance_api_key IS NOT NULL "
                "ORDER BY id LIMIT 1"
            ).fetchone()
        finally:
            conn.close()

        if row and row["binance_api_key"]:
            api_key = decrypt_secret(row["binance_api_key"])
            secret  = decrypt_secret(row["binance_secret"])
            base    = TESTNET_BASE if row["use_testnet"] else LIVE_BASE
            return api_key, secret, base
    except Exception:
        # Fall through to env fallback below.
        pass

    api_key = os.getenv("BINANCE_TESTNET_API_KEY")
    secret  = os.getenv("BINANCE_TESTNET_SECRET_KEY")
    if not api_key or not secret:
        raise ValueError(
            "Binance credentials missing. Save them in Settings → Binance API Keys, "
            "or set BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_SECRET_KEY in .env."
        )
    return api_key, secret, TESTNET_BASE


def _sign(params: dict, secret_key: str) -> str:
    query = "&".join(f"{k}={v}" for k, v in params.items())
    return hmac.new(
        secret_key.encode("utf-8"),
        query.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()


def get_balances() -> dict:
    """Fetch USDT and BTC balances from the configured Binance environment."""
    api_key, secret_key, base = _get_credentials()

    params = {"timestamp": int(time.time() * 1000), "recvWindow": 5000}
    params["signature"] = _sign(params, secret_key)

    response = requests.get(
        f"{base}/api/v3/account",
        headers={"X-MBX-APIKEY": api_key},
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    data = response.json()

    balances = {b["asset"]: float(b["free"]) for b in data["balances"]}
    return {
        "USDT": balances.get("USDT", 0.0),
        "BTC":  balances.get("BTC",  0.0),
    }


def _round_btc(qty: float) -> float:
    """Binance BTC step size is 0.00001 — round down to avoid LOT_SIZE errors."""
    import math
    return math.floor(qty * 1e5) / 1e5


def list_open_orders() -> list[dict]:
    """Return all open orders for the configured symbol."""
    api_key, secret_key, base = _get_credentials()
    params = {
        "symbol":     SYMBOL,
        "timestamp":  int(time.time() * 1000),
        "recvWindow": 5000,
    }
    params["signature"] = _sign(params, secret_key)
    response = requests.get(
        f"{base}/api/v3/openOrders",
        headers={"X-MBX-APIKEY": api_key},
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def cancel_order(order_id: int) -> dict:
    """Cancel a specific open order by ID."""
    api_key, secret_key, base = _get_credentials()
    params = {
        "symbol":     SYMBOL,
        "orderId":    order_id,
        "timestamp":  int(time.time() * 1000),
        "recvWindow": 5000,
    }
    params["signature"] = _sign(params, secret_key)
    response = requests.delete(
        f"{base}/api/v3/order",
        headers={"X-MBX-APIKEY": api_key},
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def cancel_open_stop_orders() -> list[int]:
    """
    Cancel any open STOP_LOSS_LIMIT orders for the configured symbol.

    Prevents orphaned stop-losses from a previous BUY hanging around after
    a SELL exits the position, or stacking multiple stops on the same BTC
    when running back-to-back BUYs.

    Returns the list of cancelled order IDs (empty if none).
    """
    cancelled = []
    try:
        for o in list_open_orders():
            if o.get("type") in ("STOP_LOSS_LIMIT", "STOP_LOSS"):
                try:
                    cancel_order(o["orderId"])
                    cancelled.append(o["orderId"])
                except Exception as ce:
                    print(f"  WARNING: could not cancel order {o.get('orderId')}: {ce}")
    except Exception as le:
        print(f"  WARNING: could not list open orders: {le}")
    return cancelled


def place_stop_loss_order(btc_qty: float, stop_price: float) -> dict:
    """
    Place a STOP_LOSS_LIMIT SELL order.
    Triggers a SELL if BTC drops to stop_price.
    """
    if btc_qty <= 0:
        raise ValueError("Stop-loss BTC quantity must be > 0.")

    api_key, secret_key, base = _get_credentials()

    # Stop triggers a limit order slightly below stop_price for higher fill chance
    limit_price = round(stop_price * 0.998, 2)

    params = {
        "symbol":       SYMBOL,
        "side":         "SELL",
        "type":         "STOP_LOSS_LIMIT",
        "timeInForce":  "GTC",
        "quantity":     _round_btc(btc_qty),
        "stopPrice":    round(stop_price, 2),
        "price":        limit_price,
        "timestamp":    int(time.time() * 1000),
        "recvWindow":   5000,
    }
    params["signature"] = _sign(params, secret_key)

    response = requests.post(
        f"{base}/api/v3/order",
        headers={"X-MBX-APIKEY": api_key},
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def place_market_order(side: str, amount: float) -> dict:
    """
    Place a MARKET order on the configured Binance environment.

    BUY  → amount is USDT to spend  (quoteOrderQty)
    SELL → amount is BTC to sell    (quantity)
    """
    if side == "BUY" and amount < _MIN_NOTIONAL_USDT:
        raise ValueError(
            f"BUY amount {amount:.2f} USDT is below Binance minimum ({_MIN_NOTIONAL_USDT} USDT). "
            f"Increase wallet balance or lower confidence threshold."
        )
    if side == "SELL" and amount <= 0:
        raise ValueError("SELL amount is 0 — no BTC available to sell.")

    api_key, secret_key, base = _get_credentials()

    params = {
        "symbol":     SYMBOL,
        "side":       side,
        "type":       "MARKET",
        "timestamp":  int(time.time() * 1000),
        "recvWindow": 5000,
    }

    if side == "BUY":
        params["quoteOrderQty"] = amount
    else:
        params["quantity"] = amount

    params["signature"] = _sign(params, secret_key)

    response = requests.post(
        f"{base}/api/v3/order",
        headers={"X-MBX-APIKEY": api_key},
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    return response.json()
