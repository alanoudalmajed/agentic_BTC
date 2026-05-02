import logging
import os
import hmac
import hashlib
import time

import requests
from dotenv import load_dotenv

from config import TRADING_SYMBOL, MIN_NOTIONAL_USDT

load_dotenv()

logger = logging.getLogger("btc.wallet")

LIVE_BASE    = "https://api.binance.com"
TESTNET_BASE = "https://testnet.binance.vision"
SYMBOL       = TRADING_SYMBOL

_MIN_NOTIONAL_USDT = MIN_NOTIONAL_USDT   # Binance minimum order size



def _get_credentials(user_id: int | None = None) -> tuple[str, str, str]:
    """
    Resolve Binance credentials + base URL.

    If user_id is provided, decrypt that user's stored keys. If they have none,
    raise — never silently fall back to system env keys for a logged-in user
    (that's how every user used to end up trading the admin's wallet).

    If user_id is None (system jobs / unauthenticated paths), fall back to the
    env testnet keys so backtests etc. keep working without keys saved in DB.
    """
    if user_id:
        from memory.trading_memory import get_binance_keys
        from auth.security import decrypt_secret
        raw = get_binance_keys(user_id)
        if not raw:
            raise ValueError(
                f"No Binance keys saved for user {user_id}. Add them in Settings → Binance API Keys."
            )
        api_key = decrypt_secret(raw["api_key"])
        secret  = decrypt_secret(raw["secret"])
        base    = TESTNET_BASE if raw["use_testnet"] else LIVE_BASE
        return api_key, secret, base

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


def get_balances(user_id: int | None = None) -> dict:
    """Fetch USDT and BTC balances for the given user's Binance environment."""
    api_key, secret_key, base = _get_credentials(user_id)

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


def list_open_orders(user_id: int | None = None) -> list[dict]:
    """Return all open orders for the user's configured symbol."""
    api_key, secret_key, base = _get_credentials(user_id)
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


def cancel_order(order_id: int, user_id: int | None = None) -> dict:
    """Cancel a specific open order by ID."""
    api_key, secret_key, base = _get_credentials(user_id)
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


def cancel_open_stop_orders(user_id: int | None = None) -> list[int]:
    """
    Cancel any open STOP_LOSS_LIMIT orders for the configured symbol.

    Prevents orphaned stop-losses from a previous BUY hanging around after
    a SELL exits the position, or stacking multiple stops on the same BTC
    when running back-to-back BUYs.

    Returns the list of cancelled order IDs (empty if none).
    """
    cancelled = []
    try:
        for o in list_open_orders(user_id):
            if o.get("type") in ("STOP_LOSS_LIMIT", "STOP_LOSS"):
                try:
                    cancel_order(o["orderId"], user_id)
                    cancelled.append(o["orderId"])
                except Exception:
                    logger.warning(
                        "cancel_open_stop_orders: could not cancel order %s",
                        o.get("orderId"), exc_info=True,
                    )
    except Exception:
        logger.warning("cancel_open_stop_orders: could not list open orders", exc_info=True)
    return cancelled


def place_stop_loss_order(btc_qty: float, stop_price: float, user_id: int | None = None) -> dict:
    """
    Place a STOP_LOSS_LIMIT SELL order.
    Triggers a SELL if BTC drops to stop_price.
    """
    if btc_qty <= 0:
        raise ValueError("Stop-loss BTC quantity must be > 0.")

    api_key, secret_key, base = _get_credentials(user_id)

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


def place_market_order(side: str, amount: float, user_id: int | None = None) -> dict:
    """
    Place a MARKET order on the user's configured Binance environment.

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

    api_key, secret_key, base = _get_credentials(user_id)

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
