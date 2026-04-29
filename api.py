"""
BTC Trading Terminal — FastAPI backend.

Run:  uvicorn api:app --port 8000 --reload
Open: http://localhost:8000
"""

import json
import os
import threading
from pathlib import Path

import httpx
import schedule
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Body, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

load_dotenv()

app = FastAPI(title="BTC Trading Terminal")

# Mount auth endpoints (/auth/register, /auth/login, /auth/me, /auth/logout)
from auth.auth_router import router as auth_router
from auth.dependencies import CurrentUser, AdminUser
from auth.security import validate_secrets_at_startup
app.include_router(auth_router)


@app.on_event("startup")
def _validate_secrets() -> None:
    """Fail fast at boot if JWT_SECRET / ENCRYPTION_KEY are missing or invalid,
    rather than at the first auth-protected request."""
    validate_secrets_at_startup()

_BASE      = Path(__file__).parent
_STATIC    = _BASE / "static"
_TEMPLATES = Jinja2Templates(directory=str(_BASE / "templates"))

# Serve /static/css/app.css, /static/js/app.js, etc.
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

# ── Scheduler state ──────────────────────────────────────────────────────────

_scheduler_state = {
    "active": False,
    "time_et": "00:00",
    "thread": None,
}

# ── Two-step execution state ────────────────────────────────────────────────
#
# `/api/run?mode=analyze` runs the pipeline and stashes the resulting state so
# the user can review it and then click Confirm via `/api/confirm_trade`. The
# stash USED to be a single global dict, which let two concurrent users
# overwrite each other's analysis (or worse, confirm someone else's trade).
#
# Now we key the stash by user_id and attach a timestamp so stale entries
# can be evicted. Lock guards the read-modify-write paths because the SSE
# generator runs in a thread pool while FastAPI request handlers run on the
# main async loop.
import threading

_LAST_ANALYSIS_TTL_SECONDS = 15 * 60   # 15-min lifetime per user
_last_analysis: dict[int, dict] = {}   # {user_id: {"state": dict, "ts": float}}
_last_analysis_lock = threading.Lock()


def _store_analysis(user_id: int, state: dict, ts: float | None = None) -> None:
    """Save a per-user analysis snapshot. `ts` defaults to now; pass the
    original timestamp to keep TTL countdown going across a limit-block re-stash
    (so the user can't sit on a 14-minute-old analysis indefinitely)."""
    import time
    with _last_analysis_lock:
        _last_analysis[user_id] = {"state": dict(state), "ts": ts if ts is not None else time.time()}


def _take_analysis(user_id: int) -> tuple[dict, float] | None:
    """
    Pop the user's most recent analysis if it's still fresh, else return None.
    Returns (state, original_ts) so callers that need to re-stash on a blocked
    confirmation can preserve the original timestamp instead of resetting TTL.
    """
    import time
    with _last_analysis_lock:
        entry = _last_analysis.pop(user_id, None)
    if not entry:
        return None
    if (time.time() - entry["ts"]) > _LAST_ANALYSIS_TTL_SECONDS:
        return None
    return entry["state"], entry["ts"]


def _evict_stale_analyses() -> None:
    """Drop any state older than the TTL. Called opportunistically on writes."""
    import time
    cutoff = time.time() - _LAST_ANALYSIS_TTL_SECONDS
    with _last_analysis_lock:
        for uid in [u for u, e in _last_analysis.items() if e["ts"] < cutoff]:
            _last_analysis.pop(uid, None)


# ── Rate limiting on /api/run ───────────────────────────────────────────────
#
# Each pipeline run fires 4-5 LLM calls (Market + News + Economic + OnChain,
# plus the Meta-Manager on Fridays) — that's the most expensive endpoint in
# the app. A bored user clicking "Run analysis" 30 times in a minute could
# burn through a whole day of API budget.
#
# We apply a sliding-window limiter per user_id: at most _RATE_LIMIT_RUNS in
# any _RATE_LIMIT_WINDOW_SECONDS. Hits return an `auth_error`-style SSE event
# the frontend can render as a toast.

_RATE_LIMIT_RUNS            = 5     # max analyses per window
_RATE_LIMIT_WINDOW_SECONDS  = 60    # rolling window length

# ── SSE one-time tickets ────────────────────────────────────────────────────
# EventSource cannot send custom headers, so /api/run used to accept the JWT in
# `?token=...` — which leaks it into access logs and browser history. Instead,
# the frontend POSTs to /api/sse_ticket with its bearer token to mint a short-
# lived (<= 60s) random ticket, then opens /api/run?ticket=<ticket>. Tickets are
# single-use and bound to one user_id.
_SSE_TICKET_TTL_SECONDS = 60
_sse_tickets: dict[str, dict] = {}     # {ticket: {"user_id": int, "exp": float}}
_sse_tickets_lock = threading.Lock()


def _mint_sse_ticket(user_id: int) -> str:
    import secrets, time
    ticket = secrets.token_urlsafe(32)
    with _sse_tickets_lock:
        _sse_tickets[ticket] = {"user_id": user_id, "exp": time.time() + _SSE_TICKET_TTL_SECONDS}
        # Opportunistically prune expired tickets so this dict can't grow forever.
        now = time.time()
        for t in [k for k, v in _sse_tickets.items() if v["exp"] < now]:
            _sse_tickets.pop(t, None)
    return ticket


def _redeem_sse_ticket(ticket: str) -> int | None:
    """Return the user_id the ticket was minted for, or None if invalid/expired.
    Tickets are single-use — successful redemption removes them."""
    import time
    if not ticket:
        return None
    with _sse_tickets_lock:
        entry = _sse_tickets.pop(ticket, None)
    if not entry or entry["exp"] < time.time():
        return None
    return entry["user_id"]

# {user_id: [timestamp_float, ...]} — append-only within the window, pruned on read
_run_history: dict[int, list[float]] = {}
_run_history_lock = threading.Lock()


def _check_run_rate_limit(user_id: int) -> tuple[bool, int]:
    """
    Sliding-window check. Returns (allowed, retry_after_seconds).

    On allow, records the timestamp so the next call sees it. On reject,
    `retry_after_seconds` is the number of seconds the caller should wait
    before they'd be back inside the limit.
    """
    import time
    now    = time.time()
    cutoff = now - _RATE_LIMIT_WINDOW_SECONDS

    with _run_history_lock:
        timestamps = [t for t in _run_history.get(user_id, []) if t >= cutoff]
        if len(timestamps) >= _RATE_LIMIT_RUNS:
            # The OLDEST timestamp in the window dictates how long the user
            # has to wait — once it falls off, they get a free slot.
            retry_after = max(1, int(timestamps[0] + _RATE_LIMIT_WINDOW_SECONDS - now) + 1)
            _run_history[user_id] = timestamps   # save the pruned list
            return False, retry_after

        timestamps.append(now)
        _run_history[user_id] = timestamps
        return True, 0

# ── Risk monitor state ──────────────────────────────────────────────────────

_risk_monitor_state = {"thread": None, "stop": False}
_RISK_CHECK_INTERVAL_SECONDS = 60 * 60   # hourly

# ── Weekly meta-retrain state ───────────────────────────────────────────────

_meta_retrain_state = {"thread": None, "stop": False, "last_run": None}


def _scheduler_loop():
    """Background thread that runs schedule.run_pending() every 30s."""
    import time
    while _scheduler_state["active"]:
        schedule.run_pending()
        time.sleep(30)


def _start_scheduler(time_et: str):
    """Start the daily scheduler at given ET time."""
    import zoneinfo
    from datetime import datetime
    from scheduler import run_trading_job

    tz_et  = zoneinfo.ZoneInfo("America/New_York")
    tz_utc = zoneinfo.ZoneInfo("UTC")

    today = datetime.now(tz_et).date()
    h, m  = map(int, time_et.split(":"))
    dt_et = datetime(today.year, today.month, today.day, h, m, tzinfo=tz_et)
    time_utc = dt_et.astimezone(tz_utc).strftime("%H:%M")

    schedule.clear()
    schedule.every().day.at(time_utc).do(run_trading_job)

    _scheduler_state["active"]  = True
    _scheduler_state["time_et"] = time_et
    _scheduler_state["thread"]  = threading.Thread(target=_scheduler_loop, daemon=True)
    _scheduler_state["thread"].start()


def _stop_scheduler():
    """Stop the scheduler."""
    _scheduler_state["active"] = False
    schedule.clear()
    _scheduler_state["thread"] = None


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ── Risk monitor (hourly drawdown check) ────────────────────────────────────

def _risk_check_once() -> None:
    """
    For each user with risk_enabled=1:
      - update peak high-water mark
      - if drawdown ≥ stop_loss_pct → liquidate BTC and pause risk
    Errors in one user never abort the whole sweep.
    """
    from datetime import datetime, timezone
    from memory.trading_memory import (
        list_risk_enabled_users, update_risk_settings, save_trade,
    )
    from wallet.binance_executor import get_balances, place_market_order

    users = list_risk_enabled_users()
    if not users:
        return

    # Live BTC price (one fetch shared across all users)
    try:
        r = httpx.get(
            "https://api.binance.com/api/v3/ticker/price",
            params={"symbol": "BTCUSDT"}, timeout=5,
        )
        r.raise_for_status()
        btc_price = float(r.json()["price"])
    except Exception as e:
        print(f"[risk-monitor] could not fetch BTC price: {e}")
        return

    now_iso = datetime.now(timezone.utc).isoformat()

    for u in users:
        uid = u["id"]
        try:
            if u.get("risk_paused"):
                continue
            # Per-user wallet — skip if the user hasn't saved Binance keys yet.
            try:
                bal = get_balances(uid)
            except Exception as bal_err:
                print(f"[risk-monitor] no wallet for user {uid}: {bal_err}")
                continue
            current = round(bal["USDT"] + bal["BTC"] * btc_price, 2)

            peak = u.get("risk_peak_portfolio") or current
            new_peak = max(peak, current)

            threshold = float(u.get("risk_stop_loss_pct") or 0.10)
            drawdown  = (new_peak - current) / new_peak if new_peak > 0 else 0.0

            update_risk_settings(
                uid,
                peak_portfolio = new_peak,
                last_check     = now_iso,
            )

            if drawdown >= threshold and bal["BTC"] > 0:
                print(f"[risk-monitor] STOP-LOSS triggered for user {uid} "
                      f"— drawdown {drawdown:.2%} ≥ {threshold:.2%}, liquidating {bal['BTC']:.6f} BTC")
                try:
                    order = place_market_order("SELL", round(bal["BTC"], 6), user_id=uid)
                    new_bal = get_balances(uid)
                    save_trade({
                        "btc_price_at_decision": btc_price,
                        "action":                "SELL",
                        "combined_score":        0.0,
                        "action_reason":         (f"Stop-loss — drawdown {drawdown:.2%} "
                                                  f"≥ threshold {threshold:.2%}"),
                        "execution_status":      "executed",
                        "execution_details":     {
                            "order_id":       order.get("orderId"),
                            "amount":         bal["BTC"],
                            "balance_before": bal,
                            "balance_after":  new_bal,
                            "trigger":        "stop_loss",
                        },
                    }, uid)
                    update_risk_settings(uid, paused=True)
                except Exception as e:
                    print(f"[risk-monitor] SELL failed for user {uid}: {e}")
                    update_risk_settings(uid, paused=True)
        except Exception as e:
            print(f"[risk-monitor] error for user {uid}: {e}")


def _risk_monitor_loop() -> None:
    """Background loop — run an immediate check, then every hour. Wraps the
    sweep in try/except + a small backoff so a single sweep error can't kill
    the whole monitor (which used to require a process restart to recover)."""
    import time
    backoff = 0
    while not _risk_monitor_state["stop"]:
        try:
            _risk_check_once()
            backoff = 0
        except Exception as e:
            backoff = min(backoff * 2 if backoff else 30, 600)
            print(f"[risk-monitor] sweep error: {e} — backing off {backoff}s")
            for _ in range(backoff // 5):
                if _risk_monitor_state["stop"]:
                    return
                time.sleep(5)
            continue
        # Sleep in 5s slices so shutdown is responsive.
        for _ in range(_RISK_CHECK_INTERVAL_SECONDS // 5):
            if _risk_monitor_state["stop"]:
                return
            time.sleep(5)


def _is_thread_alive(state: dict) -> bool:
    t = state.get("thread")
    return bool(t and t.is_alive())


# When the app is run with multiple uvicorn workers each process would start
# its own background threads, multiplying scheduled trades. Setting this env
# var to "0" lets the operator disable background tasks on all workers but one.
_BG_TASKS_ENABLED = os.getenv("RUN_BACKGROUND_TASKS", "1") != "0"


@app.on_event("startup")
def _start_risk_monitor() -> None:
    if not _BG_TASKS_ENABLED:
        print("[risk-monitor] disabled via RUN_BACKGROUND_TASKS=0")
        return
    if _is_thread_alive(_risk_monitor_state):
        return
    _risk_monitor_state["stop"]   = False
    _risk_monitor_state["thread"] = threading.Thread(target=_risk_monitor_loop, daemon=True)
    _risk_monitor_state["thread"].start()


@app.on_event("shutdown")
def _stop_risk_monitor() -> None:
    _risk_monitor_state["stop"] = True
    _risk_monitor_state["thread"] = None


# ── Weekly meta-retrain (every Friday 04:30 UTC) ────────────────────────────

def _meta_retrain_once() -> None:
    """
    Friday-morning Meta-Manager analytics, run once per active user. Each user
    has their own trade log + meta_runs, so we iterate. Errors per user never
    abort the rest of the sweep.
    """
    from datetime import datetime, timezone
    from graph.meta_manager_node import meta_manager_node
    from memory.trading_memory import _get_conn

    conn = _get_conn()
    try:
        rows = conn.execute("SELECT id FROM users").fetchall()
    finally:
        conn.close()

    blank = {
        "market_signal": None,   "market_confidence": None,   "market_reasons": None,
        "news_signal":   None,   "news_confidence":   None,   "news_reasons":   None,
        "economic_signal": None, "economic_confidence": None, "economic_reasons": None,
        "onchain_signal":  None, "onchain_confidence":  None, "onchain_reasons":  None,
    }
    for r in rows:
        try:
            meta_manager_node(dict(blank), r["id"])
        except Exception as e:
            print(f"[meta-retrain] failed for user {r['id']}: {e}")
    _meta_retrain_state["last_run"] = datetime.now(timezone.utc).isoformat()


def _meta_retrain_loop() -> None:
    """Background loop — fires once each Friday 04:30 UTC."""
    import time
    from datetime import datetime, timezone

    while not _meta_retrain_state["stop"]:
        now = datetime.now(timezone.utc)
        # weekday(): Mon=0 ... Fri=4 ... Sun=6
        is_friday_window = (now.weekday() == 4 and now.hour == 4 and now.minute < 35)
        last_run_iso = _meta_retrain_state.get("last_run") or ""
        already_today = last_run_iso[:10] == now.strftime("%Y-%m-%d")

        if is_friday_window and not already_today:
            try:
                _meta_retrain_once()
            except Exception as e:
                print(f"[meta-retrain] loop error: {e}")

        # Sleep ~5 minutes between checks (responsive on shutdown).
        for _ in range(60):
            if _meta_retrain_state["stop"]:
                return
            time.sleep(5)


@app.on_event("startup")
def _start_meta_retrain() -> None:
    if not _BG_TASKS_ENABLED:
        print("[meta-retrain] disabled via RUN_BACKGROUND_TASKS=0")
        return
    if _is_thread_alive(_meta_retrain_state):
        return
    _meta_retrain_state["stop"]   = False
    _meta_retrain_state["thread"] = threading.Thread(target=_meta_retrain_loop, daemon=True)
    _meta_retrain_state["thread"].start()


@app.on_event("shutdown")
def _stop_meta_retrain() -> None:
    _meta_retrain_state["stop"] = True
    _meta_retrain_state["thread"] = None


# ── Pages ─────────────────────────────────────────────────────────────────────

def _render(request: Request, template: str, active_page: str, **ctx):
    """Helper — adds the request + active_page to the template context."""
    return _TEMPLATES.TemplateResponse(
        request, template, {"active_page": active_page, **ctx}
    )


@app.get("/", response_class=HTMLResponse)
async def main_page(request: Request):
    return _render(request, "main.html", "dashboard")


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return _render(request, "login.html", "login", no_nav=True, no_footer=False)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    return _render(request, "dashboard.html", "history")


@app.get("/execute", response_class=HTMLResponse)
async def execute_page(request: Request):
    return _render(request, "execute.html", "analysis")


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    return _render(request, "settings.html", "settings")


# ── Settings (Binance keys) ─────────────────────────────────────────────────

@app.get("/api/settings/binance")
async def settings_get_binance(user: AdminUser):
    """Return whether the current user has Binance keys, plus a masked preview."""
    from memory.trading_memory import get_binance_keys
    from auth.security import decrypt_secret

    raw = get_binance_keys(user["id"])
    if not raw:
        return {"has_keys": False, "use_testnet": False}
    try:
        api_key = decrypt_secret(raw["api_key"])
        preview = api_key[:4] + "…" + api_key[-4:] if len(api_key) > 8 else "••••"
    except Exception:
        preview = None
    return {
        "has_keys":        True,
        "use_testnet":     raw["use_testnet"],
        "api_key_preview": preview,
    }


@app.post("/api/settings/binance")
async def settings_save_binance(payload: dict, user: AdminUser):
    """
    Save (or update) the current user's Binance credentials.

    Safety: switching to LIVE (use_testnet = False) is the most dangerous action
    in the app, so we enforce it on the server too — never trust the client.
    The caller must include `confirm_live: "LIVE"` (case-sensitive) for any
    request that flips the user out of testnet mode.
    """
    from memory.trading_memory import get_binance_keys, update_binance_keys
    from auth.security import encrypt_secret, decrypt_secret

    api_key      = (payload.get("api_key") or "").strip()
    api_secret   = payload.get("api_secret") or ""
    use_testnet  = bool(payload.get("use_testnet", False))
    confirm_live = payload.get("confirm_live") or ""

    existing = get_binance_keys(user["id"])

    # ── Live-mode confirmation: required whenever use_testnet flips to False.
    is_switching_to_live = (not use_testnet) and (
        existing is None or existing.get("use_testnet")  # was testnet (or no keys)
    )
    if is_switching_to_live and confirm_live != "LIVE":
        return {
            "error": (
                "Live trading needs a typed confirmation. "
                "Send confirm_live: \"LIVE\" (uppercase) along with the request."
            ),
            "needs_live_confirmation": True,
        }

    # Allow updating just the testnet flag without re-entering keys
    if not api_key and existing:
        try:
            api_key = decrypt_secret(existing["api_key"])
        except Exception:
            return {"error": "Could not read existing key. Please re-enter both fields."}
    if not api_secret and existing:
        try:
            api_secret = decrypt_secret(existing["secret"])
        except Exception:
            return {"error": "Could not read existing secret. Please re-enter the secret."}

    if not api_key or not api_secret:
        return {"error": "Both API key and secret are required."}

    update_binance_keys(
        user_id           = user["id"],
        api_key_encrypted = encrypt_secret(api_key),
        secret_encrypted  = encrypt_secret(api_secret),
        use_testnet       = use_testnet,
    )
    return {"ok": True, "use_testnet": use_testnet}


@app.get("/api/settings/binance/test")
async def settings_test_binance(user: AdminUser):
    """Test the saved Binance keys by hitting the /account endpoint."""
    from memory.trading_memory import get_binance_keys
    from auth.security import decrypt_secret

    raw = get_binance_keys(user["id"])
    if not raw:
        return {"ok": False, "error": "No Binance keys saved."}

    try:
        api_key = decrypt_secret(raw["api_key"])
        secret  = decrypt_secret(raw["secret"])
    except Exception as e:
        return {"ok": False, "error": f"Decryption failed: {e}"}

    base = "https://testnet.binance.vision" if raw["use_testnet"] else "https://api.binance.com"

    import hmac, hashlib, time
    ts    = int(time.time() * 1000)
    query = f"timestamp={ts}&recvWindow=5000"
    sig   = hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()

    try:
        async with httpx.AsyncClient() as client:
            r = await client.get(
                f"{base}/api/v3/account",
                params  = {"timestamp": ts, "recvWindow": 5000, "signature": sig},
                headers = {"X-MBX-APIKEY": api_key},
                timeout = 8,
            )
        data = r.json()
        if r.status_code != 200:
            return {"ok": False, "error": data.get("msg", f"HTTP {r.status_code}")}
        usdt = next((float(b["free"]) for b in data.get("balances", []) if b["asset"] == "USDT"), None)
        return {
            "ok":           True,
            "account_type": data.get("accountType", "spot").lower(),
            "can_trade":    data.get("canTrade", False),
            "usdt_balance": round(usdt, 2) if usdt is not None else None,
            "testnet":      raw["use_testnet"],
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.delete("/api/settings/binance")
async def settings_delete_binance(user: AdminUser):
    """Remove the current user's stored Binance credentials."""
    from memory.trading_memory import delete_binance_keys
    delete_binance_keys(user["id"])
    return {"ok": True}


@app.get("/api/system/mode")
async def system_mode(user: CurrentUser):
    """
    Tell the frontend whether trading is currently routed to Binance TESTNET or LIVE,
    plus whether keys come from the DB (saved by the user) or from .env fallback.
    """
    try:
        from wallet.binance_executor import _get_credentials, LIVE_BASE
        _, _, base = _get_credentials()
        live = (base == LIVE_BASE)
    except Exception:
        return {"mode": "unknown", "from_db": False, "ok": False}

    # Did we get them from a user row?
    from_db = False
    try:
        from memory.trading_memory import _get_conn
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT 1 FROM users "
                "WHERE is_admin = 1 AND binance_api_key IS NOT NULL LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
        from_db = bool(row)
    except Exception:
        from_db = False

    return {"mode": "live" if live else "testnet", "from_db": from_db, "ok": True}


# ── Settings (Trading Limits — daily loss, max trades, cooldown) ────────────

@app.get("/api/settings/limits")
async def settings_get_limits(user: CurrentUser):
    """Return the user's trading limits + today's usage."""
    from memory.trading_memory import get_trading_limits, load_history
    from datetime import datetime, timezone

    limits = get_trading_limits(user["id"])

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows = load_history(user["id"])
    todays_trades = [r for r in rows if r.get("date") == today and r.get("execution_status") == "executed"]
    todays_loss   = sum(min(0.0, float(r.get("pnl_usdt") or 0)) for r in todays_trades)

    # Consecutive losses ending at the most recent executed trade
    executed = [r for r in rows if r.get("execution_status") == "executed" and r.get("action") in ("BUY", "SELL")]
    streak = 0
    for r in reversed(executed):
        if float(r.get("pnl_usdt") or 0) < 0:
            streak += 1
        else:
            break

    return {
        **limits,
        "today_trades_count": len(todays_trades),
        "today_loss_usdt":    round(todays_loss, 2),
        "loss_streak":        streak,
    }


@app.post("/api/settings/limits")
async def settings_save_limits(payload: dict, user: CurrentUser):
    from memory.trading_memory import update_trading_limits

    def _clamp(v, lo, hi):
        try:    return max(lo, min(hi, float(v)))
        except: return None

    max_daily   = _clamp(payload.get("max_daily_loss_usdt"), 1, 100000)
    max_pos     = _clamp(payload.get("max_position_pct"),   0.01, 1.0)
    max_trades  = _clamp(payload.get("max_trades_per_day"), 1, 100)
    cooldown    = _clamp(payload.get("cooldown_after_losses"), 0, 20)

    update_trading_limits(
        user["id"],
        max_daily_loss_usdt   = max_daily,
        max_position_pct      = max_pos,
        max_trades_per_day    = int(max_trades) if max_trades is not None else None,
        cooldown_after_losses = int(cooldown)   if cooldown   is not None else None,
    )
    return {"ok": True}


# ── Settings (Risk management — drawdown stop-loss) ─────────────────────────

def _current_portfolio_usd() -> float | None:
    """Best-effort live portfolio value in USDT terms."""
    try:
        from wallet.binance_executor import get_balances
        bal = get_balances()
        r = httpx.get(
            "https://api.binance.com/api/v3/ticker/price",
            params={"symbol": "BTCUSDT"}, timeout=5,
        )
        r.raise_for_status()
        price = float(r.json()["price"])
        return round(bal["USDT"] + bal["BTC"] * price, 2)
    except Exception:
        return None


@app.get("/api/settings/risk")
async def settings_get_risk(user: CurrentUser):
    """Return the user's risk settings + live drawdown."""
    from memory.trading_memory import get_risk_settings
    s = get_risk_settings(user["id"])
    current = _current_portfolio_usd()
    peak    = s["peak_portfolio"]
    drawdown_pct = None
    if current is not None and peak and peak > 0:
        drawdown_pct = round(max(0.0, (peak - current) / peak), 4)
    return {
        **s,
        "current_portfolio": current,
        "drawdown_pct":      drawdown_pct,
    }


@app.post("/api/settings/risk")
async def settings_save_risk(payload: dict, user: CurrentUser):
    """Patch any subset of the risk settings. `reset_peak: true` re-baselines the high-water mark."""
    from memory.trading_memory import update_risk_settings, get_risk_settings

    enabled       = payload.get("enabled")
    stop_loss_pct = payload.get("stop_loss_pct")
    reset_peak    = bool(payload.get("reset_peak", False))
    unpause       = bool(payload.get("unpause", False))

    if stop_loss_pct is not None:
        try:
            stop_loss_pct = float(stop_loss_pct)
        except (TypeError, ValueError):
            return {"error": "stop_loss_pct must be a number."}
        if not (0.01 <= stop_loss_pct <= 0.50):
            return {"error": "stop_loss_pct must be between 1% and 50%."}

    update_risk_settings(
        user["id"],
        enabled       = bool(enabled) if enabled is not None else None,
        stop_loss_pct = stop_loss_pct,
        reset_peak    = reset_peak,
        paused        = False if unpause else None,
    )

    # Seed peak with current portfolio when first enabling, so "peak" is meaningful.
    s = get_risk_settings(user["id"])
    if s["enabled"] and (s["peak_portfolio"] is None or reset_peak):
        cur = _current_portfolio_usd()
        if cur is not None:
            update_risk_settings(user["id"], peak_portfolio=cur)

    return {"ok": True}


@app.post("/api/settings/risk/check_now")
async def settings_risk_check_now(user: CurrentUser):
    """Trigger an immediate stop-loss / drawdown check for the current user.
    Lets users verify the safety net works without waiting for the hourly
    background sweep. Errors propagate as a 200 with `error` so the UI can
    show a useful message."""
    from memory.trading_memory import get_risk_settings
    s = get_risk_settings(user["id"])
    if not s.get("enabled"):
        return {"ok": False, "error": "Emergency stop is off — turn it on first."}
    try:
        _risk_check_once()
        # Return the post-check state so the UI can refresh inline.
        s2 = get_risk_settings(user["id"])
        return {"ok": True, "state": s2}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/api/ticker")
async def ticker(user: CurrentUser):
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get("https://api.binance.com/api/v3/ticker/24hr",
                                 params={"symbol": "BTCUSDT"}, timeout=5)
            r.raise_for_status()
            d = r.json()
        return {
            "price":      float(d["lastPrice"]),
            "change_pct": float(d["priceChangePercent"]),
            "high":       float(d["highPrice"]),
            "low":        float(d["lowPrice"]),
            "volume":     float(d["quoteVolume"]),
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/wallet")
async def wallet(user: CurrentUser):
    try:
        from wallet.binance_executor import get_balances
        bal = get_balances(user["id"])
        async with httpx.AsyncClient() as client:
            r = await client.get("https://api.binance.com/api/v3/ticker/price",
                                 params={"symbol": "BTCUSDT"}, timeout=5)
            r.raise_for_status()
            price = float(r.json()["price"])
        return {
            "usdt":      bal["USDT"],
            "btc":       bal["BTC"],
            "btc_price": price,
            "portfolio": round(bal["USDT"] + bal["BTC"] * price, 2),
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/history")
async def history(user: CurrentUser):
    try:
        from memory.trading_memory import load_history
        return {"rows": load_history(user["id"])}
    except Exception as e:
        return {"error": str(e), "rows": []}


@app.get("/api/snapshot")
async def snapshot(user: CurrentUser):
    """Single-shot dashboard snapshot.

    Aggregates wallet + last trade row + active meta-run weights + scheduler
    status into one response so pages don't fan out to 4 endpoints (and so
    the numbers can never disagree across cards on the same page).

    Always returns 200 with partial data on sub-failures — each section has
    its own error key so the UI can render whatever loaded successfully.
    """
    out: dict = {}

    # --- Wallet (live balances + portfolio in USD)
    try:
        from wallet.binance_executor import get_balances
        bal = get_balances(user["id"])
        async with httpx.AsyncClient() as client:
            r = await client.get(
                "https://api.binance.com/api/v3/ticker/price",
                params={"symbol": "BTCUSDT"}, timeout=5,
            )
            r.raise_for_status()
            price = float(r.json()["price"])
        out["wallet"] = {
            "usdt":      bal["USDT"],
            "btc":       bal["BTC"],
            "btc_price": price,
            "portfolio": round(bal["USDT"] + bal["BTC"] * price, 2),
        }
    except Exception as e:
        out["wallet"] = {"error": str(e)}

    # --- Trade history (full log; UI usually only needs the last row)
    try:
        from memory.trading_memory import load_history
        rows = load_history(user["id"])
        out["history"] = {"rows": rows}
        out["last_trade"] = rows[-1] if rows else None
        out["first_trade"] = rows[0] if rows else None
    except Exception as e:
        out["history"]    = {"error": str(e), "rows": []}
        out["last_trade"] = out["first_trade"] = None

    # --- Active meta-run weights (Coach output the next trade will use)
    try:
        from memory.trading_memory import load_latest_meta_run
        run = load_latest_meta_run(user["id"])
        if run and run.get("market_weight") is not None:
            out["weights"] = {
                "market":   float(run["market_weight"]),
                "news":     float(run["news_weight"]),
                "economic": float(run["economic_weight"]),
                "onchain":  float(run["onchain_weight"]),
            }
            out["weights_run_at"] = run.get("run_at")
        else:
            out["weights"] = None
    except Exception as e:
        out["weights"] = {"error": str(e)}

    # --- Portfolio summary (canonical Total Profit / Total Return source)
    # Anchors to live wallet vs first trade's portfolio_before so all pages
    # show the same number.
    try:
        wallet  = out.get("wallet") or {}
        first   = out.get("first_trade") or {}
        Vstart  = float(first.get("portfolio_before") or first.get("portfolio_after") or 0)
        Vend    = float(wallet.get("portfolio") or 0)
        if Vstart > 0 and Vend > 0:
            profit = round(Vend - Vstart, 2)
            ret    = round((Vend - Vstart) / Vstart * 100, 2)
        else:
            profit = ret = None
        out["portfolio"] = {
            "balance_now":    Vend or None,
            "start_capital":  Vstart or None,
            "total_profit":   profit,
            "total_return":   ret,
        }
    except Exception as e:
        out["portfolio"] = {"error": str(e)}

    # --- Scheduler status (auto-trade time)
    try:
        next_run = schedule.next_run()
        out["scheduler"] = {
            "active":   _scheduler_state["active"],
            "time_et":  _scheduler_state["time_et"],
            "next_run": next_run.strftime("%Y-%m-%d %H:%M UTC") if next_run else None,
        }
    except Exception as e:
        out["scheduler"] = {"error": str(e)}

    # --- Decision thresholds (single source of truth for UI threshold bars)
    # `score_*` are the raw 0–1 cutoffs the manager actually compares against.
    # `confidence` is the user-facing "how sure" value: |score − 0.5| × 2.
    try:
        from graph.manager_node import BUY_THRESHOLD, SELL_THRESHOLD, ACT_CONFIDENCE
        out["thresholds"] = {
            "score_buy":   BUY_THRESHOLD,            # e.g. 0.85
            "score_sell":  SELL_THRESHOLD,           # e.g. 0.15
            "confidence":  ACT_CONFIDENCE,           # e.g. 0.70 (= 70% on the user-facing bar)
        }
    except Exception as e:
        out["thresholds"] = {"error": str(e)}

    return out


@app.get("/api/btc_chart")
async def btc_chart(user: CurrentUser):
    """
    Return last 90 days of BTC OHLCV + indicators from the same Binance source
    used by the market agent. Also returns trade history dates for BUY/SELL markers.
    """
    try:
        from data.market import fetch_market_window
        from memory.trading_memory import load_history
        df = fetch_market_window()
        rows = []
        for _, r in df.iterrows():
            rows.append({
                "date":  str(r["date"]),
                "open":  round(float(r["open"]),  2),
                "high":  round(float(r["high"]),  2),
                "low":   round(float(r["low"]),   2),
                "close": round(float(r["close"]), 2),
                "volume":round(float(r["volume"]),2),
                "sma_20":round(float(r["sma_20"]),2) if r["sma_20"]==r["sma_20"] else None,
                "sma_50":round(float(r["sma_50"]),2) if r["sma_50"]==r["sma_50"] else None,
            })
        trades = [
            {"date": t["date"], "action": t["action"], "price": t.get("btc_price")}
            for t in load_history(user["id"])
            if t.get("execution_status") == "executed"
        ]
        return {"candles": rows, "trades": trades}
    except Exception as e:
        return {"error": str(e), "candles": [], "trades": []}


@app.get("/api/backtest")
async def backtest(user: CurrentUser, days: int = 90):
    """Run backtest on last N days using market indicators only."""
    try:
        from backtest import run_backtest
        return run_backtest(days)
    except Exception as e:
        return {"error": str(e)}


# ── Data preview endpoints (real agent inputs) ──────────────────────────────

@app.get("/api/preview/market")
def preview_market(user: AdminUser):
    """Return the exact market summary the Market Agent receives. Admin-only —
    these endpoints are surfaced in the technical Input/Output panes and cost
    real API credits."""
    try:
        from data.market import fetch_market_window
        from graph.market_node import summarize_window
        df = fetch_market_window()
        return summarize_window(df)
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/preview/news")
def preview_news(user: AdminUser):
    """Return the news articles the News Agent will analyze."""
    try:
        from data.news import fetch_btc_news
        articles = fetch_btc_news()
        return {"articles": articles[:10], "total": len(articles)}
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/preview/economic")
def preview_economic(user: AdminUser):
    """Return the macro indicators the Economic Agent receives."""
    try:
        from data.economic import fetch_macro_indicators
        return fetch_macro_indicators()
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/preview/onchain")
def preview_onchain(user: AdminUser):
    """Return the on-chain + derivatives indicators the OnChain Agent receives."""
    try:
        from data.onchain import fetch_onchain_indicators
        return fetch_onchain_indicators()
    except Exception as e:
        return {"error": str(e)}


# ── Confirm trade (step 2 of execution) ─────────────────────────────────────

def _check_trading_limits(user: dict) -> str | None:
    """Pre-flight checks before placing a trade. Returns an error message, or None if ok."""
    from datetime import datetime, timezone
    from memory.trading_memory import get_trading_limits, load_history

    limits = get_trading_limits(user["id"])
    today  = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    rows   = load_history(user["id"])

    # 1) Max trades per day
    todays_executed = [r for r in rows
                       if r.get("date") == today and r.get("execution_status") == "executed"]
    if len(todays_executed) >= limits["max_trades_per_day"]:
        return (f"Daily trade limit reached ({len(todays_executed)} / "
                f"{limits['max_trades_per_day']}). Try again tomorrow or raise the limit in Settings.")

    # 2) Max daily loss
    todays_loss = sum(min(0.0, float(r.get("pnl_usdt") or 0)) for r in todays_executed)
    if abs(todays_loss) >= limits["max_daily_loss_usdt"]:
        return (f"Daily loss limit hit (${abs(todays_loss):.2f} ≥ ${limits['max_daily_loss_usdt']:.2f}). "
                f"Trading paused for today.")

    # 3) Cooldown after consecutive losses
    executed = [r for r in rows if r.get("execution_status") == "executed"
                                 and r.get("action") in ("BUY", "SELL")]
    streak = 0
    for r in reversed(executed):
        if float(r.get("pnl_usdt") or 0) < 0:
            streak += 1
        else:
            break
    if limits["cooldown_after_losses"] > 0 and streak >= limits["cooldown_after_losses"]:
        return (f"Cooldown active — {streak} consecutive losing trades "
                f"(limit {limits['cooldown_after_losses']}). Resolve in Settings to resume.")

    return None


class ConfirmTradeIn(BaseModel):
    """Body schema for /api/confirm_trade."""
    action_override: str | None         = Field(default=None, pattern=r"^(BUY|SELL)$")
    position_pct:    float | None       = Field(default=None, ge=1.0, le=100.0)
    confirm_live:    str | None         = Field(default=None, max_length=8)
    model_config = {"extra": "forbid"}


def _maybe_run_friday_review(user_id: int) -> None:
    """If today is Friday and the user has trades, run the LLM meta review
    in the background. Used to be done synchronously inside save_trade(),
    which blocked the trade response on a slow Anthropic call."""
    from memory.trading_memory import (
        needs_meta_review, get_operation_count, trigger_meta_review,
    )
    if not needs_meta_review(user_id):
        return
    op_n = get_operation_count(user_id)
    if op_n <= 0:
        return

    def _run():
        try:
            trigger_meta_review(user_id, op_n)
        except Exception as e:
            print(f"[meta-review] background failed for user {user_id}: {e}")

    threading.Thread(target=_run, daemon=True).start()


@app.post("/api/confirm_trade")
def confirm_trade(user: AdminUser, body: ConfirmTradeIn = Body(default_factory=ConfirmTradeIn)):
    """
    Execute a trade using the latest analysis state.

    Body fields (all optional):
      action_override  – "BUY" or "SELL" (override the system recommendation)
      position_pct     – 1-100, percentage of available balance to use
      confirm_live     – must equal "LIVE" (uppercase) when Binance is in live mode
    """
    action_override = body.action_override
    position_pct    = body.position_pct
    confirm_live    = body.confirm_live or ""

    # Server-side live-mode gate: refuse the trade unless the caller typed LIVE.
    try:
        from wallet.binance_executor import _get_credentials, LIVE_BASE
        _, _, base = _get_credentials()
        is_live = (base == LIVE_BASE)
    except Exception:
        is_live = False
    if is_live and confirm_live != "LIVE":
        return {
            "error": "Live trading requires confirm_live: \"LIVE\" in the request body.",
            "needs_live_confirmation": True,
        }
    # Pop THIS user's stashed analysis. If it's missing or expired, the user
    # has to run /api/run again — this prevents replaying or confirming
    # someone else's analysis.
    popped = _take_analysis(user["id"])
    if not popped:
        return {"error": "No analysis available. Run analysis first."}
    analysis_state, analysis_ts = popped

    blocked = _check_trading_limits(user)
    if blocked:
        # Re-stash with the ORIGINAL timestamp so the TTL keeps counting down
        # — otherwise a user could sit on a stale analysis indefinitely by
        # bouncing off a limit and confirming much later against very different
        # market data.
        _store_analysis(user["id"], analysis_state, ts=analysis_ts)
        return {"error": blocked, "blocked_by_limits": True}

    try:
        from graph.manager_node import trading_manager_node

        override = None
        if action_override:
            # position_pct comes in as 1..100; manager wants 0..1.
            override = {
                "action":       action_override,
                "position_pct": (position_pct or 10) / 100,
            }

        state = trading_manager_node(analysis_state, user["id"], override=override)
        details = state.get("execution_details") or {}

        # Friday weekly meta review — fire-and-forget so the user gets the
        # trade result back immediately even if Anthropic is slow.
        _maybe_run_friday_review(user["id"])

        return {
            "action":           state.get("action"),
            "score":            state.get("combined_score"),
            "reason":           state.get("action_reason"),
            "execution_status": state.get("execution_status"),
            "order_id":         details.get("order_id"),
            "amount":           details.get("amount"),
            "balance_before":   details.get("balance_before"),
            "balance_after":    details.get("balance_after"),
            "position_pct":     details.get("position_pct"),
        }
    except Exception as e:
        return {"error": str(e)}


# ── Meta-Manager endpoint ────────────────────────────────────────────────────

@app.get("/api/meta")
async def meta(user: CurrentUser):
    """Return full meta-manager state: current weights, scores, history.

    Note on position sizing: this used to be derived by the Meta-Manager,
    but the responsibility moved to the Trading Manager and Risk Gate.
    The endpoint still surfaces the *recorded* position from the latest
    trade so the UI can show a "size used last time" chip.
    """
    try:
        from memory.trading_memory import load_history, load_latest_meta_run
        from graph.meta_manager_node import (
            _lookback_rows, _get_previous_weights, _score_agents,
            _weight_changes,
            _MIN_TRADES_FOR_ADJUSTMENT, _LOOKBACK_DAYS, _EQUAL_WEIGHT,
        )
        from graph.manager_node import (
            ACT_CONFIDENCE, BUY_THRESHOLD, SELL_THRESHOLD, CONFLICT_THRESHOLD,
        )
        from graph.risk_gate import _consecutive_losses

        all_rows    = load_history(user["id"])
        recent      = _lookback_rows(all_rows)
        prev_weights = _get_previous_weights(all_rows)

        executed = [r for r in recent
                    if r.get("execution_status") == "executed"
                    and r.get("action") in ("BUY", "SELL")]

        # Always compute scores from history (used for accuracy panel & weight justification)
        if len(executed) >= _MIN_TRADES_FOR_ADJUSTMENT:
            agent_scores = _score_agents(recent)
        else:
            agent_scores = {n: {"score": 0, "wins": 0, "losses": 0, "skips": 0, "trades": 0}
                           for n in ("market", "news", "economic", "onchain")}

        # Active weights = latest meta_run (what next trade will use), else last trade row, else equal.
        latest_run = load_latest_meta_run(user["id"])
        if latest_run and latest_run.get("market_weight") is not None:
            weights = {
                "market":   float(latest_run["market_weight"]),
                "news":     float(latest_run["news_weight"]),
                "economic": float(latest_run["economic_weight"]),
                "onchain":  float(latest_run["onchain_weight"]),
            }
            if latest_run.get("market_weight_prev") is not None:
                prev_weights = {
                    "market":   float(latest_run["market_weight_prev"]),
                    "news":     float(latest_run["news_weight_prev"]),
                    "economic": float(latest_run["economic_weight_prev"]),
                    "onchain":  float(latest_run["onchain_weight_prev"]),
                }
            changes = (latest_run.get("weight_changes") or "").split(" | ") if latest_run.get("weight_changes") else _weight_changes(prev_weights, weights)
        elif prev_weights:
            weights = prev_weights
            changes = ["No active meta run — reusing last trade weights."]
        else:
            weights = {"market":   _EQUAL_WEIGHT, "news":    _EQUAL_WEIGHT,
                       "economic": _EQUAL_WEIGHT, "onchain": _EQUAL_WEIGHT}
            changes = ["Equal weights — insufficient data"]

        # Recent-history stats. Win rate is the simple "fraction of executed
        # trades that closed in profit" over the lookback window. The volatility
        # regime is read from the last trade row (set by the trading manager).
        recent_executed = [r for r in recent
                           if r.get("execution_status") == "executed"
                           and r.get("action") in ("BUY", "SELL")]
        wins = sum(1 for r in recent_executed if float(r.get("pnl_usdt") or 0) > 0)
        win_rate = (wins / len(recent_executed)) if recent_executed else 0.0
        consec_losses = _consecutive_losses(all_rows)

        last_row   = all_rows[-1] if all_rows else None
        vol_regime = (last_row or {}).get("volatility_regime") or "normal"

        # Active position = latest meta_run, else last trade row, else default 10/90
        last_pos = {"buy_pct": 0.10, "sell_pct": 0.90}
        if latest_run and latest_run.get("position_buy_pct") is not None:
            last_pos = {
                "buy_pct":  float(latest_run["position_buy_pct"]),
                "sell_pct": float(latest_run["position_sell_pct"]),
            }
        elif last_row and last_row.get("position_buy_pct") is not None:
            last_pos = {
                "buy_pct":  float(last_row.get("position_buy_pct")  or 0.10),
                "sell_pct": float(last_row.get("position_sell_pct") or 0.90),
            }

        # Meta-calibrated risk values (act threshold + position base). These
        # change weekly with agent performance. Falls back to defaults when
        # the latest meta run pre-dates the calibration feature.
        from graph.meta_manager_node import (
            _DEFAULT_ACTION_THRESHOLD, _DEFAULT_BUY_PCT_BASE, _DEFAULT_SELL_PCT_BASE,
            _ACTION_THRESHOLD_BOUNDS, _BUY_PCT_BASE_BOUNDS, _SELL_PCT_BASE_BOUNDS,
        )
        if latest_run and latest_run.get("action_threshold") is not None:
            meta_threshold = float(latest_run["action_threshold"])
        else:
            meta_threshold = _DEFAULT_ACTION_THRESHOLD
        meta_position_base = {
            "buy_pct":  (float(latest_run["position_buy_pct"])
                         if (latest_run and latest_run.get("position_buy_pct") is not None)
                         else _DEFAULT_BUY_PCT_BASE),
            "sell_pct": (float(latest_run["position_sell_pct"])
                         if (latest_run and latest_run.get("position_sell_pct") is not None)
                         else _DEFAULT_SELL_PCT_BASE),
        }

        # Build log entries from history. Weight columns moved from "25.0%"
        # strings to floats; format here so the UI keeps showing percentages.
        def _fmt_w(v):
            if v in (None, ""):
                return ""
            try:
                f = float(v)
                return f"{(f if f <= 1 else f/100):.1%}"
            except (TypeError, ValueError):
                return str(v)

        logs = []
        for r in reversed(all_rows[-50:]):
            logs.append({
                "date":       r.get("date", ""),
                "action":     r.get("action", ""),
                "status":     r.get("execution_status", ""),
                "score":      r.get("combined_score", ""),
                "market_w":   _fmt_w(r.get("market_weight")),
                "news_w":     _fmt_w(r.get("news_weight")),
                "economic_w": _fmt_w(r.get("economic_weight")),
                "onchain_w":  _fmt_w(r.get("onchain_weight")),
                "reason":     r.get("action_reason", ""),
                "pnl":        r.get("pnl_usdt", "0"),
                "position_buy_pct":  r.get("position_buy_pct"),
                "position_sell_pct": r.get("position_sell_pct"),
                "volatility_regime": r.get("volatility_regime", ""),
            })

        return {
            "weights": weights,
            "previous_weights": prev_weights,
            "scores": {k: v for k, v in agent_scores.items()},
            "changes": changes,
            "lookback_days": _LOOKBACK_DAYS,
            "min_trades_for_tuning": _MIN_TRADES_FOR_ADJUSTMENT,
            "executed_trades": len(executed),
            "total_rows": len(all_rows),
            "logs": logs,
            "position_size": last_pos,
            "win_rate": round(win_rate, 4),
            "consecutive_losses": consec_losses,
            "volatility_regime": vol_regime,
            "thresholds": {
                # 70% on the user-facing "directional confidence" bar
                "act_confidence": ACT_CONFIDENCE,
                # Underlying score thresholds (mirror of act_confidence around 0.5)
                "buy":            BUY_THRESHOLD,
                "sell":           SELL_THRESHOLD,
                # Per-agent disagreement check (also a confidence number)
                "conflict":       CONFLICT_THRESHOLD,
            },
            # Meta-calibrated risk values (week-by-week tuning).
            "risk_calibration": {
                "action_threshold":   meta_threshold,
                "position_size_base": meta_position_base,
                "bounds": {
                    "action_threshold": list(_ACTION_THRESHOLD_BOUNDS),
                    "buy_pct":          list(_BUY_PCT_BASE_BOUNDS),
                    "sell_pct":         list(_SELL_PCT_BASE_BOUNDS),
                },
                "defaults": {
                    "action_threshold": _DEFAULT_ACTION_THRESHOLD,
                    "buy_pct":          _DEFAULT_BUY_PCT_BASE,
                    "sell_pct":         _DEFAULT_SELL_PCT_BASE,
                },
            },
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/api/meta/latest_run")
async def meta_latest_run(user: CurrentUser):
    """Return the most recent Meta-Manager run (pending or applied)."""
    try:
        from memory.trading_memory import load_latest_meta_run
        run = load_latest_meta_run(user["id"])
        return {"run": run}
    except Exception as e:
        return {"error": str(e), "run": None}


@app.get("/api/meta/reviews")
async def meta_reviews(user: CurrentUser):
    """Return all periodic meta reviews + next-review countdown.

    Reviews now run on Fridays (matching the Meta-Manager schedule) — so the
    UI surfaces "days until Friday" instead of an operation count.
    """
    try:
        from datetime import datetime, timezone
        from memory.trading_memory import load_meta_reviews, get_operation_count

        reviews = load_meta_reviews(user["id"])

        today    = datetime.now(timezone.utc)
        weekday  = today.weekday()                       # Mon=0, Fri=4
        days_to_friday = (4 - weekday) % 7               # 0 means today is Friday
        if days_to_friday == 0:
            next_label = "today"
        elif days_to_friday == 1:
            next_label = "tomorrow"
        else:
            next_label = f"in {days_to_friday} days"

        return {
            "reviews":           reviews,
            "total_operations":  get_operation_count(user["id"]),
            "next_review_label": next_label,
            "days_to_friday":    days_to_friday,
        }
    except Exception as e:
        return {"error": str(e), "reviews": []}


@app.get("/meta", response_class=HTMLResponse)
async def meta_page(request: Request):
    return _render(request, "meta.html", "meta")


# ── Scheduler endpoints ──────────────────────────────────────────────────────

@app.get("/api/scheduler/status")
async def scheduler_status(user: CurrentUser):
    next_run = schedule.next_run()
    return {
        "active":   _scheduler_state["active"],
        "time_et":  _scheduler_state["time_et"],
        "next_run": next_run.strftime("%Y-%m-%d %H:%M UTC") if next_run else None,
    }


@app.post("/api/scheduler/start")
async def scheduler_start(user: AdminUser, time_et: str = "00:00"):
    if _scheduler_state["active"]:
        _stop_scheduler()
    _start_scheduler(time_et)
    next_run = schedule.next_run()
    return {
        "status":  "started",
        "time_et": time_et,
        "next_run": next_run.strftime("%Y-%m-%d %H:%M UTC") if next_run else None,
    }


@app.post("/api/scheduler/stop")
async def scheduler_stop(user: AdminUser):
    _stop_scheduler()
    return {"status": "stopped"}


# ── SSE: run all agents and stream events ─────────────────────────────────────

@app.post("/api/sse_ticket")
def sse_ticket(user: CurrentUser):
    """Mint a short-lived single-use ticket the frontend can pass to
    `/api/run?ticket=...` (EventSource can't carry an Authorization header)."""
    return {"ticket": _mint_sse_ticket(user["id"]), "expires_in": _SSE_TICKET_TTL_SECONDS}


@app.get("/api/run")
def run_agents(mode: str = "full", ticket: str | None = None):
    """
    Server-Sent Events stream.

    Auth: EventSource cannot send custom headers, so this endpoint takes a
    one-time short-lived `?ticket=` minted by POST /api/sse_ticket. The JWT
    never appears in URLs / access logs. We resolve the user up-front and
    stash the analysis per user_id — two people running /api/run at once
    never overwrite each other.

    mode="full"    → run agents + manager (default)
    mode="analyze" → run agents only, store state for /api/confirm_trade

    Event shapes:
      { type: "agent_start",        name: "market|news|economic" }
      { type: "agent_done",         name, signal, confidence, reasons, btc_price? }
      { type: "agent_unavailable",  name }
      { type: "agent_error",        name, error }
      { type: "meta_manager_done",  weights, performance, reason }
      { type: "analysis_complete" }          ← only in analyze mode
      { type: "manager_start" }
      { type: "manager_done",       action, score, reason, execution_status,
                                    order_id?, amount?, balance_before?, balance_after? }
      { type: "manager_error",      error }
      { type: "complete" }
    """
    # Resolve the caller via the one-time ticket minted by /api/sse_ticket.
    from memory.trading_memory import get_user_by_id

    user_id = _redeem_sse_ticket(ticket) if ticket else None
    user = get_user_by_id(user_id) if user_id else None
    if not user:
        def _denied():
            yield _sse({"type": "auth_error",
                        "error": "Sign in to run an analysis."})
            yield _sse({"type": "complete"})
        return StreamingResponse(_denied(), media_type="text/event-stream")
    user_id = user["id"]
    _evict_stale_analyses()

    # ── Rate limit BEFORE we kick off any expensive work. Each run fires 4-5
    # LLM calls; we don't want a stuck client (or a curious tab spammer) to
    # drain the API budget. Hitting the cap returns a single SSE event.
    allowed, retry_after = _check_run_rate_limit(user_id)
    if not allowed:
        def _rate_limited():
            yield _sse({
                "type":        "rate_limited",
                "error":       (f"Too many analyses. Try again in "
                                f"{retry_after}s ({_RATE_LIMIT_RUNS} runs/min max)."),
                "retry_after": retry_after,
            })
            yield _sse({"type": "complete"})
        return StreamingResponse(_rate_limited(), media_type="text/event-stream")

    def generate():
        import queue
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from graph.state import TradingState
        from graph.market_node import market_analysis_node
        from graph.news_node import news_analysis_node
        from graph.economic_node import economic_analysis_node
        from graph.onchain_node import onchain_analysis_node
        from graph.meta_manager_node import meta_manager_node

        state: TradingState = {
            "market_signal": None,   "market_confidence": None,   "market_reasons": None,
            "news_signal": None,     "news_confidence": None,     "news_reasons": None,
            "economic_signal": None, "economic_confidence": None, "economic_reasons": None,
            "onchain_signal": None,  "onchain_confidence": None,  "onchain_reasons": None,
            "btc_price_at_decision": None,
            "agent_weights": None,   "position_size": None,
            "position_size_reasoning": None, "volatility_regime": None,
            "agent_lessons": None,   "meta_report": None,
            "combined_score": None,  "action": None, "action_confidence": None,
            "action_reason": None,   "execution_status": None,    "execution_details": None,
        }

        # ── Start all 5 agents in parallel ──────────────────────────────────
        yield _sse({"type": "agent_start", "name": "market"})
        yield _sse({"type": "agent_start", "name": "news"})
        yield _sse({"type": "agent_start", "name": "economic"})
        yield _sse({"type": "agent_start", "name": "onchain"})
        yield _sse({"type": "agent_start", "name": "meta"})

        results = {}

        def run_market():
            return ("market", market_analysis_node(state))

        def run_news():
            return ("news", news_analysis_node(state))

        def run_economic():
            return ("economic", economic_analysis_node(state))

        def run_onchain():
            return ("onchain", onchain_analysis_node(state))

        def run_meta():
            return ("meta", meta_manager_node(state, user_id))

        events = queue.Queue()

        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(fn) for fn in
                       [run_market, run_news, run_economic, run_onchain, run_meta]]

            for future in as_completed(futures):
                try:
                    name, result = future.result()
                    results[name] = result

                    if name == "market":
                        events.put(_sse({
                            "type": "agent_done", "name": "market",
                            "signal":     result.get("market_signal"),
                            "confidence": result.get("market_confidence"),
                            "reasons":    result.get("market_reasons") or [],
                            "btc_price":  result.get("btc_price_at_decision"),
                        }))
                    elif name == "news":
                        if result.get("news_confidence") is not None:
                            events.put(_sse({
                                "type": "agent_done", "name": "news",
                                "signal":     result.get("news_signal"),
                                "confidence": result.get("news_confidence"),
                                "reasons":    result.get("news_reasons") or [],
                            }))
                        else:
                            events.put(_sse({"type": "agent_unavailable", "name": "news"}))
                    elif name == "economic":
                        events.put(_sse({
                            "type": "agent_done", "name": "economic",
                            "signal":     result.get("economic_signal"),
                            "confidence": result.get("economic_confidence"),
                            "reasons":    result.get("economic_reasons") or [],
                        }))
                    elif name == "onchain":
                        if result.get("onchain_confidence") is not None:
                            events.put(_sse({
                                "type": "agent_done", "name": "onchain",
                                "signal":     result.get("onchain_signal"),
                                "confidence": result.get("onchain_confidence"),
                                "reasons":    result.get("onchain_reasons") or [],
                            }))
                        else:
                            events.put(_sse({"type": "agent_unavailable", "name": "onchain"}))
                    elif name == "meta":
                        report = result.get("meta_report") or {}
                        scores_raw = report.get("agent_scores") or {}
                        scores = {k: v.get("score") if isinstance(v, dict) else None
                                  for k, v in scores_raw.items()}
                        pos = report.get("position_size") or {}
                        events.put(_sse({
                            "type":       "meta_manager_done",
                            "weights":    result.get("agent_weights"),
                            "previous":   report.get("previous_weights"),
                            "scores":     scores,
                            "changes":    report.get("weight_changes"),
                            "reason":     report.get("reasoning"),
                            "trades_seen":report.get("executed_trades_seen", 0),
                            "position_size": pos,
                            "position_reasoning": report.get("position_size_reasoning", ""),
                            "volatility_regime":  report.get("volatility_regime", "normal"),
                            "win_rate":           report.get("win_rate", 0),
                            "consecutive_losses": report.get("consecutive_losses", 0),
                        }))
                except Exception as e:
                    events.put(_sse({"type": "agent_error", "name": "unknown", "error": str(e)}))

        # Yield all queued events
        while not events.empty():
            yield events.get()

        # Merge parallel results into state
        for result in results.values():
            state.update(result)

        # Store analysis state for 2-step execution, scoped to THIS user only.
        _store_analysis(user_id, state)

        if mode == "analyze":
            # Preview the manager's decision (no execution).
            from graph.manager_node import (
                compute_combined_score, _thresholds_from_state,
                _detect_conflict,
            )
            score, summary = compute_combined_score(state)
            conflict, conflict_desc = _detect_conflict(state)
            _, buy_thr, sell_thr = _thresholds_from_state(state)
            if conflict:
                preview_action = "HOLD"
                preview_reason = f"HOLD (Conflict) — {conflict_desc}"
            elif score >= buy_thr:
                preview_action = "BUY"
                preview_reason = f"Score {score:.0%} ≥ {buy_thr:.0%} (bullish). {summary}"
            elif score <= sell_thr:
                preview_action = "SELL"
                preview_reason = f"Score {score:.0%} ≤ {sell_thr:.0%} (bearish). {summary}"
            else:
                preview_action = "HOLD"
                preview_reason = f"Score {score:.0%} in neutral zone. {summary}"

            yield _sse({
                "type":   "analysis_complete",
                "score":  score,
                "action": preview_action,
                "reason": preview_reason,
            })
            return

        # ── Manager ──────────────────────────────────────────────────────────
        yield _sse({"type": "manager_start"})
        try:
            from graph.manager_node import trading_manager_node
            state = trading_manager_node(state, user_id)
            details = state.get("execution_details") or {}
            yield _sse({
                "type":             "manager_done",
                "action":           state["action"],
                "score":            state["combined_score"],
                "reason":           state["action_reason"],
                "execution_status": state["execution_status"],
                "order_id":         details.get("order_id"),
                "amount":           details.get("amount"),
                "balance_before":   details.get("balance_before"),
                "balance_after":    details.get("balance_after"),
            })
            _maybe_run_friday_review(user_id)
        except Exception as e:
            yield _sse({"type": "manager_error", "error": str(e)})

        yield _sse({"type": "complete"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
