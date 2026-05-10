"""
BTC Trading Terminal — FastAPI backend.

Run:  uvicorn api:app --port 8000 --reload
Open: http://localhost:8000
"""

import json
import logging
import os
import threading
from pathlib import Path

import httpx
import schedule
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Body
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

load_dotenv()

# Structured logger for the whole app. Prefer this over print() so background
# loops (scheduler, risk-monitor, meta-retrain) and silent except clauses end
# up in one stream that ops can grep / filter by level.
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("btc")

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
#
# The daily auto-trader fires at one or more admin-configured times each day
# (max 6, e.g. every 6h). Each scheduled tick fans out: it pulls the users who
# opted into THAT specific slot and runs the per-user pipeline for each one.
#
# `times` is the list of local-time HH:MM slots in `tz_name`. The legacy
# single-time variant is gone — callers that used to send `time_et=HH:MM`
# now send `{ "times": [...] }` to /api/scheduler/times.

_scheduler_state = {
    "active":  False,
    "times":   [],            # list[str] of "HH:MM" in tz_name
    "tz_name": "Asia/Riyadh",
    "thread":  None,
}

# ── BUG-008 fix: scheduler failure counter for /api/admin/system_health ─────
# Without this the admin dashboard says "scheduler: active" even when every
# fired slot crashes. We track total failure count, the last error message,
# and when it happened so the operator has a real signal.
_scheduler_failures: dict = {
    "count":      0,
    "last_error": None,
    "last_at":    None,
}
_scheduler_failures_lock = threading.Lock()


def _record_scheduler_failure(scope: str, exc: BaseException) -> None:
    """Record a scheduler/per-user failure for the admin health probe."""
    from datetime import datetime, timezone
    with _scheduler_failures_lock:
        _scheduler_failures["count"] += 1
        _scheduler_failures["last_error"] = f"{scope}: {exc}"[:500]
        _scheduler_failures["last_at"] = datetime.now(timezone.utc).isoformat()


def _get_scheduler_failures_snapshot() -> dict:
    with _scheduler_failures_lock:
        return dict(_scheduler_failures)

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
_LAST_ANALYSIS_TTL_SECONDS = 15 * 60   # 15-min lifetime per user
_last_analysis: dict[int, dict] = {}   # {user_id: {"state": dict, "ts": float}}
_last_analysis_lock = threading.Lock()

# Display-only snapshot of the most recent analysis. Unlike `_last_analysis`
# (which is popped on confirm + has a TTL for replay safety), this slot is
# read-only and never expires — the trade page rehydrates from it on load so
# the previous result stays visible until a new run overwrites it.
_last_analysis_view: dict[int, dict] = {}
_last_analysis_view_lock = threading.Lock()


def _store_analysis(user_id: int, state: dict, ts: float | None = None) -> None:
    """Save a per-user analysis snapshot. `ts` defaults to now; pass the
    original timestamp to keep TTL countdown going across a limit-block re-stash
    (so the user can't sit on a 14-minute-old analysis indefinitely)."""
    import time
    with _last_analysis_lock:
        _last_analysis[user_id] = {"state": dict(state), "ts": ts if ts is not None else time.time()}


def _store_analysis_view(user_id: int, snapshot: dict) -> None:
    """Write the rehydration snapshot — the per-agent + meta + preview payload
    the trade page replays on load to restore the last analysis UI."""
    import time
    with _last_analysis_view_lock:
        _last_analysis_view[user_id] = {**snapshot, "ts": time.time()}


def _peek_analysis_view(user_id: int) -> dict | None:
    """Read-only fetch of the rehydration snapshot. Never expires."""
    with _last_analysis_view_lock:
        entry = _last_analysis_view.get(user_id)
    return dict(entry) if entry else None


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
# plus the Meta-Manager when the user is due for a retune) — that's the most
# expensive endpoint in the app. A bored user clicking "Run analysis" 30
# times in a minute could burn through a whole day of API budget.
#
# We apply a sliding-window limiter per user_id: at most _RATE_LIMIT_RUNS in
# any _RATE_LIMIT_WINDOW_SECONDS. Hits return an `auth_error`-style SSE event
# the frontend can render as a toast.

_RATE_LIMIT_RUNS            = 5     # max analyses per window
_RATE_LIMIT_WINDOW_SECONDS  = 60    # rolling window length


# ── Standard JSON response shape ────────────────────────────────────────────
#
# The eventual target shape is:
#     success: { "ok": true,  "data": { ... } }
#     error:   { "ok": false, "error": { "code": "...", "message": "..." } }
#
# Migrating every route + every frontend consumer to that shape in one pass
# would break pages, so Pass B does an *additive* migration only:
#   - `ok: true|false` is added everywhere it was missing (existing keys kept).
#   - `error_code` (string) is added next to the legacy `error` (string).
#   - The legacy `error` field stays as a plain string because templates do
#     things like `Toast.show(r.error, …)` and `/no binance keys/i.test(d.error)`
#     that assume a string. Future passes can migrate consumers, then collapse
#     the two fields into the nested `{code, message}` form.
#
# Use _ok / _err here for any NEW response, and incrementally for existing
# ones where it doesn't change a field that the frontend reads.

def _ok(**fields) -> dict:
    """Build a success response: `{"ok": True, ...fields}`. Existing keys are
    preserved exactly — this only ensures `ok=True` is present."""
    return {"ok": True, **fields}


def _err(code: str, message: str, **extra) -> dict:
    """Build an error response. Always includes `ok: False`, the legacy
    string `error` (so `body.error` keeps working in templates), and a new
    `error_code` for machine-readable handling.

        code     – stable identifier, e.g. "decryption_failed", "no_keys"
        message  – human-readable string shown to the user
        **extra  – any extra context the route needs to expose (e.g.
                   needs_live_confirmation=True)
    """
    return {"ok": False, "error": message, "error_code": code, **extra}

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


_SCHEDULER_TZ = "Asia/Riyadh"

# Hard ceiling on how many slots an admin can configure. 6 covers the realistic
# cadences (1×/2×/4×/6× daily); higher counts would just thrash users' wallets
# and the LLM budget without adding decision quality.
_MAX_RUN_TIMES = 6


def _validate_run_time(t: str) -> str:
    """Return a normalised "HH:MM" or raise ValueError. Accepts whitespace and
    single-digit hours/minutes for forgiveness on admin input."""
    if not isinstance(t, str):
        raise ValueError(f"time must be a string, got {type(t).__name__}")
    s = t.strip()
    if ":" not in s:
        raise ValueError(f"invalid time {t!r} (expected HH:MM)")
    h, m = s.split(":", 1)
    h_i, m_i = int(h), int(m)
    if not (0 <= h_i <= 23 and 0 <= m_i <= 59):
        raise ValueError(f"time {t!r} out of range (00:00..23:59)")
    return f"{h_i:02d}:{m_i:02d}"


def _normalise_run_times(times: list[str]) -> list[str]:
    """Validate, dedupe, and sort. Empty list is allowed (= no schedule)."""
    seen = set()
    out  = []
    for t in (times or []):
        v = _validate_run_time(t)
        if v not in seen:
            seen.add(v)
            out.append(v)
    out.sort()
    if len(out) > _MAX_RUN_TIMES:
        raise ValueError(f"at most {_MAX_RUN_TIMES} run-times allowed")
    return out


def _local_to_utc_hhmm(time_local: str, tz_name: str) -> str:
    """Convert a local HH:MM (in `tz_name`) to today's HH:MM in UTC. The
    `schedule` library only accepts UTC strings; we convert once at scheduling
    time. DST transitions between scheduling and firing are accepted as a
    rare known limitation — the AST default has no DST anyway."""
    import zoneinfo
    from datetime import datetime
    tz_local = zoneinfo.ZoneInfo(tz_name)
    tz_utc   = zoneinfo.ZoneInfo("UTC")
    today    = datetime.now(tz_local).date()
    h, m     = map(int, time_local.split(":"))
    dt_local = datetime(today.year, today.month, today.day, h, m, tzinfo=tz_local)
    return dt_local.astimezone(tz_utc).strftime("%H:%M")


def _run_trade_for_user(user_id: int) -> dict:
    """Run one full trading cycle synchronously for a single user.

    Mirrors the per-user pipeline used by /api/run (4 analysts in parallel +
    Meta, then trading_manager which actually places the trade on the user's
    Binance wallet). Used by the scheduler's fan-out so each opted-in user
    gets their own decision + trade at each scheduled slot. Errors are
    caught per-stage so one user's API failure never aborts the rest of
    the sweep — caller is expected to wrap individual users in try/except too."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from graph.market_node    import market_analysis_node
    from graph.news_node      import news_analysis_node
    from graph.economic_node  import economic_analysis_node
    from graph.onchain_node   import onchain_analysis_node
    from graph.meta_manager_node import meta_manager_node
    from graph.manager_node      import trading_manager_node

    state = {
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

    jobs = {
        "market":   lambda: market_analysis_node(state),
        "news":     lambda: news_analysis_node(state),
        "economic": lambda: economic_analysis_node(state),
        "onchain":  lambda: onchain_analysis_node(state),
        "meta":     lambda: meta_manager_node(state, user_id),
    }

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(fn): name for name, fn in jobs.items()}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                result = fut.result()
                if isinstance(result, dict):
                    state.update(result)
            except Exception:
                logger.exception("scheduler-fanout: user=%s agent=%s failed", user_id, name)

    try:
        state = trading_manager_node(state, user_id)
    except Exception as e:
        logger.exception("scheduler-fanout: user=%s manager failed", user_id)
        _record_scheduler_failure(f"user={user_id} manager", e)
        state["execution_status"] = "error"
        state["execution_details"] = {"error": str(e)}

    return state


def _run_trading_slot(slot: str) -> None:
    """Fan-out: at scheduled tick `slot`, find every user who opted in and
    run their per-user pipeline. Per-user errors are isolated.

    Defence-in-depth: even if the scheduler thread is alive (e.g. because a
    reload landed mid-day after RUN_BACKGROUND_TASKS was already evaluated),
    re-check the kill switches at fire time. A trade is irreversible once
    placed; refusing to fire is always the safe default."""
    if not _BG_TASKS_ENABLED:
        logger.warning(
            "scheduler: slot=%s SKIPPED — RUN_BACKGROUND_TASKS disabled at fire-time",
            slot,
        )
        return
    if not _scheduler_state.get("active"):
        logger.warning(
            "scheduler: slot=%s SKIPPED — scheduler state is not active at fire-time",
            slot,
        )
        return

    from memory.trading_memory import list_users_opted_into_slot
    try:
        users = list_users_opted_into_slot(slot)
    except Exception as e:
        logger.exception("scheduler: slot=%s could not load opted-in users", slot)
        _record_scheduler_failure(f"slot={slot} load_users", e)
        return
    logger.info("scheduler: slot=%s firing for %d user(s)", slot, len(users))
    for u in users:
        try:
            _run_trade_for_user(u["id"])
        except Exception as e:
            logger.exception("scheduler: slot=%s user=%s CRASHED", slot, u["id"])
            _record_scheduler_failure(f"slot={slot} user={u['id']}", e)


def _start_scheduler(times: list[str], tz_name: str = _SCHEDULER_TZ) -> list[str]:
    """Start the daily scheduler with one or more local-time slots.

    `times` are HH:MM strings in `tz_name` (default Asia/Riyadh, AST = UTC+3).
    Returns the normalised+sorted list that's actually scheduled. Empty list
    is treated as "stop" — no jobs are registered."""
    import functools

    schedule.clear()
    times_norm = _normalise_run_times(times)

    if not times_norm:
        _scheduler_state["active"]  = False
        _scheduler_state["times"]   = []
        _scheduler_state["tz_name"] = tz_name
        _scheduler_state["thread"]  = None
        return []

    for t in times_norm:
        # `schedule.at(time_str, tz=...)` interprets time_str in the given tz.
        # Earlier code converted t → UTC and called .at(utc_str) without `tz`,
        # but `schedule` then interprets the bare string in the *system* local
        # zone — so on a non-UTC host the slot fired ~system_offset hours
        # late (and on this Asia/Riyadh host, never within the same day). Pass
        # the local time + tz_name and let the library do the conversion.
        # functools.partial binds the slot string into the scheduled callable
        # so each fired job knows which user-list to fan out to. Without this
        # all jobs would share one slot identity and we couldn't route.
        schedule.every().day.at(t, tz=tz_name).do(functools.partial(_run_trading_slot, t))

    _scheduler_state["active"]  = True
    _scheduler_state["times"]   = times_norm
    _scheduler_state["tz_name"] = tz_name
    if not _is_thread_alive(_scheduler_state):
        _scheduler_state["thread"] = threading.Thread(target=_scheduler_loop, daemon=True)
        _scheduler_state["thread"].start()
    return times_norm


def _stop_scheduler() -> None:
    """Stop the scheduler. The background thread exits at its next tick when
    it sees active=False; we don't join() so callers don't block on a 30s
    sleep cycle."""
    _scheduler_state["active"] = False
    _scheduler_state["times"]  = []
    schedule.clear()
    _scheduler_state["thread"] = None


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


# ── Risk monitor (hourly drawdown check) ────────────────────────────────────

def _risk_check_once() -> None:
    """
    Hourly risk-monitoring sweep — observe-only.

    For each user with risk_enabled=1:
      - update peak high-water mark
      - if drawdown ≥ stop_loss_pct → log a warning, send an alert email,
        and pause auto-trading (so the scheduler stops opening new positions)

    The monitor never places a BUY/SELL itself. All buy/sell decisions are
    owned by the agentic pipeline (`/execute`) so that every executed trade
    has a full agent-snapshot, meta-snapshot, and decision-context recorded.
    Auto-liquidation here would create trade rows with no signals, no
    weights, and no explainability — which broke replayability when this
    behavior existed in earlier versions.

    Errors in one user never abort the whole sweep.
    """
    from datetime import datetime, timezone
    from memory.trading_memory import (
        list_risk_enabled_users, update_risk_settings, get_user_by_id,
    )
    from wallet.binance_executor import get_balances
    from notifications.email_notify import send_trade_notification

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
    except Exception:
        logger.exception("risk-monitor: could not fetch BTC price; skipping sweep")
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
            except Exception:
                logger.warning("risk-monitor: no wallet for user %s (likely unset Binance keys); skipping", uid)
                continue
            current = round(bal["USDT"] + bal["BTC"] * btc_price, 2)

            peak = u.get("risk_peak_portfolio") or current
            new_peak = max(peak, current)

            threshold = float(u.get("risk_stop_loss_pct") or 0.50)
            drawdown  = (new_peak - current) / new_peak if new_peak > 0 else 0.0

            update_risk_settings(
                uid,
                peak_portfolio = new_peak,
                last_check     = now_iso,
            )

            if drawdown >= threshold:
                # 1) LOG — the warning lands in the application log so ops
                #    can correlate with anything else happening on that user.
                logger.warning(
                    "risk-monitor: drawdown breach for user %s — %.2f%% >= %.2f%% "
                    "(portfolio $%.2f, peak $%.2f) — pausing auto-trading. "
                    "No SELL placed: liquidation is the user's call.",
                    uid, drawdown * 100, threshold * 100, current, new_peak,
                )

                # 2) PAUSE — flip auto-trading off so the scheduler stops
                #    opening new positions for this user. Existing BTC stays
                #    on the books; the user decides whether to liquidate.
                update_risk_settings(uid, paused=True)

                # 3) ALERT — best-effort email notification. Re-uses the
                #    existing trade-notification template with a synthetic
                #    state shaped as an "error" so subject/body render
                #    consistently with other risk emails. Failure here is
                #    non-fatal — pause is what matters.
                try:
                    user = get_user_by_id(uid)
                    user_email = user.get("email") if user else None
                    send_trade_notification({
                        "action":                "RISK_ALERT",
                        "execution_status":      "error",
                        "btc_price_at_decision": btc_price,
                        "combined_score":        None,
                        "action_reason": (
                            f"Drawdown {drawdown:.2%} ≥ stop-loss "
                            f"{threshold:.2%}. Auto-trading paused. "
                            f"No SELL placed by the risk monitor — review "
                            f"and act manually if you want to liquidate."
                        ),
                        "execution_details": {
                            "order_id":       None,
                            "amount":         None,
                            "balance_before": bal,
                            "balance_after":  bal,
                            "trigger":        "drawdown_alert",
                            "user_email":     user_email,
                        },
                    })
                except Exception:
                    logger.exception("risk-monitor: alert email failed for user %s", uid)
        except Exception:
            logger.exception("risk-monitor: error for user %s", uid)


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
        except Exception:
            backoff = min(backoff * 2 if backoff else 30, 600)
            logger.exception("risk-monitor: sweep error — backing off %ds", backoff)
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
#
# The default stays "1" so production deployments don't silently lose their
# scheduler/risk-monitor on the next boot. But an *unset* value is logged
# loudly at startup so demo/local runs can't drift into firing trades by
# accident — that's how the Asia/Riyadh 18:00 fan-out fired during the
# frozen-presentation window.
_BG_TASKS_RAW       = os.getenv("RUN_BACKGROUND_TASKS")
_BG_TASKS_ENABLED   = (_BG_TASKS_RAW or "1") != "0"
_BG_TASKS_UNSET     = _BG_TASKS_RAW is None


@app.on_event("startup")
def _log_startup_safety_banner() -> None:
    """Single multi-line summary at boot so the operator can see at a glance
    whether the process is in a "frozen for demo" state or live-trading.
    Always runs, regardless of the env value — silence at startup is what
    lets unsafe states slip through unnoticed."""
    try:
        from memory.trading_memory import get_admin_run_times, _get_conn
    except Exception:
        get_admin_run_times = lambda: []  # type: ignore[assignment]
        _get_conn = None  # type: ignore[assignment]

    try:
        admin_times = get_admin_run_times() or []
    except Exception:
        admin_times = []

    opted_in_count = "?"
    if _get_conn is not None:
        try:
            conn = _get_conn()
            try:
                row = conn.execute(
                    "SELECT COUNT(*) AS n FROM users "
                    "WHERE auto_trade_enabled = 1 "
                    "  AND COALESCE(admin_suspended, 0) = 0 "
                    "  AND COALESCE(risk_paused, 0)     = 0"
                ).fetchone()
                opted_in_count = int(row["n"]) if row else 0
            finally:
                conn.close()
        except Exception:
            opted_in_count = "?"

    logger.info(
        "──────── BTC Trading Terminal — startup safety banner ────────"
    )
    logger.info("RUN_BACKGROUND_TASKS raw=%r effective=%s",
                _BG_TASKS_RAW, "ENABLED" if _BG_TASKS_ENABLED else "DISABLED")
    if _BG_TASKS_UNSET:
        logger.warning(
            "RUN_BACKGROUND_TASKS is not set — defaulting to ENABLED. "
            "For demo/local runs use:  RUN_BACKGROUND_TASKS=0 uvicorn api:app --port 8765"
        )
    logger.info("scheduler:     %s  (tz=%s)",
                "enabled" if _BG_TASKS_ENABLED else "disabled", _SCHEDULER_TZ)
    logger.info("risk-monitor:  %s",
                "enabled" if _BG_TASKS_ENABLED else "disabled")
    logger.info("meta-retrain:  %s",
                "enabled" if _BG_TASKS_ENABLED else "disabled")
    logger.info("auto_trade_times (admin): %s", admin_times or "(none configured)")
    logger.info("users with auto_trade_enabled=1 (and not suspended/paused): %s",
                opted_in_count)
    logger.info(
        "─────────────────────────────────────────────────────────────"
    )


@app.on_event("startup")
def _start_risk_monitor() -> None:
    if not _BG_TASKS_ENABLED:
        logger.info("risk-monitor: disabled via RUN_BACKGROUND_TASKS=0")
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


@app.on_event("startup")
def _autostart_daily_scheduler() -> None:
    """Restore the admin's saved schedule on boot. If no admin times have ever
    been saved (fresh install / pre-multi-time install) we do NOT autostart —
    silently firing on a hardcoded default would surprise users. Admin saves
    times via /api/scheduler/times, which both persists and restarts."""
    if not _BG_TASKS_ENABLED:
        logger.info("scheduler: disabled via RUN_BACKGROUND_TASKS=0")
        return
    if _scheduler_state["active"]:
        return
    try:
        from memory.trading_memory import get_admin_run_times
        times = get_admin_run_times()
        if not times:
            logger.info("scheduler: no admin run-times saved — staying off until configured")
            return
        scheduled = _start_scheduler(times, _SCHEDULER_TZ)
        logger.info("scheduler: auto-started with %s (%s)", scheduled, _SCHEDULER_TZ)
    except Exception:
        logger.exception("scheduler: auto-start failed")


# ── Meta-retrain sweep (rolling 7-day cadence; 04:30 UTC daily wake) ────────
# The loop wakes once per day; per-user retune eligibility is decided inside
# `meta_manager_node` via `_is_meta_run_due` (≥7 days since the user's last
# run). Calendar day-of-week no longer matters — Bitcoin trades 24/7.

def _meta_retrain_once() -> None:
    """
    Daily Meta-Manager sweep. We iterate every user; the meta node itself
    skips users whose last run is <7 days old, so the sweep is cheap on
    days when nothing is due. Errors per user never abort the rest.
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
        except Exception:
            logger.exception("meta-retrain: failed for user %s", r["id"])
    _meta_retrain_state["last_run"] = datetime.now(timezone.utc).isoformat()


def _meta_retrain_loop() -> None:
    """Background loop — wakes daily at 04:30 UTC; per-user 7-day rule arbitrates."""
    import time
    from datetime import datetime, timezone

    while not _meta_retrain_state["stop"]:
        now = datetime.now(timezone.utc)
        is_sweep_window = (now.hour == 4 and now.minute < 35)
        last_run_iso = _meta_retrain_state.get("last_run") or ""
        already_today = last_run_iso[:10] == now.strftime("%Y-%m-%d")

        if is_sweep_window and not already_today:
            try:
                _meta_retrain_once()
            except Exception:
                logger.exception("meta-retrain: loop error")

        # Sleep ~5 minutes between checks (responsive on shutdown).
        for _ in range(60):
            if _meta_retrain_state["stop"]:
                return
            time.sleep(5)


@app.on_event("startup")
def _start_meta_retrain() -> None:
    if not _BG_TASKS_ENABLED:
        logger.info("meta-retrain: disabled via RUN_BACKGROUND_TASKS=0")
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


@app.get("/welcome", response_class=HTMLResponse)
async def welcome_page(request: Request):
    """Legacy URL — `/welcome` and `/landing` had ~80% duplicate content with
    different sample numbers. Pass D consolidates into `/landing`. We redirect
    rather than 404 so any external link, email, or bookmark keeps working."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/landing", status_code=308)


@app.get("/landing", response_class=HTMLResponse)
async def landing_page(request: Request):
    return _render(request, "landing.html", "landing")


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):
    return _render(request, "login.html", "login", no_nav=True, no_footer=False)


@app.get("/dashboard")
async def dashboard_page(request: Request):
    """The dedicated dashboard page is being rebuilt — for now redirect to the
    Overview page (/), which already carries the live portfolio + recent
    activity. 308 keeps method/cache semantics safe for any external links or
    bookmarks. Templated `dashboard.html` is left on disk as dead code."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/", status_code=308)


@app.get("/execute", response_class=HTMLResponse)
async def execute_page(request: Request):
    return _render(request, "execute.html", "analysis")


@app.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request):
    return _render(request, "settings.html", "settings")


@app.get("/admin/users", response_class=HTMLResponse)
async def admin_users_page(request: Request):
    # Page-level access is open; the page is hidden from non-admins via the
    # `admin-only` CSS class on the nav link, and every API endpoint it calls
    # enforces AdminUser server-side.
    return _render(request, "admin_users.html", "admin-users", active_admin="users")


# ── Admin hub pages (Pass D) ────────────────────────────────────────────────
# Each admin page is a thin shell whose access is gated client-side via the
# `admin-only` nav link in `partials/_nav.html` plus app.js redirects, AND
# server-side via the AdminUser dependency on every JSON route they consume.
# Same contract as /admin/users.

@app.get("/admin", response_class=HTMLResponse)
async def admin_home_page(request: Request):
    """Admin dashboard hub — system health snapshot + links to the other
    admin pages. Surfaces the technical signals previously buried inside
    /."""
    return _render(request, "admin_home.html", "admin-home", active_admin="home")


@app.get("/admin/meta", response_class=HTMLResponse)
async def admin_meta_page(request: Request):
    """Full Meta-Manager details: weights, thresholds, run history,
    reviews, charts. Mirrors `/meta` but pinned to admin view."""
    return _render(request, "admin_meta.html", "admin-meta", active_admin="meta")


@app.get("/admin/decisions", response_class=HTMLResponse)
async def admin_decisions_page(request: Request):
    """Decision audit: per-trade agent inputs/outputs, manager gates,
    raw API responses, model meta. Sources from existing trade history
    rows (no new endpoint required)."""
    return _render(request, "admin_decisions.html", "admin-decisions", active_admin="decisions")


# ── Settings (Binance keys) ─────────────────────────────────────────────────

@app.get("/api/settings/binance")
async def settings_get_binance(user: CurrentUser):
    """Return whether the current user has Binance keys, plus a masked preview."""
    from memory.trading_memory import get_binance_keys
    from auth.security import decrypt_secret

    raw = get_binance_keys(user["id"])
    if not raw:
        return _ok(has_keys=False, use_testnet=False)
    try:
        api_key = decrypt_secret(raw["api_key"])
        preview = api_key[:4] + "…" + api_key[-4:] if len(api_key) > 8 else "••••"
    except Exception:
        logger.exception("settings/binance: failed to decrypt key preview for user %s", user["id"])
        preview = None
    return _ok(
        has_keys        = True,
        use_testnet     = raw["use_testnet"],
        api_key_preview = preview,
    )


@app.post("/api/settings/binance")
async def settings_save_binance(payload: dict, user: CurrentUser):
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
        return _err(
            "needs_live_confirmation",
            "Live trading needs a typed confirmation. "
            "Send confirm_live: \"LIVE\" (uppercase) along with the request.",
            needs_live_confirmation = True,
        )

    # Allow updating just the testnet flag without re-entering keys
    if not api_key and existing:
        try:
            api_key = decrypt_secret(existing["api_key"])
        except Exception:
            logger.exception("settings/binance: failed to decrypt existing key for user %s", user["id"])
            return _err("decrypt_key_failed", "Could not read existing key. Please re-enter both fields.")
    if not api_secret and existing:
        try:
            api_secret = decrypt_secret(existing["secret"])
        except Exception:
            logger.exception("settings/binance: failed to decrypt existing secret for user %s", user["id"])
            return _err("decrypt_secret_failed", "Could not read existing secret. Please re-enter the secret.")

    if not api_key or not api_secret:
        return _err("missing_credentials", "Both API key and secret are required.")

    update_binance_keys(
        user_id           = user["id"],
        api_key_encrypted = encrypt_secret(api_key),
        secret_encrypted  = encrypt_secret(api_secret),
        use_testnet       = use_testnet,
    )
    return _ok(use_testnet=use_testnet)


@app.get("/api/settings/binance/test")
async def settings_test_binance(user: CurrentUser):
    """Test the saved Binance keys by hitting the /account endpoint."""
    from memory.trading_memory import get_binance_keys
    from auth.security import decrypt_secret

    raw = get_binance_keys(user["id"])
    if not raw:
        return _err("no_keys", "No Binance keys saved.")

    try:
        api_key = decrypt_secret(raw["api_key"])
        secret  = decrypt_secret(raw["secret"])
    except Exception as e:
        logger.exception("settings/binance/test: decryption failed for user %s", user["id"])
        return _err("decryption_failed", f"Decryption failed: {e}")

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
            return _err("binance_http_error", data.get("msg", f"HTTP {r.status_code}"))
        usdt = next((float(b["free"]) for b in data.get("balances", []) if b["asset"] == "USDT"), None)
        return _ok(
            account_type = data.get("accountType", "spot").lower(),
            can_trade    = data.get("canTrade", False),
            usdt_balance = round(usdt, 2) if usdt is not None else None,
            testnet      = raw["use_testnet"],
        )
    except (httpx.HTTPError, ValueError) as e:
        logger.exception("settings/binance/test: account check failed for user %s", user["id"])
        return _err("binance_unreachable", str(e))


@app.delete("/api/settings/binance")
async def settings_delete_binance(user: CurrentUser):
    """Remove the current user's stored Binance credentials."""
    from memory.trading_memory import delete_binance_keys
    delete_binance_keys(user["id"])
    return _ok()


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
        logger.exception("system/mode: could not resolve Binance credentials/base URL")
        # Frontend reads `.mode` and `.ok`; keep both fields so the legacy
        # contract (mode=unknown, ok=false on probe failure) still works.
        return _err("credentials_unresolved", "Could not determine trading mode.",
                    mode="unknown", from_db=False)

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
        logger.exception("system/mode: failed to check admin Binance key presence")
        from_db = False

    return _ok(mode=("live" if live else "testnet"), from_db=from_db)


# ── Settings (Risk management — drawdown stop-loss) ─────────────────────────

def _current_portfolio_usd(user_id: int | None = None) -> float | None:
    """Best-effort live portfolio value in USDT terms for the given user."""
    try:
        from wallet.binance_executor import get_balances
        bal = get_balances(user_id)
        r = httpx.get(
            "https://api.binance.com/api/v3/ticker/price",
            params={"symbol": "BTCUSDT"}, timeout=5,
        )
        r.raise_for_status()
        price = float(r.json()["price"])
        return round(bal["USDT"] + bal["BTC"] * price, 2)
    except Exception:
        logger.exception("portfolio_usd: failed to compute live portfolio for user %s", user_id)
        return None


@app.get("/api/settings/risk")
async def settings_get_risk(user: CurrentUser):
    """Return the user's risk settings + live drawdown."""
    from memory.trading_memory import get_risk_settings
    s = get_risk_settings(user["id"])
    current = _current_portfolio_usd(user["id"])
    peak    = s["peak_portfolio"]
    drawdown_pct = None
    if current is not None and peak and peak > 0:
        drawdown_pct = round(max(0.0, (peak - current) / peak), 4)
    return _ok(
        **s,
        current_portfolio = current,
        drawdown_pct      = drawdown_pct,
    )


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
            return _err("invalid_stop_loss", "stop_loss_pct must be a number.")
        if not (0.01 <= stop_loss_pct <= 0.50):
            return _err("invalid_stop_loss", "stop_loss_pct must be between 1% and 50%.")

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
        cur = _current_portfolio_usd(user["id"])
        if cur is not None:
            update_risk_settings(user["id"], peak_portfolio=cur)

    return _ok()


@app.post("/api/settings/risk/check_now")
async def settings_risk_check_now(user: CurrentUser):
    """Trigger an immediate stop-loss / drawdown check for the current user.
    Lets users verify the safety net works without waiting for the hourly
    background sweep. Errors propagate as a 200 with `error` so the UI can
    show a useful message."""
    from memory.trading_memory import get_risk_settings
    s = get_risk_settings(user["id"])
    if not s.get("enabled"):
        return _err("risk_disabled", "Emergency stop is off — turn it on first.")
    try:
        _risk_check_once()
        # Return the post-check state so the UI can refresh inline.
        s2 = get_risk_settings(user["id"])
        return _ok(state=s2)
    except Exception as e:
        logger.exception("settings/risk/check_now: failed for user %s", user["id"])
        return _err("risk_check_failed", str(e))


# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/api/ticker")
async def ticker(user: CurrentUser):
    try:
        async with httpx.AsyncClient() as client:
            r = await client.get("https://api.binance.com/api/v3/ticker/24hr",
                                 params={"symbol": "BTCUSDT"}, timeout=5)
            r.raise_for_status()
            d = r.json()
        return _ok(
            price      = float(d["lastPrice"]),
            change_pct = float(d["priceChangePercent"]),
            high       = float(d["highPrice"]),
            low        = float(d["lowPrice"]),
            volume     = float(d["quoteVolume"]),
        )
    except (httpx.HTTPError, KeyError, ValueError) as e:
        logger.exception("api/ticker: failed to fetch BTC ticker")
        return _err("ticker_unavailable", str(e))


@app.get("/api/wallet")
async def wallet(user: CurrentUser):
    try:
        from wallet.binance_executor import get_balances
        from memory.trading_memory import reconcile_open_qty
        bal = get_balances(user["id"])
        async with httpx.AsyncClient() as client:
            r = await client.get("https://api.binance.com/api/v3/ticker/price",
                                 params={"symbol": "BTCUSDT"}, timeout=5)
            r.raise_for_status()
            price = float(r.json()["price"])

        # Layer 2 reconciliation: compare DB open lots vs live Binance BTC.
        # Returns None when within tolerance, dict {sum_open_qty, live_btc,
        # diff_btc, tolerance_btc} when divergent. Surfaced to the frontend
        # so banner/Dashboard can show a reconciliation prompt — and
        # consumed server-side by the SELL gate to block trades while the
        # divergence is unresolved.
        recon = reconcile_open_qty(user["id"], bal["BTC"])
        if recon:
            logger.warning(
                "api/wallet: open_qty divergence user=%s %s",
                user["id"], recon,
            )

        return _ok(
            usdt           = bal["USDT"],
            btc            = bal["BTC"],
            btc_price      = price,
            portfolio      = round(bal["USDT"] + bal["BTC"] * price, 2),
            reconciliation = recon,   # null = clean, dict = divergent
        )
    except Exception as e:
        # main.html does `/no binance keys/i.test(d.error)` to differentiate
        # "no keys saved" from a real wallet failure, so we keep the error
        # message text the way it has been (str(e)) for that regex.
        logger.exception("api/wallet: failed for user %s", user["id"])
        return _err("wallet_unavailable", str(e))


@app.post("/api/reconcile/btc")
async def reconcile_btc(user: CurrentUser, body: dict = Body(default_factory=dict)):
    """
    Operator-controlled reconciliation: when /api/wallet reports a
    divergence between DB SUM(open_qty) and live Binance BTC, the user
    types `RECONCILE` to confirm and we collapse the newest excess
    open lots until the DB matches Binance.

    Body shape:
        {"confirm": "RECONCILE"}

    Same defensive contract as the live-mode confirmation: case-sensitive
    match required to prevent accidental clicks. Affected rows are flipped
    to `execution_status = 'reconciliation_pending'` with `open_qty = 0`,
    so the audit trail is preserved and FIFO/open-positions stay correct.

    Direction note: this only collapses the case where DB > Binance (the
    phantom-lot case). DB < Binance means Binance has BTC the system
    didn't record (deposit, manual buy, testnet reset) — caller would need
    to record the missing trades manually; that's not a phantom-lot
    problem and isn't auto-fixed.
    """
    confirm = (body.get("confirm") or "")
    if confirm != "RECONCILE":
        return _err(
            "needs_reconcile_confirmation",
            "Type RECONCILE (uppercase) in `confirm` to proceed.",
        )

    try:
        from wallet.binance_executor import get_balances
        from memory.trading_memory import (
            reconcile_open_qty, reconcile_collapse_excess_open_qty,
        )

        bal = get_balances(user["id"])
        recon = reconcile_open_qty(user["id"], bal["BTC"])
        if not recon:
            return _ok(
                applied      = False,
                rows_changed = 0,
                reason       = "Already in sync — nothing to reconcile.",
                live_btc     = bal["BTC"],
            )

        # DB < Binance: not a phantom-lot situation, don't auto-collapse.
        if recon["diff_btc"] < 0:
            return _err(
                "binance_has_more_btc",
                (
                    "Binance shows MORE BTC than the database has open lots "
                    "for. This isn't a phantom-lot issue — looks like a "
                    "deposit, manual trade, or testnet reset. Record the "
                    "missing activity manually instead of running collapse."
                ),
                reconciliation = recon,
            )

        result = reconcile_collapse_excess_open_qty(user["id"], bal["BTC"])
        return _ok(**result)
    except Exception as e:
        logger.exception("api/reconcile/btc: failed for user %s", user["id"])
        return _err("reconcile_failed", str(e))


@app.get("/api/history")
async def history(user: CurrentUser):
    try:
        from memory.trading_memory import load_history
        rows = load_history(user["id"])
        # ── PR1 fix: don't mislabel mark-to-market deltas as PnL ──────────
        # `pnl_usdt` is computed on every row as `portfolio_after −
        # prev_portfolio_after`, which is meaningful only on executed
        # BUY/SELL legs. On HOLD/error/skipped rows it's the bot's mark-to-
        # market fluctuation across the prior position — easily mistaken for
        # realized PnL on a row that never transacted (and the row's own
        # `realised_pnl_usdt` is correctly 0/null on those rows). Strip
        # `pnl_usdt` from anything that isn't a real execution so the UI
        # can't misread it. The `realised_pnl_usdt` column stays — it's
        # already gated to closing legs at write time.
        # Status set inlined — the named EXECUTED_STATUSES constant lives
        # in an in-flight diff outside this PR's scope.
        for r in rows:
            if not (
                (r.get("execution_status") or "") in ("executed", "executed_via_stoploss")
                and (r.get("action") or "").upper() in ("BUY", "SELL")
            ):
                r["pnl_usdt"] = None
        return _ok(rows=rows)
    except Exception as e:
        logger.exception("api/history: load_history failed for user %s", user["id"])
        # Keep `rows: []` so the frontend can still render an empty table.
        return _err("history_unavailable", str(e), rows=[])


# ── Dashboard endpoints (PR1) ───────────────────────────────────────────────
#
# Two endpoints feed the redesigned /dashboard:
#   /api/dashboard/state    — aggregate snapshot (status + latest decision +
#                             portfolio + open position + period metrics +
#                             recent activity)
#   /api/dashboard/series   — equity curve + HODL benchmark, period-scoped
#
# Sample-size gating returns null with a `reason` field for any metric below
# its MIN_SAMPLES floor — the UI renders "— (N=2, need 5)" instead of a
# misleading zero. Equity series uses the execution-driven invariant in
# memory.compute_equity_series so HOLDs / errors can never spike the chart.

def _parse_period(period: str) -> tuple[str | None, str | None]:
    """Map a period pill ("24h"/"7d"/"30d"/"90d"/"all") to (start_iso, end_iso).

    Returns (None, None) for "all" (no bound). Returns (today−Nd, today)
    for "7d"/"30d"/"90d". For "24h", returns (yesterday, today) — the
    hero strip's 24h sparkline cell expresses its intent in the URL even
    though the date-string range matches "1d". An unrecognised value
    defaults to "30d" — the safest single window when the caller fat-
    fingers a query string.
    """
    from datetime import datetime, timezone, timedelta
    today = datetime.now(timezone.utc).date()
    p = (period or "").strip().lower()
    if p == "all":
        return (None, None)
    days_map = {"24h": 1, "7d": 7, "30d": 30, "90d": 90}
    days = days_map.get(p, 30)
    start = today - timedelta(days=days)
    return (start.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))


def _next_run_at_iso(times: list[str], tz_name: str) -> str | None:
    """Next scheduled run as an ISO UTC timestamp, or None if no slots.

    Walks today's slots first; any slot still in the future returns
    immediately. Otherwise rolls to tomorrow's earliest slot. We don't
    consider weekends / market holidays — the scheduler runs every day, the
    risk gate handles "no liquid market" downstream.
    """
    if not times:
        return None
    import zoneinfo
    from datetime import datetime, timedelta, timezone as _tz
    try:
        tz = zoneinfo.ZoneInfo(tz_name)
    except Exception:
        return None
    now = datetime.now(tz)
    candidates: list[datetime] = []
    for t in times:
        try:
            hh, mm = t.split(":")
            h, m = int(hh), int(mm)
        except (ValueError, AttributeError):
            continue
        # Today's slot (if still ahead) and tomorrow's slot (always a
        # candidate). Picking min() across both gives "next" naturally.
        today_slot = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if today_slot > now:
            candidates.append(today_slot)
        candidates.append(today_slot + timedelta(days=1))
    if not candidates:
        return None
    return min(candidates).astimezone(_tz.utc).isoformat()


def _gated_period_metrics(rows_in_window: list[dict]) -> dict:
    """Period metrics with sample-size floors applied.

    `rows_in_window` is the user's already-window-filtered rows (any status).
    n_executions counts only executed BUY/SELL legs — that's what statistical
    metrics anchor to. Below each metric's MIN_SAMPLES floor we return null
    with a `reason` field; the UI renders "— (N=k, need N)" instead of a
    misleading zero. Bot/HODL return percentages have no floor — they're
    always well-defined from the equity series anchors.
    """
    from config import MIN_SAMPLES

    # Status set inlined — see note in /api/history above.
    executions = [
        r for r in rows_in_window
        if (r.get("execution_status") or "") in ("executed", "executed_via_stoploss")
        and (r.get("action") or "").upper() in ("BUY", "SELL")
    ]
    n_exec = len(executions)

    def _gate(metric: str, value, floor_key: str):
        floor = MIN_SAMPLES.get(floor_key, 0)
        if n_exec < floor:
            return {"value": None, "reason": "insufficient_executions",
                    "n": n_exec, "need": floor}
        return {"value": value, "n": n_exec}

    # Win rate — fraction of closing legs (SELL) with positive realised PnL.
    closes = [r for r in executions if (r.get("action") or "").upper() == "SELL"]
    wins   = sum(1 for r in closes if float(r.get("realised_pnl_usdt") or 0.0) > 0)
    win_rate_value = (wins / len(closes) * 100.0) if closes else None

    # Drawdown — peak-to-trough on portfolio_after across executions only,
    # consistent with the equity-series invariant (HOLDs don't move equity,
    # so they can't define a peak or trough either).
    max_dd = 0.0
    peak   = None
    for r in executions:
        v = float(r.get("portfolio_after") or 0.0)
        if v <= 0:
            continue
        if peak is None or v > peak:
            peak = v
        elif peak and peak > 0:
            dd = (peak - v) / peak
            if dd > max_dd:
                max_dd = dd

    # Sharpe — mean / stddev of per-execution simple returns. Below 20
    # executions this is dominated by noise, hence the floor.
    sharpe_value: float | None = None
    if n_exec >= 2:
        rets: list[float] = []
        prev = None
        for r in executions:
            v = float(r.get("portfolio_after") or 0.0)
            if v <= 0:
                continue
            if prev and prev > 0:
                rets.append((v - prev) / prev)
            prev = v
        if len(rets) >= 2:
            mean = sum(rets) / len(rets)
            var  = sum((x - mean) ** 2 for x in rets) / (len(rets) - 1)
            std  = var ** 0.5
            if std > 0:
                # Annualise assuming ~252 trading days; Sharpe scales by √N.
                # Risk-free rate omitted (small for our horizons; adding it
                # is a one-line change when we have a clean source).
                sharpe_value = (mean / std) * (252 ** 0.5)

    # Avg hold time — FIFO match BUYs against SELLs in chronological order;
    # each closed BUY-portion contributes one (sell_ts − buy_ts) duration.
    # The mean across those durations is the avg hold for the window.
    # Sample-size gate uses count of *closing legs* (executed SELLs) rather
    # than count of duration entries — matches the spec's "AVG HOLD —
    # (N=0)" semantic where N is closed positions.
    from datetime import datetime as _dt
    def _parse_ts(ts_str):
        if not ts_str:
            return None
        try:
            return _dt.fromisoformat(str(ts_str).replace(" ", "T"))
        except (ValueError, TypeError):
            return None

    buy_queue: list[list] = []
    hold_seconds: list[float] = []
    for r in executions:
        action  = (r.get("action") or "").upper()
        qty_delta = abs(float(r.get("btc_after") or 0.0) - float(r.get("btc_before") or 0.0))
        if qty_delta <= 0:
            continue
        if action == "BUY":
            ts = _parse_ts(r.get("ts_utc"))
            if ts:
                buy_queue.append([ts, qty_delta])
        elif action == "SELL":
            sell_ts = _parse_ts(r.get("ts_utc"))
            if not sell_ts:
                continue
            qty_to_close = qty_delta
            while qty_to_close > 1e-12 and buy_queue:
                buy_ts, buy_qty = buy_queue[0]
                consumed = min(buy_qty, qty_to_close)
                hold_seconds.append((sell_ts - buy_ts).total_seconds())
                qty_to_close       -= consumed
                buy_queue[0][1]    -= consumed
                if buy_queue[0][1] <= 1e-12:
                    buy_queue.pop(0)

    avg_hold_seconds = (sum(hold_seconds) / len(hold_seconds)) if hold_seconds else None

    # Sample-size gate counts SELLs (closed positions), not durations.
    n_closes = sum(1 for r in executions if (r.get("action") or "").upper() == "SELL")
    avg_hold_floor = MIN_SAMPLES.get("avg_hold_time", 0)
    if n_closes < avg_hold_floor:
        avg_hold_gated = {"value": None, "reason": "insufficient_executions",
                          "n": n_closes, "need": avg_hold_floor}
    else:
        avg_hold_gated = {"value": round(avg_hold_seconds, 1) if avg_hold_seconds is not None else None,
                          "n": n_closes}

    return {
        "n_executions": n_exec,
        "win_rate":     _gate("win_rate",     round(win_rate_value, 2) if win_rate_value is not None else None,
                              "win_rate"),
        "max_dd_pct":   _gate("max_dd_pct",   round(max_dd * 100.0, 2),
                              "max_drawdown"),
        "sharpe":       _gate("sharpe",       round(sharpe_value, 3) if sharpe_value is not None else None,
                              "sharpe"),
        "avg_hold_seconds": avg_hold_gated,
    }


@app.get("/api/dashboard/series")
async def dashboard_series(user: CurrentUser, period: str = "30d"):
    """Equity series + HODL benchmark + decision markers, period-scoped.

    Response:
      { ok, period,
        points: [{t, bot_value, hodl_value}, ...],
        decisions_overlay: [{t, type, executed, source}, ...] }

    Equity series (`points`) follows the execution-driven invariant — see
    memory.compute_equity_series. The first point is an explicit anchor at
    period_start so bot and HODL share that value (apples-to-apples).

    `decisions_overlay` (PR3) is one entry per in-window decision row,
    tagged with `type` (BUY/SELL/HOLD), `executed` (true if the row
    actually moved the wallet), and `source` ("agent" | "auto_stoploss").
    The chart paints these as small markers below the x-axis (▲ BUY,
    ▼ SELL, • HOLD) so the user can see when decisions cluster vs. the
    equity step-shape. Executed/non-executed differ visually (filled vs.
    outlined glyph) so an errored BUY is distinguishable from a real one.
    """
    from memory.trading_memory import compute_equity_series, load_history
    start, end = _parse_period(period)
    try:
        points = compute_equity_series(user["id"], start, end)
    except Exception as e:
        logger.exception("api/dashboard/series: failed for user %s", user["id"])
        return _err("series_unavailable", str(e),
                    period=period, points=[], decisions_overlay=[])

    # Decisions overlay — every row inside the window, plus its source
    # discriminator. Cheap second pass over the user's history; we read it
    # once via load_history above (compute_equity_series also reads it,
    # but we keep the calls separate so the helper stays focused on the
    # equity invariant — the read is bounded by user_id and the SQLite
    # query is sub-millisecond at our row counts).
    decisions: list[dict] = []
    try:
        rows = load_history(user["id"])
        for r in rows:
            date = (r.get("date") or "")[:10]
            if start and date < start:
                continue
            if end and date > end:
                continue
            action = (r.get("action") or "").upper()
            if action not in ("BUY", "SELL", "HOLD"):
                continue
            is_exec = (
                (r.get("execution_status") or "")
                in ("executed", "executed_via_stoploss")
                and action in ("BUY", "SELL")
            )
            ctx_raw = r.get("decision_context_json") or ""
            source  = "auto_stoploss" if "binance_auto_record" in str(ctx_raw) else "agent"
            decisions.append({
                "t":        r.get("ts_utc") or r.get("date") or "",
                "type":     action,
                "executed": is_exec,
                "source":   source,
            })
    except Exception:
        # Decisions overlay is decorative — keep the equity points even if
        # the secondary pass fails. The chart still renders the lines.
        logger.exception("api/dashboard/series: decisions_overlay failed for user %s", user["id"])

    return _ok(period=period, points=points, decisions_overlay=decisions)


@app.get("/api/dashboard/state")
async def dashboard_state(user: CurrentUser, period: str = "30d"):
    """Aggregate state snapshot for the redesigned /dashboard.

    Bundles: bot status (alive/last/next), portfolio totals, latest
    decision (with agent votes), open position summary, period metrics
    (sample-size-gated), and the last 10 decisions/executions tagged with
    a `source` discriminator ("agent" | "auto_stoploss") so the UI can
    render auto-stoploss fills as their own row type.
    """
    from datetime import datetime, timezone, timedelta
    from memory.trading_memory import (
        load_history,
        get_user_run_times, get_admin_run_times,
    )

    user_id = user["id"]
    try:
        rows = load_history(user_id)
    except Exception as e:
        logger.exception("api/dashboard/state: load_history failed for user %s", user_id)
        return _err("state_unavailable", str(e))

    # ── Bot status ─────────────────────────────────────────────────────────
    # `last_check_at` is the most-recent row's ts_utc — the bot wrote a row,
    # therefore the bot ran. `status` derives from the in-process scheduler
    # state plus a recency heuristic: errored if the failure counter ticked
    # within the last hour, live if the scheduler thread is active, paused
    # otherwise. uptime_pct_30d would need a separate run-log infra to
    # compute honestly; null for now and let PR1 ship without that gate.
    last_check_at = (rows[-1].get("ts_utc") if rows else None) or None
    failures      = _get_scheduler_failures_snapshot()
    last_fail_at  = failures.get("last_at")
    bot_status    = "live"
    try:
        if last_fail_at:
            fail_dt = datetime.fromisoformat(str(last_fail_at).replace("Z", "+00:00"))
            if datetime.now(timezone.utc) - fail_dt < timedelta(hours=1):
                bot_status = "errored"
    except (ValueError, TypeError):
        pass
    if bot_status != "errored" and not _scheduler_state.get("active"):
        bot_status = "paused"

    user_times  = get_user_run_times(user_id) or get_admin_run_times() or []
    tz_name     = _scheduler_state.get("tz_name") or _SCHEDULER_TZ
    next_run    = _next_run_at_iso(user_times, tz_name)

    bot_block = {
        "status":         bot_status,
        "last_check_at":  last_check_at,
        "next_check_at":  next_run,
        "tz_name":        tz_name,
        "uptime_pct_30d": None,   # deferred — needs run-log infra
        "last_error":     failures.get("last_error"),
    }

    # ── Portfolio (latest snapshot) ────────────────────────────────────────
    # Read from the most-recent row's after-fields. Avoids a per-request
    # Binance call on the user-facing dashboard. The wallet endpoint is
    # still the source of truth for the live page, but state aggregates
    # what we have on hand without external I/O.
    portfolio_block: dict = {
        "total_usdt": None, "cash_usdt": None, "btc_amount": None,
        "btc_mark":   None, "opened_at":  None,
    }
    if rows:
        last_row = rows[-1]
        first    = rows[0]
        cash     = float(last_row.get("usdt_after") or 0.0)
        btc      = float(last_row.get("btc_after")  or 0.0)
        mark     = float(last_row.get("btc_price")  or 0.0)
        portfolio_block = {
            "total_usdt": round(cash + btc * mark, 2),
            "cash_usdt":  round(cash, 2),
            "btc_amount": round(btc, 8),
            "btc_mark":   round(mark, 2),
            "opened_at":  first.get("ts_utc") or first.get("date"),
        }

    # ── Latest decision (always the very last row, regardless of period) ──
    latest_decision = None
    if rows:
        d = rows[-1]
        agent_votes = {
            "market":   {"signal":     d.get("market_signal"),
                         "confidence": d.get("market_confidence")},
            "news":     {"signal":     d.get("news_signal"),
                         "confidence": d.get("news_confidence")},
            "economic": {"signal":     d.get("economic_signal"),
                         "confidence": d.get("economic_confidence")},
            "onchain":  {"signal":     d.get("onchain_signal"),
                         "confidence": d.get("onchain_confidence")},
        }
        latest_decision = {
            "ts_utc":            d.get("ts_utc"),
            "date":              d.get("date"),
            "action":             d.get("action"),
            "execution_status":  d.get("execution_status"),
            "combined_score":    d.get("combined_score"),
            "action_reason":     d.get("action_reason"),
            "agent_votes":       agent_votes,
            "btc_price":         d.get("btc_price"),
            "operation_number":  d.get("operation_number"),
        }

    # ── Open position (sum of unconsumed BUY lots) ────────────────────────
    open_btc      = 0.0
    open_anchor   = None
    weighted_cost = 0.0
    for r in rows:
        if (r.get("action") or "").upper() == "BUY" \
           and (r.get("execution_status") or "") == "executed":
            q = float(r.get("open_qty") or 0.0)
            if q > 1e-12:
                open_btc       += q
                px              = float(r.get("btc_price") or 0.0)
                weighted_cost  += q * px
                open_anchor     = open_anchor or r.get("ts_utc")
    open_position = None
    if open_btc > 1e-12:
        avg_entry = (weighted_cost / open_btc) if open_btc > 0 else 0.0
        mark      = float(rows[-1].get("btc_price") or 0.0) if rows else 0.0
        open_position = {
            "size_btc":        round(open_btc, 8),
            "avg_entry_price": round(avg_entry, 2),
            "current_mark":    round(mark, 2),
            "unrealized_pnl":  round((mark - avg_entry) * open_btc, 2)
                               if (mark > 0 and avg_entry > 0) else None,
            "opened_at":       open_anchor,
        }

    # ── Period metrics + bot/HODL returns ─────────────────────────────────
    start_iso, end_iso = _parse_period(period)
    if start_iso:
        rows_in_window = [r for r in rows
                          if (r.get("date") or "")[:10] >= start_iso
                          and (r.get("date") or "")[:10] <= (end_iso or "9999")]
    else:
        rows_in_window = list(rows)

    metrics = _gated_period_metrics(rows_in_window)

    # Bot/HODL returns derived from the same series the chart will plot —
    # one source of truth. compute_equity_series is cheap (no DB writes,
    # one history read which we'd be doing anyway).
    bot_return_pct  = None
    hodl_return_pct = None
    try:
        from memory.trading_memory import compute_equity_series
        series = compute_equity_series(user_id, start_iso, end_iso)
        if len(series) >= 2:
            anchor = series[0]
            tail   = series[-1]
            base   = float(anchor.get("bot_value") or 0.0)
            if base > 0:
                bot_return_pct  = round(
                    (float(tail.get("bot_value")  or 0.0) - base) / base * 100.0, 2)
                hodl_return_pct = round(
                    (float(tail.get("hodl_value") or 0.0) - base) / base * 100.0, 2)
    except Exception:
        logger.exception("api/dashboard/state: equity series failed for user %s", user_id)

    period_metrics = {
        "period":         period,
        "bot_return_pct": bot_return_pct,
        "hodl_return_pct": hodl_return_pct,
        **metrics,
    }

    # ── Recent activity (last 10, with source discriminator) ──────────────
    # Auto-stop-loss fills are inserted by record_external_stoploss_sell with
    # a sentinel marker in decision_context_json — they have no agent votes
    # and a synthetic action_reason. Tag them as `source: auto_stoploss` so
    # the UI can render them as a distinct row type instead of a fake HOLD/
    # SELL decision row.
    def _row_source(r: dict) -> str:
        ctx_raw = r.get("decision_context_json") or ""
        if "binance_auto_record" in str(ctx_raw):
            return "auto_stoploss"
        return "agent"

    recent_activity = []
    for r in rows[-10:][::-1]:   # newest first
        is_exec = (
            (r.get("execution_status") or "") in ("executed", "executed_via_stoploss")
            and (r.get("action") or "").upper() in ("BUY", "SELL")
        )
        recent_activity.append({
            "ts_utc":             r.get("ts_utc"),
            "date":               r.get("date"),
            "source":             _row_source(r),
            "action":             r.get("action"),
            "execution_status":   r.get("execution_status"),
            "combined_score":     r.get("combined_score"),
            "action_reason":      r.get("action_reason"),
            "btc_price":          r.get("btc_price"),
            "amount":             r.get("amount"),
            "realised_pnl_usdt":  r.get("realised_pnl_usdt") if is_exec else None,
            "is_execution":       is_exec,
        })

    return _ok(
        bot=bot_block,
        portfolio=portfolio_block,
        latest_decision=latest_decision,
        open_position=open_position,
        period_metrics=period_metrics,
        recent_activity=recent_activity,
    )


# ── Admin: cross-user performance metrics ───────────────────────────────────

def _user_performance(rows: list[dict]) -> dict | None:
    """Compute CR / annualized AR / max drawdown / vs-BTC alpha from a single
    user's trades table rows (already ordered by date ASC).

    All values are anchored to the trade-table snapshots: V_start is the very
    first trade's `portfolio_before` and V_end is the last trade's
    `portfolio_after`. We deliberately do NOT call the live wallet here —
    iterating Binance balances for every user from the admin endpoint would be
    slow, would require their API keys, and would tie the metric to a moving
    BTC mid-price instead of a stable per-trade snapshot.

    Performance metrics anchor to the *executed* ledger only. Reconciliation_
    pending / skipped / error rows are excluded so a quarantined tail row
    (e.g. a phantom-BUY caught by Layer-1 reconciliation, like trade #10 in
    the demo data) cannot inflate cumulative return or pollute the drawdown
    walk. Audit views still see every row via /api/history; this filter is
    only for performance numbers.
    """
    rows = [r for r in (rows or []) if r.get("execution_status") == "executed"]
    if not rows:
        return None

    first = rows[0]
    last  = rows[-1]
    v_start = float(first.get("portfolio_before") or first.get("portfolio_after") or 0)
    v_end   = float(last.get("portfolio_after")   or 0)
    if v_start <= 0 or v_end <= 0:
        return None

    # CR (cumulative return %) is the textbook formula from §1.1.2.
    cr = (v_end - v_start) / v_start * 100.0

    # Annualized AR scales CR to a 1-year horizon. We use the date span between
    # the first and last trade rows; a single-day span falls back to days=1 so
    # we don't divide by zero. Fewer than ~30 days of history makes AR very
    # noisy, but we still surface it — the UI can flag a low-confidence badge.
    from datetime import datetime
    def _parse(d):
        try:
            return datetime.strptime(str(d)[:10], "%Y-%m-%d")
        except (ValueError, TypeError):
            return None
    d0, d1 = _parse(first.get("date")), _parse(last.get("date"))
    days_active = max(1, (d1 - d0).days) if (d0 and d1) else 1
    try:
        ar = ((v_end / v_start) ** (365.0 / days_active) - 1.0) * 100.0
    except (ValueError, ZeroDivisionError, OverflowError):
        ar = None

    # Max drawdown: largest peak-to-trough drop on the realised equity curve.
    # We walk `portfolio_after` left-to-right, track the running high-water
    # mark, and keep the worst (peak − trough) / peak ratio seen.
    max_dd = 0.0
    peak   = v_start
    for r in rows:
        v = float(r.get("portfolio_after") or 0)
        if v <= 0:
            continue
        if v > peak:
            peak = v
        elif peak > 0:
            dd = (peak - v) / peak
            if dd > max_dd:
                max_dd = dd
    drawdown_pct = max_dd * 100.0

    return {
        "v_start":      round(v_start, 2),
        "v_end":        round(v_end, 2),
        "days_active":  days_active,
        "trades":       len(rows),
        "cr":           round(cr, 2),
        "ar":           round(ar, 2) if ar is not None else None,
        "drawdown_pct": round(drawdown_pct, 2),
        "first_date":   str(first.get("date") or ""),
        "last_date":    str(last.get("date")  or ""),
    }


@app.get("/api/admin/performance")
def admin_performance(user: AdminUser):
    """System- and per-user performance metrics for the admin dashboard.

    Per user: cumulative return (CR), annualized return (AR), max drawdown,
    and CR-vs-BTC alpha. The system row aggregates by summing every user's
    starting capital and final portfolio so a small user can't skew the
    result the way a simple average of percentages would.
    """
    from memory.trading_memory import list_users_with_trades, load_history

    users_out = []
    sum_start = 0.0
    sum_end   = 0.0
    earliest_start = None
    latest_end     = None
    for u in list_users_with_trades():
        try:
            rows = load_history(u["id"])
        except Exception:
            logger.exception("admin/performance: load_history failed for user %s", u.get("id"))
            continue
        perf = _user_performance(rows)
        if not perf:
            continue

        users_out.append({
            "user_id":   u["id"],
            "email":     u.get("email") or "",
            "full_name": u.get("full_name") or "",
            "is_admin":  bool(u.get("is_admin")),
            **perf,
        })
        sum_start += perf["v_start"]
        sum_end   += perf["v_end"]

        # Track the widest date span across all users for the system AR.
        if earliest_start is None or perf["first_date"] < earliest_start:
            earliest_start = perf["first_date"]
        if latest_end is None or perf["last_date"] > latest_end:
            latest_end = perf["last_date"]

    system: dict = {
        "users":     len(users_out),
        "v_start":   round(sum_start, 2),
        "v_end":     round(sum_end, 2),
        "cr":        None,
        "ar":        None,
        "first_date": earliest_start,
        "last_date":  latest_end,
    }
    if sum_start > 0 and sum_end > 0:
        system["cr"] = round((sum_end - sum_start) / sum_start * 100.0, 2)
        if earliest_start and latest_end:
            from datetime import datetime
            try:
                d0 = datetime.strptime(earliest_start[:10], "%Y-%m-%d")
                d1 = datetime.strptime(latest_end[:10],     "%Y-%m-%d")
                days = max(1, (d1 - d0).days)
                system["ar"] = round(((sum_end / sum_start) ** (365.0 / days) - 1.0) * 100.0, 2)
            except (ValueError, OverflowError):
                pass
    return _ok(system=system, users=users_out)


@app.get("/api/admin/system_health")
def admin_system_health(user: AdminUser):
    """Operational pulse for the admin System-Health strip on the dashboard.

    Aggregates four signals across all users so the operator can see at a
    glance whether the pipeline is alive and behaving:
      - last_run     : most recent trade row (date + action + execution_status)
      - scheduler    : in-process scheduler thread + next scheduled run
      - errors_last30: count of execution_status='error' in the last 30 trades
      - last_meta    : most recent meta_runs row (run_at + triggered_by)

    All fields tolerate empty datasets (returns nulls rather than 500ing) so
    a fresh install renders sensibly without a single trade in the DB.
    """
    from memory.trading_memory import _get_conn

    out: dict = {
        "last_run":      None,
        "scheduler":     None,
        "errors_last30": None,
        "last_meta":     None,
    }

    # --- Last trade row (across all users)
    try:
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT date, action, execution_status, action_reason "
                "FROM trades ORDER BY ts_utc DESC LIMIT 1"
            ).fetchone()
            out["last_run"] = dict(row) if row else None

            # Errors in the last 30 trades, regardless of user
            err_row = conn.execute(
                "SELECT COUNT(*) AS c FROM ("
                "  SELECT execution_status FROM trades "
                "  ORDER BY ts_utc DESC LIMIT 30"
                ") WHERE execution_status = 'error'"
            ).fetchone()
            total_row = conn.execute(
                "SELECT COUNT(*) AS c FROM ("
                "  SELECT 1 FROM trades ORDER BY ts_utc DESC LIMIT 30"
                ")"
            ).fetchone()
            out["errors_last30"] = {
                "errors": err_row["c"] if err_row else 0,
                "total":  total_row["c"] if total_row else 0,
            }

            # Last meta-manager re-tune (across all users)
            meta_row = conn.execute(
                "SELECT run_at, triggered_by FROM meta_runs "
                "ORDER BY id DESC LIMIT 1"
            ).fetchone()
            out["last_meta"] = dict(meta_row) if meta_row else None
        finally:
            conn.close()
    except Exception as e:
        logger.exception("admin/system_health: DB probe failed")
        out["error"] = str(e)

    # --- Scheduler state (in-process — no DB lookup)
    try:
        next_run = schedule.next_run()
        out["scheduler"] = {
            "active":   _scheduler_state["active"],
            "times":    list(_scheduler_state.get("times") or []),
            "tz_name":  _scheduler_state.get("tz_name", "Asia/Riyadh"),
            "next_run": next_run.strftime("%Y-%m-%d %H:%M UTC") if next_run else None,
            # BUG-008 fix: surface the failure counter so the admin dashboard
            # shows the scheduler as unhealthy when its fired slots are crashing,
            # even though the thread itself is still alive.
            "failures": _get_scheduler_failures_snapshot(),
        }
    except Exception as e:
        logger.exception("admin/system_health: scheduler probe failed")
        out["scheduler"] = {"active": False, "error": str(e)}

    return _ok(**out)


# ── Admin: Users page ───────────────────────────────────────────────────────

def _user_status(u: dict) -> str:
    """One-word status for the admin Users table. Order matters — admin
    suspension wins over stop-loss, which wins over the user's own toggle."""
    if u.get("admin_suspended"):
        return "suspended"
    if u.get("risk_paused"):
        return "stopped_out"
    if u.get("auto_trade_enabled"):
        return "active"
    return "inactive"


def _mask_email(email: str | None) -> str:
    """Server-side email mask. The full address never leaves /api/admin/users
    by default; revealing it goes through /reveal which writes an audit row.
    Defense-in-depth: a malicious admin (or a stolen JWT) inspecting the
    network panel only sees masked addresses."""
    if not email or "@" not in email:
        return email or ""
    name, _, domain = email.partition("@")
    if len(name) <= 2:
        masked = name
    else:
        masked = name[0] + "***" + name[-1]
    return f"{masked}@{domain}"


@app.get("/api/admin/users")
def admin_users_list(user: AdminUser):
    """Full user roster for the admin Users page. One row per user (including
    those with zero trades), enriched with current portfolio value, recent
    activity, and lightweight performance metrics. Heavier metrics (CR, AR,
    drawdown, vs-BTC) are reused from `_user_performance` so the leaderboard
    on /dashboard and this page stay numerically consistent."""
    from memory.trading_memory import list_all_users_with_metrics, load_history

    out = []
    for u in list_all_users_with_metrics():
        rows = []
        try:
            rows = load_history(u["id"])
        except Exception:
            logger.exception("admin/users: load_history failed for user %s", u.get("id"))
            rows = []

        perf = _user_performance(rows) if rows else None

        # Sparkline: last 30 portfolio_after points from EXECUTED rows only —
        # reconciliation_pending tails carry an internally inconsistent
        # `portfolio_after` and would create a misleading dip in the trend.
        spark = []
        if rows:
            executed = [r for r in rows if r.get("execution_status") == "executed"]
            tail = executed[-30:]
            spark = [round(float(r.get("portfolio_after") or 0.0), 2) for r in tail]

        # Current portfolio value: prefer derivation from safe components over
        # trusting the historical `portfolio_after` snapshot. `last_btc` is now
        # SUM(open_qty over executed BUYs) — already excludes reconciliation_
        # pending lots — and `last_usdt` / `last_btc_price` come from the
        # latest *executed* row, so the derived value is source-safe even if
        # the user's tail row is reconciliation_pending. Falls back to the
        # last executed-row `portfolio_after` only if we have no price.
        usdt = float(u.get("last_usdt")      or 0)
        btc  = float(u.get("last_btc")       or 0)
        px   = float(u.get("last_btc_price") or 0)
        if px:
            portfolio_now = round(usdt + btc * px, 2)
        else:
            portfolio_now = u.get("last_portfolio")

        out.append({
            "user_id":         u["id"],
            "email":           _mask_email(u.get("email")),
            "full_name":       u.get("full_name") or "",
            "is_admin":        bool(u.get("is_admin")),
            "created_at":      u.get("created_at"),
            "has_keys":        bool(u.get("has_keys")),
            "use_testnet":     bool(u.get("use_testnet")),
            "auto_enabled":    bool(u.get("auto_trade_enabled")),
            "admin_suspended": bool(u.get("admin_suspended")),
            "risk_paused":     bool(u.get("risk_paused")),
            "status":          _user_status(u),
            "trade_count":     int(u.get("trade_count") or 0),
            "last_trade_date": u.get("last_trade_date"),
            "portfolio_now":   portfolio_now,
            "btc_position":    float(u.get("last_btc") or 0.0),
            "sparkline":       spark,
            "cr":              perf["cr"]            if perf else None,
            "ar":              perf["ar"]            if perf else None,
            "drawdown_pct":    perf["drawdown_pct"]  if perf else None,
        })

    # System aggregates for the KPI strip.
    total_aum = sum(u["portfolio_now"] or 0 for u in out)
    active_24h = sum(
        1 for u in out
        if u["last_trade_date"] and u["last_trade_date"] >= _yyyy_mm_dd_offset(-1)
    )
    return _ok(
        users=out,
        totals={
            "count":       len(out),
            "active_24h":  active_24h,
            "total_aum":   round(total_aum, 2),
            "with_keys":   sum(1 for u in out if u["has_keys"]),
            "suspended":   sum(1 for u in out if u["admin_suspended"]),
        },
    )


def _yyyy_mm_dd_offset(days: int) -> str:
    from datetime import datetime, timedelta, timezone
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%d")


def _request_fingerprint(request: Request) -> tuple[str | None, str | None]:
    """Pull (ip, user_agent) for audit rows. The IP comes from the first
    X-Forwarded-For hop if present so we get the real client behind a proxy,
    otherwise the direct peer."""
    xff = request.headers.get("x-forwarded-for")
    ip = (xff.split(",")[0].strip() if xff else None) or (
        request.client.host if request.client else None
    )
    return ip, request.headers.get("user-agent")


@app.post("/api/admin/users/{target_id}/suspend")
def admin_user_suspend(
    target_id: int, request: Request, user: AdminUser, body: dict = Body(...)
):
    """Toggle admin suspension on a user. Body: {"suspended": bool}.
    Suspending also clears auto_trade_enabled so the scheduler stops picking
    them up; un-suspending does NOT re-enable auto-trading — that's intentionally
    on the user to opt back in. Every flip writes an audit_log row."""
    from memory.trading_memory import set_user_suspended, get_user_by_id, append_audit

    if int(target_id) == int(user["id"]):
        return _err("self_suspend_forbidden", "You can't suspend your own admin account.")

    target = get_user_by_id(target_id)
    if not target:
        return _err("user_not_found", "User not found.")

    suspended = bool(body.get("suspended"))
    set_user_suspended(target_id, suspended, admin_id=user["id"])

    ip, ua = _request_fingerprint(request)
    append_audit(
        actor_id=user["id"],
        action="user.suspend" if suspended else "user.unsuspend",
        target_id=target_id,
        metadata={"target_email": target.get("email")},
        ip=ip, user_agent=ua,
    )
    return _ok(user_id=target_id, suspended=suspended)


@app.post("/api/admin/users/{target_id}/reveal")
def admin_user_reveal_email(
    target_id: int, request: Request, user: AdminUser
):
    """Return the full email for one user and record the access in audit_log.
    The list endpoint masks every email by default; admins must explicitly
    reveal each one, and that reveal leaves a trail."""
    from memory.trading_memory import get_user_by_id, append_audit

    target = get_user_by_id(target_id)
    if not target:
        return _err("user_not_found", "User not found.")

    ip, ua = _request_fingerprint(request)
    append_audit(
        actor_id=user["id"],
        action="user.email_reveal",
        target_id=target_id,
        ip=ip, user_agent=ua,
    )
    return _ok(user_id=target_id, email=target.get("email") or "")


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
        return _ok(**summarize_window(df))
    except Exception as e:
        logger.exception("preview/market: failed")
        return _err("preview_failed", str(e))


@app.get("/api/preview/news")
def preview_news(user: AdminUser):
    """Return the news articles the News Agent will analyze."""
    try:
        from data.news import fetch_btc_news
        articles = fetch_btc_news()
        return _ok(articles=articles[:10], total=len(articles))
    except Exception as e:
        logger.exception("preview/news: failed")
        return _err("preview_failed", str(e))


@app.get("/api/preview/economic")
def preview_economic(user: AdminUser):
    """Return the macro indicators the Economic Agent receives."""
    try:
        from data.economic import fetch_macro_indicators
        return _ok(**fetch_macro_indicators())
    except Exception as e:
        logger.exception("preview/economic: failed")
        return _err("preview_failed", str(e))


@app.get("/api/preview/onchain")
def preview_onchain(user: AdminUser):
    """Return the on-chain + derivatives indicators the OnChain Agent receives."""
    try:
        from data.onchain import fetch_onchain_indicators
        return _ok(**fetch_onchain_indicators())
    except Exception as e:
        logger.exception("preview/onchain: failed")
        return _err("preview_failed", str(e))


# ── Confirm trade (step 2 of execution) ─────────────────────────────────────


class ConfirmTradeIn(BaseModel):
    """Body schema for /api/confirm_trade."""
    action_override: str | None         = Field(default=None, pattern=r"^(BUY|SELL)$")
    position_pct:    float | None       = Field(default=None, ge=1.0, le=100.0)
    confirm_live:    str | None         = Field(default=None, max_length=8)
    model_config = {"extra": "forbid"}


def _maybe_run_periodic_review(user_id: int) -> None:
    """If the user is due for a periodic LLM meta review (≥7 days since their
    last review) and has at least one trade, run it in the background. Used
    to be done synchronously inside save_trade(), which blocked the trade
    response on a slow Anthropic call."""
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
        except Exception:
            logger.exception("meta-review: background failed for user %s", user_id)

    threading.Thread(target=_run, daemon=True).start()


@app.post("/api/confirm_trade")
def confirm_trade(user: CurrentUser, body: ConfirmTradeIn = Body(default_factory=ConfirmTradeIn)):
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
    # Check the *caller's* keys, not the env fallback.
    try:
        from wallet.binance_executor import _get_credentials, LIVE_BASE
        _, _, base = _get_credentials(user["id"])
        is_live = (base == LIVE_BASE)
    except Exception:
        logger.exception("confirm_trade: live-mode probe failed for user %s; defaulting to testnet", user["id"])
        is_live = False
    if is_live and confirm_live != "LIVE":
        return _err(
            "needs_live_confirmation",
            "Live trading requires confirm_live: \"LIVE\" in the request body.",
            needs_live_confirmation=True,
        )
    # Pop THIS user's stashed analysis. If it's missing or expired, the user
    # has to run /api/run again — this prevents replaying or confirming
    # someone else's analysis.
    popped = _take_analysis(user["id"])
    if not popped:
        return _err("no_analysis", "No analysis available. Run analysis first.")
    analysis_state, _ = popped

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

        # Periodic meta review — fire-and-forget so the user gets the
        # trade result back immediately even if Anthropic is slow.
        _maybe_run_periodic_review(user["id"])

        return _ok(
            action           = state.get("action"),
            score            = state.get("combined_score"),
            reason           = state.get("action_reason"),
            execution_status = state.get("execution_status"),
            order_id         = details.get("order_id"),
            side             = details.get("side"),
            symbol           = details.get("symbol"),
            amount           = details.get("amount"),
            balance_before   = details.get("balance_before"),
            balance_after    = details.get("balance_after"),
            position_pct     = details.get("position_pct"),
            # Surfaced so the post-trade panel can reassure the user with
            # "we'll auto-sell at $X". Shape: {order_id, stop_price,
            # avg_fill, qty, stop_pct} on success or {error, ...} on a
            # failed-then-rolled-back BUY.
            stop_loss        = details.get("stop_loss"),
            # On error path the manager packs an "error" string under
            # execution_details so we can show it to the admin/user.
            error_detail     = details.get("error"),
        )
    except Exception as e:
        logger.exception("confirm_trade: trading_manager_node crashed for user %s", user["id"])
        return _err("trade_failed", str(e))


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
            _LOOKBACK_DAYS, _EQUAL_WEIGHT,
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

        # Always compute scores from history when there's anything to score —
        # the old gate that held everything at zero until 10 trades had been
        # executed has been removed (per product decision).
        if executed:
            agent_scores = _score_agents(recent)
        else:
            agent_scores = {n: {"score": 0, "wins": 0, "losses": 0, "skips": 0, "trades": 0}
                           for n in ("market", "news", "economic", "onchain")}

        # Active weights = latest meta_run (what next trade will use). When
        # meta_runs is empty (e.g. fresh install or admin reset) we fall back
        # straight to EQUAL weights — we deliberately do NOT inherit weights
        # from historical trade rows. The mental model surfaced in the UI is
        # "no Meta runs = equal trust", so making the API echo that keeps the
        # /api/meta response truthful after a reset.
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
        else:
            weights = {"market":   _EQUAL_WEIGHT, "news":    _EQUAL_WEIGHT,
                       "economic": _EQUAL_WEIGHT, "onchain": _EQUAL_WEIGHT}
            # Make delta = 0pp on every chip after a reset (matches reality:
            # there's no "previous" run to compare against).
            prev_weights = dict(weights)
            changes = ["Equal weights — no active Meta run yet."]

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

        return _ok(
            weights            = weights,
            previous_weights   = prev_weights,
            scores             = {k: v for k, v in agent_scores.items()},
            changes            = changes,
            lookback_days      = _LOOKBACK_DAYS,
            executed_trades    = len(executed),
            total_rows         = len(all_rows),
            logs               = logs,
            position_size      = last_pos,
            win_rate           = round(win_rate, 4),
            consecutive_losses = consec_losses,
            volatility_regime  = vol_regime,
            thresholds = {
                # 70% on the user-facing "directional confidence" bar
                "act_confidence": ACT_CONFIDENCE,
                # Underlying score thresholds (mirror of act_confidence around 0.5)
                "buy":            BUY_THRESHOLD,
                "sell":           SELL_THRESHOLD,
                # Per-agent disagreement check (also a confidence number)
                "conflict":       CONFLICT_THRESHOLD,
            },
            # Meta-calibrated risk values (week-by-week tuning).
            risk_calibration = {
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
        )
    except Exception as e:
        logger.exception("api/meta: failed for user %s", user["id"])
        return _err("meta_unavailable", str(e))


@app.get("/api/meta/latest_run")
async def meta_latest_run(user: CurrentUser):
    """Return the most recent Meta-Manager run (pending or applied)."""
    try:
        from memory.trading_memory import load_latest_meta_run
        run = load_latest_meta_run(user["id"])
        return _ok(run=run)
    except Exception as e:
        logger.exception("api/meta/latest_run: failed for user %s", user["id"])
        # Keep `run: None` so callers can render a "no runs yet" empty state.
        return _err("meta_run_unavailable", str(e), run=None)


@app.get("/api/meta/reviews")
async def meta_reviews(user: CurrentUser):
    """Return all periodic meta reviews + next-review countdown.

    Reviews run on a rolling 7-day cadence (aligned with Meta-Manager
    retunes) — the UI surfaces "days until next retune" computed from the
    most recent review's date.
    """
    try:
        from datetime import datetime, timezone
        from memory.trading_memory import load_meta_reviews, get_operation_count

        reviews = load_meta_reviews(user["id"])

        # Days remaining until the next review. With no prior review we
        # default to 0 (eligible immediately on the next trade).
        days_to_next_retune = 0
        if reviews:
            last_iso = reviews[-1].get("review_date") or ""
            try:
                last_dt   = datetime.fromisoformat(str(last_iso).replace("Z", "+00:00"))
                if last_dt.tzinfo is None:
                    last_dt = last_dt.replace(tzinfo=timezone.utc)
                elapsed   = (datetime.now(timezone.utc).date() - last_dt.date()).days
                days_to_next_retune = max(0, 7 - elapsed)
            except (ValueError, TypeError):
                days_to_next_retune = 0

        if days_to_next_retune == 0:
            next_label = "today"
        elif days_to_next_retune == 1:
            next_label = "tomorrow"
        else:
            next_label = f"in {days_to_next_retune} days"

        return _ok(
            reviews             = reviews,
            total_operations    = get_operation_count(user["id"]),
            next_review_label   = next_label,
            days_to_next_retune = days_to_next_retune,
        )
    except Exception as e:
        logger.exception("api/meta/reviews: failed for user %s", user["id"])
        return _err("meta_reviews_unavailable", str(e), reviews=[])


@app.get("/meta", response_class=HTMLResponse)
async def meta_page(request: Request):
    return _render(request, "meta.html", "meta")


# ── Scheduler endpoints ──────────────────────────────────────────────────────

@app.get("/api/scheduler/status")
async def scheduler_status(user: CurrentUser):
    """Return the current scheduler state. `times` is the admin-configured
    list (one entry = one daily slot). Non-admins receive the same payload
    so the UI can show "system schedule" alongside their per-user opt-in."""
    next_run = schedule.next_run()
    return _ok(
        active    = _scheduler_state["active"],
        times     = list(_scheduler_state.get("times") or []),
        tz_name   = _scheduler_state.get("tz_name", _SCHEDULER_TZ),
        next_run  = next_run.strftime("%Y-%m-%d %H:%M UTC") if next_run else None,
        max_times = _MAX_RUN_TIMES,
    )


@app.post("/api/scheduler/times")
async def scheduler_set_times(user: AdminUser, body: dict = Body(...)):
    """Admin sets the global list of run-times (max _MAX_RUN_TIMES, HH:MM in
    Asia/Riyadh). Empty list stops the scheduler. Each save also auto-prunes
    user opt-ins so nobody has stale slots referencing times the admin just
    removed — the alternative (silent decay) makes "I checked 06:00 but it
    never fires" debugging miserable."""
    from memory.trading_memory import (
        set_admin_run_times, prune_user_run_times_to,
    )

    raw = body.get("times")
    if raw is None:
        return _err("missing_times", "Missing 'times' list.")
    try:
        times = _normalise_run_times(raw)
    except ValueError as e:
        return _err("invalid_times", str(e))

    set_admin_run_times(times)
    pruned_users = prune_user_run_times_to(times)

    if _scheduler_state["active"]:
        _stop_scheduler()
    if times:
        _start_scheduler(times)

    next_run = schedule.next_run()
    return _ok(
        active        = _scheduler_state["active"],
        times         = times,
        tz_name       = _scheduler_state.get("tz_name", _SCHEDULER_TZ),
        next_run      = next_run.strftime("%Y-%m-%d %H:%M UTC") if next_run else None,
        users_pruned  = pruned_users,
    )


@app.post("/api/scheduler/stop")
async def scheduler_stop(user: AdminUser):
    """Admin pauses the scheduler without erasing the saved times. Re-arming
    is `POST /api/scheduler/times` with the same list."""
    _stop_scheduler()
    return _ok(status="stopped")


# ── Per-user auto-trade controls (master toggle + opt-in slot list) ─────────

@app.get("/api/me/auto_trade")
def my_auto_trade_status(user: CurrentUser):
    """Return everything the Settings UI needs to render the per-user
    participation card: master toggle, the slots THIS user opted into, and
    the admin's master schedule (so the UI can render checkboxes + show
    times the user can pick from)."""
    from memory.trading_memory import (
        get_user_by_id, get_user_run_times, get_admin_run_times,
    )
    fresh = get_user_by_id(user["id"]) or {}
    return _ok(
        auto_enabled = bool(fresh.get("auto_trade_enabled")),
        user_times   = get_user_run_times(user["id"]),
        admin_times  = get_admin_run_times(),
        tz_name      = _scheduler_state.get("tz_name", _SCHEDULER_TZ),
    )


@app.put("/api/me/auto_trade")
def my_auto_trade_set(user: CurrentUser, body: dict = Body(...)):
    """Toggle the user's master auto-trade switch. When turning ON for the
    first time (no opt-in list yet), seed the list with the full admin
    schedule so the toggle is meaningful out of the box. The user can
    immediately uncheck slots they don't want."""
    from memory.trading_memory import (
        set_user_auto_trade, get_user_run_times, get_admin_run_times,
    )
    enabled = bool(body.get("enabled"))
    admin_times = get_admin_run_times()
    set_user_auto_trade(user["id"], enabled, default_times=admin_times if enabled else None)
    return _ok(
        auto_enabled = enabled,
        user_times   = get_user_run_times(user["id"]),
        admin_times  = admin_times,
    )


@app.put("/api/me/run_times")
def my_run_times_set(user: CurrentUser, body: dict = Body(...)):
    """Replace the user's opt-in list. Any submitted slot not in the admin
    schedule is dropped silently — letting users "save" non-existent slots
    would just produce dead weight after the next admin change."""
    from memory.trading_memory import (
        get_admin_run_times, set_user_run_times, get_user_run_times,
    )
    raw = body.get("times")
    if raw is None or not isinstance(raw, list):
        return _err("missing_times", "Missing 'times' list.")
    admin_times = set(get_admin_run_times())
    valid = [t for t in raw if isinstance(t, str) and t in admin_times]
    # Dedupe + sort so the stored shape matches what we'd return on read.
    valid = sorted(set(valid))
    set_user_run_times(user["id"], valid)
    return _ok(
        user_times = valid,
        ignored    = [t for t in raw if t not in admin_times],
    )


# ── Last-analysis rehydration (read-only) ────────────────────────────────────

@app.get("/api/last_analysis")
async def last_analysis(user: CurrentUser):
    """Return the most recent analysis snapshot for the current user, or
    `{snapshot: null}` if they've never run an analysis. The trade page calls
    this on load to restore the per-agent votes + suggestion so the previous
    result stays visible until a new run overwrites it."""
    snap = _peek_analysis_view(user["id"])
    return _ok(snapshot=snap)


# ── SSE: run all agents and stream events ─────────────────────────────────────

@app.post("/api/sse_ticket")
def sse_ticket(user: CurrentUser):
    """Mint a short-lived single-use ticket the frontend can pass to
    `/api/run?ticket=...` (EventSource can't carry an Authorization header)."""
    return _ok(
        ticket      = _mint_sse_ticket(user["id"]),
        expires_in  = _SSE_TICKET_TTL_SECONDS,
    )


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

    is_admin_caller = bool(user.get("is_admin"))

    def generate():
        import queue
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from graph.state import TradingState
        from graph.market_node import market_analysis_node
        from graph.news_node import news_analysis_node
        from graph.economic_node import economic_analysis_node
        from graph.onchain_node import onchain_analysis_node
        from graph.meta_manager_node import meta_manager_node

        def _trace_for(result: dict, key: str) -> dict | None:
            # Admin-only debug payload: source/input/prompt/raw LLM output.
            # Withheld from non-admins to keep prompts and raw API data private.
            return result.get(key) if is_admin_caller else None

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
                            "trace":      _trace_for(result, "market_trace"),
                        }))
                    elif name == "news":
                        if result.get("news_confidence") is not None:
                            events.put(_sse({
                                "type": "agent_done", "name": "news",
                                "signal":     result.get("news_signal"),
                                "confidence": result.get("news_confidence"),
                                "reasons":    result.get("news_reasons") or [],
                                "trace":      _trace_for(result, "news_trace"),
                            }))
                        else:
                            events.put(_sse({"type": "agent_unavailable", "name": "news"}))
                    elif name == "economic":
                        events.put(_sse({
                            "type": "agent_done", "name": "economic",
                            "signal":     result.get("economic_signal"),
                            "confidence": result.get("economic_confidence"),
                            "reasons":    result.get("economic_reasons") or [],
                            "trace":      _trace_for(result, "economic_trace"),
                        }))
                    elif name == "onchain":
                        if result.get("onchain_confidence") is not None:
                            events.put(_sse({
                                "type": "agent_done", "name": "onchain",
                                "signal":     result.get("onchain_signal"),
                                "confidence": result.get("onchain_confidence"),
                                "reasons":    result.get("onchain_reasons") or [],
                                "trace":      _trace_for(result, "onchain_trace"),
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
                    # `name` is bound from future.result() above; if .result()
                    # itself raised it stays unbound — fall back to "unknown".
                    failed_name = locals().get("name") or "unknown"
                    logger.exception("api/run: agent task failed for user %s (agent=%s)", user_id, failed_name)
                    events.put(_sse({"type": "agent_error", "name": failed_name, "error": str(e)}))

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

            # Persist the rehydration snapshot so the trade page can restore
            # the per-agent votes + suggestion after a refresh / next visit.
            meta_result = results.get("meta") or {}
            meta_report = meta_result.get("meta_report") or {}
            _store_analysis_view(user_id, {
                "agents": {
                    name: {
                        "signal":     state.get(f"{name}_signal"),
                        "confidence": state.get(f"{name}_confidence"),
                        "reasons":    state.get(f"{name}_reasons") or [],
                    }
                    for name in ("market", "news", "economic", "onchain")
                },
                "weights":           state.get("agent_weights"),
                "position_size":     meta_report.get("position_size") or {},
                "volatility_regime": meta_report.get("volatility_regime", "normal"),
                "preview": {
                    "action": preview_action,
                    "score":  score,
                    "reason": preview_reason,
                },
            })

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
                "action":           state.get("action") or "HOLD",
                "score":            state.get("combined_score"),
                "reason":           state.get("action_reason") or "",
                "execution_status": state.get("execution_status") or "skipped",
                "order_id":         details.get("order_id"),
                "amount":           details.get("amount"),
                "balance_before":   details.get("balance_before"),
                "balance_after":    details.get("balance_after"),
            })
            _maybe_run_periodic_review(user_id)
        except Exception as e:
            yield _sse({"type": "manager_error", "error": str(e)})

        yield _sse({"type": "complete"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
