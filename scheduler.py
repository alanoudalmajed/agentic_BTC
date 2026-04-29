"""
Daily Trading Scheduler.

Runs the full trading graph automatically every day after US market close.

Default schedule: 04:30 PM US/Eastern (21:30 UTC on standard days).
Running after market close ensures:
  - Full daily candle data is available (OHLCV complete)
  - All news from the day has accumulated
  - FRED macro data has been updated during business hours
  - Execution happens into the Asian session (reasonable liquidity)

Usage:
    python scheduler.py                    # runs daily at 16:30 ET
    python scheduler.py --time 10:00       # custom time (ET)
    python scheduler.py --once             # run immediately once and exit

The scheduler stays alive until you kill it (Ctrl+C).
Each run: fetches data → runs all 3 agents → manager decides → executes → saves to DB.
"""

import argparse
import logging
import sys
import time
import zoneinfo
from datetime import datetime

import schedule
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

DEFAULT_TIME_ET = "16:30"      # after US market close (user can override)
TIMEZONE_ET     = zoneinfo.ZoneInfo("America/New_York")
TIMEZONE_UTC    = zoneinfo.ZoneInfo("UTC")

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("scheduler")


# ── Core job ─────────────────────────────────────────────────────────────────

def run_trading_job() -> None:
    """Execute one full trading cycle and log the result."""
    now_et = datetime.now(TIMEZONE_ET).strftime("%Y-%m-%d %H:%M:%S ET")
    log.info(f"{'='*60}")
    log.info(f"  SCHEDULED RUN — {now_et}")
    log.info(f"{'='*60}")

    try:
        from graph.graph import run_trading_graph
        final_state = run_trading_graph()

        action     = final_state.get("action") or "—"
        score      = final_state.get("combined_score")
        status     = final_state.get("execution_status") or "—"
        score_str  = f"{score:.0%}" if score is not None else "—"

        log.info(f"  Result: {action} | Score: {score_str} | Execution: {status}")
        log.info(f"{'='*60}\n")

    except Exception as e:
        log.error(f"  Trading job FAILED: {e}", exc_info=True)
        log.info(f"{'='*60}\n")


# ── Scheduler setup ───────────────────────────────────────────────────────────

def _et_to_utc(time_str: str) -> str:
    """
    Convert a HH:MM time string from ET to UTC for today's date.
    Returns HH:MM in UTC.
    """
    today     = datetime.now(TIMEZONE_ET).date()
    hour, min = map(int, time_str.split(":"))
    dt_et     = datetime(today.year, today.month, today.day, hour, min,
                         tzinfo=TIMEZONE_ET)
    dt_utc    = dt_et.astimezone(TIMEZONE_UTC)
    return dt_utc.strftime("%H:%M")


def start_scheduler(run_time_et: str) -> None:
    """
    Schedule the trading job to run daily at run_time_et (ET timezone).
    Blocks until Ctrl+C.
    """
    run_time_utc = _et_to_utc(run_time_et)

    log.info(f"Scheduler started.")
    log.info(f"  Scheduled time : {run_time_et} ET  ({run_time_utc} UTC)")
    log.info(f"  Timezone       : America/New_York")
    log.info(f"  Frequency      : Daily")
    log.info(f"  Press Ctrl+C to stop.\n")

    # schedule runs in UTC — convert ET to UTC
    schedule.every().day.at(run_time_utc).do(run_trading_job)

    # Show time until next run
    next_run = schedule.next_run()
    if next_run:
        now_utc = datetime.now(TIMEZONE_UTC).replace(tzinfo=None)
        delta   = next_run - now_utc
        hours   = int(delta.total_seconds() // 3600)
        mins    = int((delta.total_seconds() % 3600) // 60)
        log.info(f"  Next run in    : {hours}h {mins}m  ({next_run.strftime('%Y-%m-%d %H:%M')} UTC)")

    try:
        while True:
            schedule.run_pending()
            time.sleep(30)   # check every 30 seconds
    except KeyboardInterrupt:
        log.info("\nScheduler stopped by user.")
        sys.exit(0)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BTC Trading Scheduler")
    parser.add_argument(
        "--time",
        default=DEFAULT_TIME_ET,
        help=f"Daily run time in ET (HH:MM, 24h). Default: {DEFAULT_TIME_ET}",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run the trading job immediately once and exit (no scheduling).",
    )
    args = parser.parse_args()

    if args.once:
        log.info("Running trading job immediately (--once mode)...")
        run_trading_job()
    else:
        start_scheduler(args.time)
