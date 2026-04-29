"""
Email Notifications — sends trade alerts on BUY/SELL execution or errors.

Requires these environment variables in .env:
  SMTP_USER=your_email@gmail.com
  SMTP_PASSWORD=your_app_password        (Gmail → App Passwords)
  NOTIFY_EMAIL=alanoud7m@gmail.com       (recipient)

Optional:
  SMTP_HOST=smtp.gmail.com  (default)
  SMTP_PORT=587             (default)

If SMTP_USER or SMTP_PASSWORD are not set, notifications are silently skipped.
"""

import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timezone


def _get_smtp_config() -> dict | None:
    """Load SMTP config from env. Returns None if not fully configured."""
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    notify_to = os.getenv("NOTIFY_EMAIL")
    if not user or not password or not notify_to:
        return None
    return {
        "host":     os.getenv("SMTP_HOST", "smtp.gmail.com"),
        "port":     int(os.getenv("SMTP_PORT", "587")),
        "user":     user,
        "password": password,
        "to":       notify_to,
    }


def send_trade_notification(state: dict) -> None:
    """
    Send an email notification after a trade is executed or errors.
    Silently skips if SMTP is not configured.
    """
    config = _get_smtp_config()
    if not config:
        print("  Email: SMTP not configured — skipping notification.")
        return

    action = state.get("action", "UNKNOWN")
    status = state.get("execution_status", "unknown")
    details = state.get("execution_details") or {}
    score = state.get("combined_score")
    reason = state.get("action_reason", "")
    btc_price = state.get("btc_price_at_decision") or 0
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # Subject line
    if status == "executed":
        emoji = "BUY" if action == "BUY" else "SELL"
        subject = f"BTC Trade {emoji}: {action} executed at ${btc_price:,.0f}"
    elif status == "error":
        subject = f"BTC Trade ERROR: {action} failed"
    else:
        return  # Don't notify on HOLD/skipped

    # Build email body
    balance_before = details.get("balance_before") or {}
    balance_after = details.get("balance_after") or {}
    amount = details.get("amount", "N/A")
    order_id = details.get("order_id", "N/A")

    body = f"""BTC Agentic Trading — Trade Notification
{'='*50}

Time:       {now}
Action:     {action}
Status:     {status.upper()}
BTC Price:  ${btc_price:,.2f}
Score:      {f'{score:.0%}' if score is not None else 'N/A'}
Amount:     {amount}
Order ID:   {order_id}

Reason:
{reason}

{'='*50}
Balance Before:
  USDT: {balance_before.get('USDT', 'N/A'):,.2f}
  BTC:  {balance_before.get('BTC', 'N/A'):.6f}

Balance After:
  USDT: {balance_after.get('USDT', 'N/A'):,.2f}
  BTC:  {balance_after.get('BTC', 'N/A'):.6f}
{'='*50}

Agent Signals:
  Market:   {state.get('market_signal', 'N/A')} ({state.get('market_confidence', 'N/A')})
  News:     {state.get('news_signal', 'N/A')} ({state.get('news_confidence', 'N/A')})
  Economic: {state.get('economic_signal', 'N/A')} ({state.get('economic_confidence', 'N/A')})

Position Sizing:
  Volatility: {state.get('volatility_regime', 'N/A')}
  Reasoning:  {state.get('position_size_reasoning', 'N/A')}
"""

    if status == "error":
        body += f"\nERROR Details:\n  {details.get('error', 'Unknown error')}\n"

    try:
        msg = MIMEMultipart()
        msg["From"] = config["user"]
        msg["To"] = config["to"]
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        with smtplib.SMTP(config["host"], config["port"], timeout=15) as server:
            server.starttls()
            server.login(config["user"], config["password"])
            server.sendmail(config["user"], config["to"], msg.as_string())

        print(f"  Email: Notification sent to {config['to']}")

    except Exception as e:
        print(f"  Email: Failed to send notification — {e}")
