"""
Bootstrap script — create the first user account and link the existing
Binance testnet keys (from .env) to it.

Usage (interactive):
    python setup_user.py

Usage (non-interactive):
    python setup_user.py --email you@example.com --password 'yourpass' \\
                         --name "Your Name" --admin

Idempotent: if the email already exists, the script updates the password
and re-attaches the testnet keys.
"""

import argparse
import getpass
import os
import sys
from dotenv import load_dotenv

load_dotenv()

from auth.security import hash_password, encrypt_secret
from memory.trading_memory import (
    create_user, get_user_by_email,
    update_binance_keys, get_user_by_id,
)


def _read_testnet_keys() -> tuple[str, str]:
    """Read system testnet Binance keys from .env."""
    api_key = os.getenv("BINANCE_TESTNET_API_KEY")
    secret  = os.getenv("BINANCE_TESTNET_SECRET_KEY")
    if not api_key or not secret:
        sys.exit("ERROR: BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_SECRET_KEY missing in .env")
    return api_key, secret


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or update a user account.")
    parser.add_argument("--email",    help="User email (will be lowercased)")
    parser.add_argument("--password", help="Plain password — will be hashed with bcrypt")
    parser.add_argument("--name",     help="Full name (optional)")
    parser.add_argument("--admin",    action="store_true", help="Make this user an admin")
    parser.add_argument("--no-binance", action="store_true",
                        help="Skip linking Binance testnet keys")
    args = parser.parse_args()

    # ── Gather credentials (interactive fallback)
    email = args.email or input("Email: ").strip().lower()
    if not email or "@" not in email:
        sys.exit("ERROR: invalid email")

    password = args.password
    if not password:
        password = getpass.getpass("Password: ")
        confirm  = getpass.getpass("Confirm password: ")
        if password != confirm:
            sys.exit("ERROR: passwords do not match")
        if len(password) < 8:
            sys.exit("ERROR: password must be at least 8 characters")

    full_name = args.name or input("Full name (optional, press Enter to skip): ").strip() or None

    # ── Create or update user ─────────────────────────────────────────────
    existing = get_user_by_email(email)
    hashed   = hash_password(password)

    if existing:
        print(f"  User '{email}' already exists (id={existing['id']}). Updating password...")
        from memory.trading_memory import _get_conn
        conn = _get_conn()
        try:
            conn.execute(
                "UPDATE users SET hashed_password = ?, full_name = COALESCE(?, full_name), "
                "is_admin = ? WHERE id = ?",
                (hashed, full_name, 1 if args.admin else existing["is_admin"], existing["id"]),
            )
            conn.commit()
        finally:
            conn.close()
        user_id = existing["id"]
    else:
        user_id = create_user(
            email=email,
            hashed_password=hashed,
            full_name=full_name,
            is_admin=args.admin,
        )
        print(f"  Created user '{email}' (id={user_id})")
        if args.admin:
            print(f"  → admin privileges enabled")

    # ── Link testnet keys (default) ──────────────────────────────────────
    if not args.no_binance:
        api_key, secret = _read_testnet_keys()
        update_binance_keys(
            user_id            = user_id,
            api_key_encrypted  = encrypt_secret(api_key),
            secret_encrypted   = encrypt_secret(secret),
            use_testnet        = True,
        )
        print(f"  Binance testnet keys encrypted and saved (use_testnet=True)")

    # ── Final confirmation ───────────────────────────────────────────────
    fresh = get_user_by_id(user_id)
    print()
    print("─" * 50)
    print(f"  ID         : {fresh['id']}")
    print(f"  Email      : {fresh['email']}")
    print(f"  Name       : {fresh['full_name'] or '(none)'}")
    print(f"  Admin      : {'yes' if fresh['is_admin'] else 'no'}")
    print(f"  Binance    : {'linked (testnet)' if fresh['binance_api_key'] else 'not linked'}")
    print(f"  Created    : {fresh['created_at']}")
    print("─" * 50)
    print("  Done. You can now log in via /auth/login once Phase 2 is complete.")


if __name__ == "__main__":
    main()
