"""
Trading Memory — persistent log of all agent decisions and trade results.

Uses SQLite for reliable storage with proper types and fast queries. One
row per day (no duplicates) — re-running the same date upserts the row.

Tables:
  trades        — one row per trading day (signals + decision + execution)
  meta_runs     — one row per Meta-Manager run (weights only after refactor)
  meta_reviews  — analytics review every 10 trades (LLM commentary)
  users         — accounts + Binance creds + risk/trading limits

Public API:
  save_trade(state)      — save today's trading result
  load_history()         — return all trade rows
  save_meta_run / load_latest_meta_run / mark_latest_meta_applied
  load_meta_reviews
  create_user / get_user_by_email / get_user_by_id
  get_/update_binance_keys / delete_binance_keys
  get_/update_risk_settings / list_risk_enabled_users
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

# ── Constants ─────────────────────────────────────────────────────────────────

_DB_PATH = Path(__file__).parent / "trading.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    user_id             INTEGER NOT NULL DEFAULT 0,
    date                TEXT NOT NULL,

    -- Market agent
    market_signal       TEXT,
    market_confidence   REAL,
    market_reasons      TEXT,

    -- News agent
    news_signal         TEXT,
    news_confidence     REAL,
    news_reasons        TEXT,

    -- Economic agent
    economic_signal     TEXT,
    economic_confidence REAL,
    economic_reasons    TEXT,

    -- On-Chain agent
    onchain_signal      TEXT,
    onchain_confidence  REAL,
    onchain_reasons     TEXT,

    -- Meta-Manager dynamic weights (floats in [0, 1] — formatted to % at the UI)
    market_weight        REAL,
    news_weight          REAL,
    economic_weight      REAL,
    onchain_weight       REAL,
    market_weight_prev   REAL,
    news_weight_prev     REAL,
    economic_weight_prev REAL,
    onchain_weight_prev  REAL,
    weight_changes       TEXT,

    -- Position sizing + market regime snapshot (Trading Manager / Market agent)
    position_buy_pct        REAL,
    position_sell_pct       REAL,
    position_size_reasoning TEXT,
    volatility_regime       TEXT,

    -- Decision
    combined_score      REAL,
    action              TEXT,
    action_reason       TEXT,
    execution_status    TEXT,
    order_id            TEXT,
    amount              REAL,

    -- Wallet
    btc_price           REAL,
    usdt_before         REAL,
    btc_before          REAL,
    usdt_after          REAL,
    btc_after           REAL,

    -- P&L
    portfolio_before    REAL,
    portfolio_after     REAL,
    pnl_usdt            REAL,
    cumulative_pnl_usdt REAL,

    -- Operation tracking
    operation_number    INTEGER,

    PRIMARY KEY (user_id, date)
);
"""

_META_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta_runs (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id              INTEGER NOT NULL DEFAULT 0,
    run_at               TEXT DEFAULT (datetime('now')),
    triggered_by         TEXT,           -- 'trade' | 'forced' | 'weekly' | 'cold_start'
    market_weight        REAL,
    news_weight          REAL,
    economic_weight      REAL,
    onchain_weight       REAL,
    market_weight_prev   REAL,
    news_weight_prev     REAL,
    economic_weight_prev REAL,
    onchain_weight_prev  REAL,
    market_score         REAL,
    news_score           REAL,
    economic_score       REAL,
    onchain_score        REAL,
    weight_changes       TEXT,
    reasoning            TEXT,
    applied_to_trade     TEXT             -- ISO date when picked up by next trade, NULL = pending
);
"""

_META_REVIEWS_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta_reviews (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         INTEGER NOT NULL DEFAULT 0,
    review_date     TEXT NOT NULL,
    from_op         INTEGER NOT NULL,
    to_op           INTEGER NOT NULL,
    total_trades    INTEGER,
    wins            INTEGER,
    losses          INTEGER,
    win_rate        REAL,
    total_pnl       REAL,
    avg_pnl         REAL,
    best_trade_pnl  REAL,
    worst_trade_pnl REAL,
    review_text     TEXT,
    created_at      TEXT DEFAULT (datetime('now'))
);
"""

_USERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    email                    TEXT UNIQUE NOT NULL,
    hashed_password          TEXT,
    google_id                TEXT,
    full_name                TEXT,
    is_admin                 INTEGER DEFAULT 0,

    -- Binance credentials (Fernet-encrypted at rest)
    binance_api_key          TEXT,
    binance_secret           TEXT,
    use_testnet              INTEGER DEFAULT 1,

    -- Auto-trade scheduling (opt-in)
    auto_trade_enabled       INTEGER DEFAULT 0,
    auto_trade_time_et       TEXT,            -- NULL means "use system default 16:30"
    max_daily_loss_usdt      REAL DEFAULT 50.0,
    max_position_pct         REAL DEFAULT 0.10,
    auto_trade_paused_until  TEXT,
    last_auto_trade_date     TEXT,

    created_at               TEXT DEFAULT (datetime('now'))
);
"""

# Future-proof: when we add columns to users later, list them here for ALTER TABLE migration.
_USERS_NEW_COLUMNS: list[tuple[str, str]] = [
    # Risk management — drawdown stop-loss
    ("risk_enabled",         "INTEGER DEFAULT 0"),    # off by default; opt-in
    ("risk_stop_loss_pct",   "REAL DEFAULT 0.50"),    # 50% drawdown threshold (catastrophic floor)
    ("risk_peak_portfolio",  "REAL"),                 # high-water mark (USD)
    ("risk_paused",          "INTEGER DEFAULT 0"),    # set to 1 once stop-loss fires
    ("risk_last_check",      "TEXT"),                 # ISO timestamp of last hourly check
    # Trading limits (per user, enforced before each trade)
    ("max_trades_per_day",   "INTEGER DEFAULT 5"),
    ("cooldown_after_losses","INTEGER DEFAULT 2"),    # pause after N consecutive losing trades
    # Admin moderation — set by an admin from the Users page. Independent of
    # the user's own auto_trade_enabled flag so an admin can suspend without
    # losing the user's previous opt-in state.
    ("admin_suspended",      "INTEGER DEFAULT 0"),
    ("admin_suspended_at",   "TEXT"),
    ("admin_suspended_by",   "INTEGER"),             # user_id of the admin who suspended
]

_COLUMNS = [
    "user_id",
    "date",
    "market_signal", "market_confidence", "market_reasons",
    "news_signal", "news_confidence", "news_reasons",
    "economic_signal", "economic_confidence", "economic_reasons",
    "onchain_signal", "onchain_confidence", "onchain_reasons",
    "market_weight", "news_weight", "economic_weight", "onchain_weight",
    "market_weight_prev", "news_weight_prev", "economic_weight_prev", "onchain_weight_prev",
    "weight_changes",
    "position_buy_pct", "position_sell_pct", "position_size_reasoning",
    "volatility_regime",
    "combined_score", "action", "action_reason", "execution_status",
    "order_id", "amount",
    "btc_price", "usdt_before", "btc_before", "usdt_after", "btc_after",
    "portfolio_before", "portfolio_after", "pnl_usdt", "cumulative_pnl_usdt",
    "operation_number",
]


# ── Database connection ──────────────────────────────────────────────────────

_INITIALIZED = False


def _get_conn() -> sqlite3.Connection:
    """Open the SQLite database. Schema/migrations only run once via init_db()."""
    global _INITIALIZED
    conn = sqlite3.connect(str(_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    if not _INITIALIZED:
        _initialize_schema(conn)
        _INITIALIZED = True
    return conn


def _initialize_schema(conn: sqlite3.Connection) -> None:
    """Idempotent schema + migrations. Called once at app startup."""
    conn.execute(_SCHEMA)
    conn.execute(_META_REVIEWS_SCHEMA)
    conn.execute(_META_RUNS_SCHEMA)
    conn.execute(_USERS_SCHEMA)

    # ── users: add any newly-introduced columns
    existing_users = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    for col_name, col_type in _USERS_NEW_COLUMNS:
        if col_name not in existing_users:
            conn.execute(f"ALTER TABLE users ADD COLUMN {col_name} {col_type}")

    # ── trades: add any newly-introduced columns + backfill user_id
    existing_trades = {row[1] for row in conn.execute("PRAGMA table_info(trades)").fetchall()}
    if "meta_run_id" not in existing_trades:
        conn.execute("ALTER TABLE trades ADD COLUMN meta_run_id INTEGER")
    if "user_id" not in existing_trades:
        # Pre-multitenant rows: attribute them to the first admin user (or 0).
        conn.execute("ALTER TABLE trades ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        admin = conn.execute("SELECT id FROM users WHERE is_admin = 1 ORDER BY id LIMIT 1").fetchone()
        if admin:
            conn.execute("UPDATE trades SET user_id = ? WHERE user_id = 0", (admin["id"],))

    # ── meta_reviews: add user_id
    existing_reviews = {row[1] for row in conn.execute("PRAGMA table_info(meta_reviews)").fetchall()}
    if "user_id" not in existing_reviews:
        conn.execute("ALTER TABLE meta_reviews ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        admin = conn.execute("SELECT id FROM users WHERE is_admin = 1 ORDER BY id LIMIT 1").fetchone()
        if admin:
            conn.execute("UPDATE meta_reviews SET user_id = ? WHERE user_id = 0", (admin["id"],))

    # ── meta_runs: add calibration columns + user_id
    existing_meta = {row[1] for row in conn.execute("PRAGMA table_info(meta_runs)").fetchall()}
    for col, col_type in (
        ("action_threshold",  "REAL"),
        ("position_buy_pct",  "REAL"),
        ("position_sell_pct", "REAL"),
    ):
        if col not in existing_meta:
            conn.execute(f"ALTER TABLE meta_runs ADD COLUMN {col} {col_type}")
    if "user_id" not in existing_meta:
        conn.execute("ALTER TABLE meta_runs ADD COLUMN user_id INTEGER NOT NULL DEFAULT 0")
        admin = conn.execute("SELECT id FROM users WHERE is_admin = 1 ORDER BY id LIMIT 1").fetchone()
        if admin:
            conn.execute("UPDATE meta_runs SET user_id = ? WHERE user_id = 0", (admin["id"],))

    # ── system_settings: small key/value store for admin-configurable globals
    # (currently used by the multi-time auto-trade scheduler so the admin's
    # chosen run-times survive restarts — the previous in-memory state was lost
    # on every reboot and silently fell back to the hardcoded default).
    conn.execute("""
        CREATE TABLE IF NOT EXISTS system_settings (
            key        TEXT PRIMARY KEY,
            value      TEXT,
            updated_at TEXT DEFAULT (datetime('now'))
        )
    """)

    # ── Indexes for the queries we actually run
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_user_date "
                 "ON trades(user_id, date)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trades_user_status "
                 "ON trades(user_id, execution_status, action)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_meta_runs_user_pending "
                 "ON meta_runs(user_id, applied_to_trade)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_users_google_id "
                 "ON users(google_id)")

    conn.commit()

    # Apply versioned migrations after the legacy idempotent setup. Anything
    # *new* (CHECK constraints, FK constraints, structural rebuilds) goes
    # through `_MIGRATIONS` so we have a single source of truth + audit trail
    # of what's been applied.
    _run_migrations(conn)


# ── Migrations framework ─────────────────────────────────────────────────────
#
# SQLite has no ALTER TABLE ADD CONSTRAINT, so structural changes (adding FK,
# CHECK, dropping columns) require the "12-step rebuild" pattern: create a new
# table with the desired shape, copy rows, drop the old, rename. The framework
# below tracks which migrations have been applied so they never run twice and
# wraps each one in a transaction so a half-applied migration cannot leak.
#
# To add a new migration: append a (name, fn) pair to _MIGRATIONS at the
# bottom of this section. NEVER reorder or edit an applied migration in place
# — that breaks the audit and produces silently-divergent schemas across
# environments. If you need to undo something, write a *new* migration that
# does the inverse.

def _run_migrations(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS schema_migrations (
            name       TEXT PRIMARY KEY,
            applied_at TEXT DEFAULT (datetime('now'))
        )
    """)
    applied = {r[0] for r in conn.execute(
        "SELECT name FROM schema_migrations").fetchall()}

    for name, fn in _MIGRATIONS:
        if name in applied:
            continue
        # FK enforcement must be off during a rebuild so child rows aren't
        # cascade-deleted when we DROP the old parent table. Per SQLite docs:
        # toggle outside the transaction, then verify integrity before commit.
        conn.execute("PRAGMA foreign_keys = OFF")
        try:
            conn.execute("BEGIN IMMEDIATE")
            fn(conn)
            violations = conn.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                conn.execute("ROLLBACK")
                raise RuntimeError(
                    f"Migration {name!r} produced FK violations: {violations}"
                )
            conn.execute(
                "INSERT INTO schema_migrations (name) VALUES (?)", (name,))
            conn.commit()
        except Exception:
            try: conn.execute("ROLLBACK")
            except Exception: pass
            raise
        finally:
            conn.execute("PRAGMA foreign_keys = ON")


def _migration_001_users_constraints(conn: sqlite3.Connection) -> None:
    """Rebuild `users` to:
      • drop the dead `auto_trade_paused_until` column (never read),
      • add CHECK constraints on every boolean flag (0 or 1),
      • add a login-method CHECK (must have password OR google id),
      • add a self-referencing FK on admin_suspended_by → users(id).
    """
    conn.executescript("""
        CREATE TABLE users_new (
            id                       INTEGER PRIMARY KEY AUTOINCREMENT,
            email                    TEXT UNIQUE NOT NULL,
            hashed_password          TEXT,
            google_id                TEXT,
            full_name                TEXT,
            is_admin                 INTEGER NOT NULL DEFAULT 0
                                     CHECK (is_admin IN (0, 1)),

            binance_api_key          TEXT,
            binance_secret           TEXT,
            use_testnet              INTEGER NOT NULL DEFAULT 1
                                     CHECK (use_testnet IN (0, 1)),

            auto_trade_enabled       INTEGER NOT NULL DEFAULT 0
                                     CHECK (auto_trade_enabled IN (0, 1)),
            auto_trade_time_et       TEXT,
            max_daily_loss_usdt      REAL DEFAULT 50.0,
            max_position_pct         REAL DEFAULT 0.10,
            last_auto_trade_date     TEXT,

            risk_enabled             INTEGER NOT NULL DEFAULT 0
                                     CHECK (risk_enabled IN (0, 1)),
            risk_stop_loss_pct       REAL DEFAULT 0.50,
            risk_peak_portfolio      REAL,
            risk_paused              INTEGER NOT NULL DEFAULT 0
                                     CHECK (risk_paused IN (0, 1)),
            risk_last_check          TEXT,

            max_trades_per_day       INTEGER DEFAULT 5,
            cooldown_after_losses    INTEGER DEFAULT 2,

            admin_suspended          INTEGER NOT NULL DEFAULT 0
                                     CHECK (admin_suspended IN (0, 1)),
            admin_suspended_at       TEXT,
            admin_suspended_by       INTEGER REFERENCES users(id) ON DELETE SET NULL,

            created_at               TEXT NOT NULL DEFAULT (datetime('now')),

            CHECK (hashed_password IS NOT NULL OR google_id IS NOT NULL)
        );
    """)
    conn.execute("""
        INSERT INTO users_new (
            id, email, hashed_password, google_id, full_name, is_admin,
            binance_api_key, binance_secret, use_testnet,
            auto_trade_enabled, auto_trade_time_et,
            max_daily_loss_usdt, max_position_pct, last_auto_trade_date,
            risk_enabled, risk_stop_loss_pct, risk_peak_portfolio,
            risk_paused, risk_last_check,
            max_trades_per_day, cooldown_after_losses,
            admin_suspended, admin_suspended_at, admin_suspended_by,
            created_at
        )
        SELECT
            id, email, hashed_password, google_id, full_name,
            COALESCE(is_admin, 0),
            binance_api_key, binance_secret,
            COALESCE(use_testnet, 1),
            COALESCE(auto_trade_enabled, 0), auto_trade_time_et,
            COALESCE(max_daily_loss_usdt, 50.0),
            COALESCE(max_position_pct, 0.10),
            last_auto_trade_date,
            COALESCE(risk_enabled, 0),
            COALESCE(risk_stop_loss_pct, 0.50),
            risk_peak_portfolio,
            COALESCE(risk_paused, 0),
            risk_last_check,
            COALESCE(max_trades_per_day, 5),
            COALESCE(cooldown_after_losses, 2),
            COALESCE(admin_suspended, 0), admin_suspended_at, admin_suspended_by,
            COALESCE(created_at, datetime('now'))
        FROM users
    """)
    conn.executescript("""
        DROP TABLE users;
        ALTER TABLE users_new RENAME TO users;
        CREATE INDEX IF NOT EXISTS idx_users_google_id ON users(google_id);
    """)


def _migration_002_trades_with_fk(conn: sqlite3.Connection) -> None:
    """Rebuild `trades` to add proper FK constraints:
      • user_id → users(id) ON DELETE CASCADE
      • meta_run_id → meta_runs(id) ON DELETE SET NULL
    Orphan meta_run_id values (pointing to a non-existent run) are nulled out
    during the copy so the FK doesn't reject them.
    """
    conn.executescript("""
        CREATE TABLE trades_new (
            user_id              INTEGER NOT NULL
                                 REFERENCES users(id) ON DELETE CASCADE,
            date                 TEXT NOT NULL,

            market_signal        TEXT,
            market_confidence    REAL,
            market_reasons       TEXT,

            news_signal          TEXT,
            news_confidence      REAL,
            news_reasons         TEXT,

            economic_signal      TEXT,
            economic_confidence  REAL,
            economic_reasons     TEXT,

            onchain_signal       TEXT,
            onchain_confidence   REAL,
            onchain_reasons      TEXT,

            market_weight        REAL,
            news_weight          REAL,
            economic_weight      REAL,
            onchain_weight       REAL,
            market_weight_prev   REAL,
            news_weight_prev     REAL,
            economic_weight_prev REAL,
            onchain_weight_prev  REAL,
            weight_changes       TEXT,

            position_buy_pct        REAL,
            position_sell_pct       REAL,
            position_size_reasoning TEXT,
            volatility_regime       TEXT,

            combined_score      REAL,
            action              TEXT,
            action_reason       TEXT,
            execution_status    TEXT,
            order_id            TEXT,
            amount              REAL,

            btc_price           REAL,
            usdt_before         REAL,
            btc_before          REAL,
            usdt_after          REAL,
            btc_after           REAL,

            portfolio_before    REAL,
            portfolio_after     REAL,
            pnl_usdt            REAL,
            cumulative_pnl_usdt REAL,

            operation_number    INTEGER,
            meta_run_id         INTEGER REFERENCES meta_runs(id) ON DELETE SET NULL,

            PRIMARY KEY (user_id, date)
        );
    """)
    conn.execute("""
        INSERT INTO trades_new (
            user_id, date,
            market_signal, market_confidence, market_reasons,
            news_signal, news_confidence, news_reasons,
            economic_signal, economic_confidence, economic_reasons,
            onchain_signal, onchain_confidence, onchain_reasons,
            market_weight, news_weight, economic_weight, onchain_weight,
            market_weight_prev, news_weight_prev, economic_weight_prev, onchain_weight_prev,
            weight_changes,
            position_buy_pct, position_sell_pct, position_size_reasoning,
            volatility_regime, combined_score, action, action_reason,
            execution_status, order_id, amount,
            btc_price, usdt_before, btc_before, usdt_after, btc_after,
            portfolio_before, portfolio_after, pnl_usdt, cumulative_pnl_usdt,
            operation_number, meta_run_id
        )
        SELECT
            user_id, date,
            market_signal, market_confidence, market_reasons,
            news_signal, news_confidence, news_reasons,
            economic_signal, economic_confidence, economic_reasons,
            onchain_signal, onchain_confidence, onchain_reasons,
            market_weight, news_weight, economic_weight, onchain_weight,
            market_weight_prev, news_weight_prev, economic_weight_prev, onchain_weight_prev,
            weight_changes,
            position_buy_pct, position_sell_pct, position_size_reasoning,
            volatility_regime, combined_score, action, action_reason,
            execution_status, order_id, amount,
            btc_price, usdt_before, btc_before, usdt_after, btc_after,
            portfolio_before, portfolio_after, pnl_usdt, cumulative_pnl_usdt,
            operation_number,
            CASE WHEN meta_run_id IN (SELECT id FROM meta_runs)
                 THEN meta_run_id ELSE NULL END
        FROM trades
    """)
    conn.executescript("""
        DROP TABLE trades;
        ALTER TABLE trades_new RENAME TO trades;
        CREATE INDEX IF NOT EXISTS idx_trades_user_date
            ON trades(user_id, date);
        CREATE INDEX IF NOT EXISTS idx_trades_user_status
            ON trades(user_id, execution_status, action);
    """)


def _migration_003_meta_runs_with_fk(conn: sqlite3.Connection) -> None:
    """Add user_id FK to meta_runs."""
    conn.executescript("""
        CREATE TABLE meta_runs_new (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id              INTEGER NOT NULL
                                 REFERENCES users(id) ON DELETE CASCADE,
            run_at               TEXT DEFAULT (datetime('now')),
            triggered_by         TEXT,
            market_weight        REAL,
            news_weight          REAL,
            economic_weight      REAL,
            onchain_weight       REAL,
            market_weight_prev   REAL,
            news_weight_prev     REAL,
            economic_weight_prev REAL,
            onchain_weight_prev  REAL,
            market_score         REAL,
            news_score           REAL,
            economic_score       REAL,
            onchain_score        REAL,
            weight_changes       TEXT,
            reasoning            TEXT,
            applied_to_trade     TEXT,
            action_threshold     REAL,
            position_buy_pct     REAL,
            position_sell_pct    REAL
        );
    """)
    conn.execute("""
        INSERT INTO meta_runs_new (
            id, user_id, run_at, triggered_by,
            market_weight, news_weight, economic_weight, onchain_weight,
            market_weight_prev, news_weight_prev, economic_weight_prev, onchain_weight_prev,
            market_score, news_score, economic_score, onchain_score,
            weight_changes, reasoning, applied_to_trade,
            action_threshold, position_buy_pct, position_sell_pct
        )
        SELECT
            id, user_id, run_at, triggered_by,
            market_weight, news_weight, economic_weight, onchain_weight,
            market_weight_prev, news_weight_prev, economic_weight_prev, onchain_weight_prev,
            market_score, news_score, economic_score, onchain_score,
            weight_changes, reasoning, applied_to_trade,
            action_threshold, position_buy_pct, position_sell_pct
        FROM meta_runs
        WHERE user_id IN (SELECT id FROM users)
    """)
    conn.executescript("""
        DROP TABLE meta_runs;
        ALTER TABLE meta_runs_new RENAME TO meta_runs;
        CREATE INDEX IF NOT EXISTS idx_meta_runs_user_pending
            ON meta_runs(user_id, applied_to_trade);
    """)


def _migration_005_audit_log(conn: sqlite3.Connection) -> None:
    """Append-only audit trail for sensitive admin actions. Every row is a
    (who, what, when, target) tuple with optional JSON metadata + request
    fingerprint. Rows are never updated or deleted by the app — if an admin
    is later removed, actor_id flips to NULL via FK SET NULL but the row
    stays so the historical record is preserved."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            ts          TEXT NOT NULL DEFAULT (datetime('now')),
            actor_id    INTEGER REFERENCES users(id) ON DELETE SET NULL,
            action      TEXT NOT NULL,
            target_id   INTEGER,
            metadata    TEXT,
            ip          TEXT,
            user_agent  TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_audit_log_actor  ON audit_log(actor_id, ts);
        CREATE INDEX IF NOT EXISTS idx_audit_log_target ON audit_log(target_id, ts);
        CREATE INDEX IF NOT EXISTS idx_audit_log_action ON audit_log(action, ts);
    """)


def _migration_004_meta_reviews_with_fk(conn: sqlite3.Connection) -> None:
    """Add user_id FK to meta_reviews."""
    conn.executescript("""
        CREATE TABLE meta_reviews_new (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL
                            REFERENCES users(id) ON DELETE CASCADE,
            review_date     TEXT NOT NULL,
            from_op         INTEGER NOT NULL,
            to_op           INTEGER NOT NULL,
            total_trades    INTEGER,
            wins            INTEGER,
            losses          INTEGER,
            win_rate        REAL,
            total_pnl       REAL,
            avg_pnl         REAL,
            best_trade_pnl  REAL,
            worst_trade_pnl REAL,
            review_text     TEXT,
            created_at      TEXT DEFAULT (datetime('now'))
        );
    """)
    conn.execute("""
        INSERT INTO meta_reviews_new
        SELECT * FROM meta_reviews
        WHERE user_id IN (SELECT id FROM users)
    """)
    conn.executescript("""
        DROP TABLE meta_reviews;
        ALTER TABLE meta_reviews_new RENAME TO meta_reviews;
    """)


_MIGRATIONS: list[tuple[str, callable]] = [
    ("2026_04_30_01_users_constraints",  _migration_001_users_constraints),
    ("2026_04_30_02_trades_with_fk",     _migration_002_trades_with_fk),
    ("2026_04_30_03_meta_runs_with_fk",  _migration_003_meta_runs_with_fk),
    ("2026_04_30_04_meta_reviews_with_fk", _migration_004_meta_reviews_with_fk),
    ("2026_04_30_05_audit_log",          _migration_005_audit_log),
]


def init_db() -> None:
    """Public entry-point: ensure the schema is in place at app startup."""
    conn = _get_conn()
    conn.close()


# ── Public API ───────────────────────────────────────────────────────────────

def save_trade(state: dict, user_id: int) -> None:
    """
    Save today's trading result to the database (scoped to the given user).
    If today's date already exists for this user, it is replaced.
    """
    if not user_id:
        raise ValueError("save_trade requires a user_id")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    # ── Extract execution details
    details        = state.get("execution_details") or {}
    balance_before = details.get("balance_before") or {}
    balance_after  = details.get("balance_after") or {}

    usdt_before = balance_before.get("USDT", 0.0)
    btc_before  = balance_before.get("BTC",  0.0)
    usdt_after  = balance_after.get("USDT",  usdt_before)
    btc_after   = balance_after.get("BTC",   btc_before)

    btc_price = float(state.get("btc_price_at_decision") or 0.0)

    portfolio_before = round(usdt_before + btc_before * btc_price, 2)
    portfolio_after  = round(usdt_after  + btc_after  * btc_price, 2)

    # ── Dynamic weights + position sizing collected before opening the txn
    weights      = state.get("agent_weights") or {
        "market": 0.25, "news": 0.25, "economic": 0.25, "onchain": 0.25,
    }
    meta_report  = state.get("meta_report")   or {}
    prev_weights = meta_report.get("previous_weights") or {}
    wt_changes   = meta_report.get("weight_changes")   or []
    pos_size     = state.get("position_size") or {}

    # ── Single transaction: read prior P&L anchors, compute op number,
    #    upsert the row, and mark the latest meta_run as applied — atomically.
    conn = _get_conn()
    try:
        conn.execute("BEGIN IMMEDIATE")

        init_row = conn.execute(
            "SELECT portfolio_before FROM trades "
            "WHERE user_id = ? AND date != ? ORDER BY date ASC LIMIT 1",
            (user_id, today),
        ).fetchone()
        initial_capital = init_row["portfolio_before"] if init_row else portfolio_before

        prev_row = conn.execute(
            "SELECT portfolio_after FROM trades "
            "WHERE user_id = ? AND date < ? ORDER BY date DESC LIMIT 1",
            (user_id, today),
        ).fetchone()
        prev_portfolio = prev_row["portfolio_after"] if prev_row else initial_capital

        pnl_usdt  = round(portfolio_after - prev_portfolio, 2)
        cumul_pnl = round(portfolio_after - initial_capital, 2)

        row_op = conn.execute(
            "SELECT COALESCE(MAX(operation_number), 0) AS max_op FROM trades WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        op_number = row_op["max_op"] + 1

        record = {
            "user_id":              user_id,
            "date":                 today,
            "market_signal":        state.get("market_signal") or "",
            "market_confidence":    state.get("market_confidence"),
            "market_reasons":       json.dumps(state.get("market_reasons") or []),
            "news_signal":          state.get("news_signal") or "",
            "news_confidence":      state.get("news_confidence"),
            "news_reasons":         json.dumps(state.get("news_reasons") or []),
            "economic_signal":      state.get("economic_signal") or "",
            "economic_confidence":  state.get("economic_confidence"),
            "economic_reasons":     json.dumps(state.get("economic_reasons") or []),
            "onchain_signal":       state.get("onchain_signal") or "",
            "onchain_confidence":   state.get("onchain_confidence"),
            "onchain_reasons":      json.dumps(state.get("onchain_reasons") or []),
            "market_weight":        float(weights.get("market", 1/4)),
            "news_weight":          float(weights.get("news", 1/4)),
            "economic_weight":      float(weights.get("economic", 1/4)),
            "onchain_weight":       float(weights.get("onchain", 1/4)),
            "market_weight_prev":   float(prev_weights.get("market", 1/4))   if prev_weights else None,
            "news_weight_prev":     float(prev_weights.get("news", 1/4))     if prev_weights else None,
            "economic_weight_prev": float(prev_weights.get("economic", 1/4)) if prev_weights else None,
            "onchain_weight_prev":  float(prev_weights.get("onchain", 1/4))  if prev_weights else None,
            "weight_changes":       " | ".join(wt_changes),
            "position_buy_pct":        pos_size.get("buy_pct"),
            "position_sell_pct":       pos_size.get("sell_pct"),
            "position_size_reasoning": state.get("position_size_reasoning") or "",
            "volatility_regime":       state.get("market_volatility_regime") or "",
            "combined_score":          round(float(state.get("combined_score") or 0), 4),
            "action":                  state.get("action") or "",
            "action_reason":           state.get("action_reason") or "",
            "execution_status":        state.get("execution_status") or "",
            "order_id":                str(details.get("order_id") or ""),
            "amount":                  details.get("amount"),
            "btc_price":               btc_price,
            "usdt_before":             usdt_before,
            "btc_before":              btc_before,
            "usdt_after":              usdt_after,
            "btc_after":               btc_after,
            "portfolio_before":        portfolio_before,
            "portfolio_after":         portfolio_after,
            "pnl_usdt":                pnl_usdt,
            "cumulative_pnl_usdt":     cumul_pnl,
            "operation_number":        op_number,
        }

        placeholders = ", ".join(["?"] * len(_COLUMNS))
        col_names    = ", ".join(_COLUMNS)
        values       = [record.get(c) for c in _COLUMNS]
        conn.execute(
            f"INSERT OR REPLACE INTO trades ({col_names}) VALUES ({placeholders})",
            values,
        )

        # Mark the user's latest pending meta_run as picked up by this trade
        # — same connection so it can't end up half-applied.
        meta_row = conn.execute(
            "SELECT id FROM meta_runs WHERE user_id = ? AND applied_to_trade IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        if meta_row:
            conn.execute(
                "UPDATE meta_runs SET applied_to_trade = ? WHERE id = ?",
                (today, meta_row["id"]),
            )
            conn.execute(
                "UPDATE trades SET meta_run_id = ? WHERE user_id = ? AND date = ?",
                (meta_row["id"], user_id, today),
            )

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    print(f"\n=== MEMORY: Trade saved (user {user_id}, {today}) — Operation #{op_number} ===")
    print(f"  Action: {record['action']} | Status: {record['execution_status']} | "
          f"P&L: {pnl_usdt:+,.2f} | Cumul: {cumul_pnl:+,.2f}")

    # Friday review is triggered out-of-band by the API layer (see
    # api.py _meta_review_async) — we used to call _trigger_meta_review here
    # synchronously, which blocked the trade response on a slow LLM call.


def load_history(user_id: int) -> list[dict]:
    """Return all trade rows for the given user, ordered by date."""
    if not user_id:
        raise ValueError("load_history requires a user_id")
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM trades WHERE user_id = ? ORDER BY date ASC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def needs_meta_review(user_id: int) -> bool:
    """True on Fridays when this user has at least one trade and we haven't
    already saved a meta review row for today. Used by the API layer to decide
    whether to fire `_trigger_meta_review` in the background."""
    if datetime.now(timezone.utc).weekday() != 4:
        return False
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn = _get_conn()
    try:
        op_row = conn.execute(
            "SELECT COALESCE(MAX(operation_number), 0) AS n FROM trades WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if not op_row or not op_row["n"]:
            return False
        already = conn.execute(
            "SELECT 1 FROM meta_reviews WHERE user_id = ? "
            "AND substr(review_date, 1, 10) = ? LIMIT 1",
            (user_id, today),
        ).fetchone()
        return not already
    finally:
        conn.close()


# ── Meta Runs (separate from trades — pending changes for next trade) ───────

def save_meta_run(meta_result: dict, user_id: int, triggered_by: str = "trade") -> int:
    """
    Persist a Meta-Manager run as its own row in meta_runs (scoped to user_id).
    Returns the new meta_runs id.
    """
    if not user_id:
        raise ValueError("save_meta_run requires a user_id")

    weights = meta_result.get("agent_weights") or {}
    report  = meta_result.get("meta_report")   or {}
    prev_w  = report.get("previous_weights")   or {}
    scores  = report.get("agent_scores")       or {}
    pos     = meta_result.get("position_size_base") or {}

    def _score(name: str) -> float | None:
        s = scores.get(name)
        if isinstance(s, dict):
            try:
                return float(s.get("score") or 0)
            except (ValueError, TypeError):
                return None
        return None

    conn = _get_conn()
    try:
        cur = conn.execute(
            """INSERT INTO meta_runs (
                user_id, triggered_by,
                market_weight, news_weight, economic_weight, onchain_weight,
                market_weight_prev, news_weight_prev, economic_weight_prev, onchain_weight_prev,
                market_score, news_score, economic_score, onchain_score,
                weight_changes, reasoning,
                action_threshold, position_buy_pct, position_sell_pct
            ) VALUES (?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?, ?,?,?)""",
            (
                user_id, triggered_by,
                weights.get("market"), weights.get("news"),
                weights.get("economic"), weights.get("onchain"),
                prev_w.get("market"), prev_w.get("news"),
                prev_w.get("economic"), prev_w.get("onchain"),
                _score("market"), _score("news"), _score("economic"), _score("onchain"),
                " | ".join(report.get("weight_changes") or []),
                report.get("reasoning") or "",
                meta_result.get("action_threshold"),
                pos.get("buy_pct"), pos.get("sell_pct"),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def load_latest_meta_run(user_id: int) -> dict | None:
    """Return the user's most recent meta_runs row, or None."""
    if not user_id:
        return None
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM meta_runs WHERE user_id = ? ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_operation_count(user_id: int) -> int:
    """Return the user's current total number of operations."""
    if not user_id:
        return 0
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT COALESCE(MAX(operation_number), 0) AS cnt FROM trades WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        return row["cnt"]
    finally:
        conn.close()


def load_meta_reviews(user_id: int) -> list[dict]:
    """Return the user's meta reviews ordered by id."""
    if not user_id:
        return []
    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM meta_reviews WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def trigger_meta_review(user_id: int, current_op: int) -> None:
    """
    Run a comprehensive LLM review of the user's last 10 operations.
    Saves the review to the meta_reviews table. Public so the API layer can
    schedule it as a background task instead of blocking save_trade().
    """
    if not user_id:
        return
    from_op = current_op - 9
    to_op = current_op

    conn = _get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM trades WHERE user_id = ? AND operation_number BETWEEN ? AND ? "
            "ORDER BY operation_number ASC",
            (user_id, from_op, to_op),
        ).fetchall()
        trades = [dict(r) for r in rows]
    finally:
        conn.close()

    if not trades:
        print("  Meta review: No trades found in range — skipping.")
        return

    # ── Compute stats
    pnls = []
    wins = 0
    executed = [t for t in trades if t.get("execution_status") == "executed"
                and t.get("action") in ("BUY", "SELL")]
    for t in executed:
        try:
            pnl = float(t.get("pnl_usdt") or 0)
        except (ValueError, TypeError):
            pnl = 0.0
        pnls.append(pnl)
        if pnl > 0:
            wins += 1

    total_pnl = sum(pnls)
    avg_pnl = total_pnl / len(pnls) if pnls else 0
    best_pnl = max(pnls) if pnls else 0
    worst_pnl = min(pnls) if pnls else 0
    win_rate = wins / len(pnls) if pnls else 0

    # ── Build full log for LLM
    log_lines = []
    for t in trades:
        log_lines.append(
            f"Op#{t.get('operation_number')} | {t.get('date')} | {t.get('action')} | "
            f"Score: {t.get('combined_score')} | Status: {t.get('execution_status')} | "
            f"P&L: {t.get('pnl_usdt')} | "
            f"Signals: M={t.get('market_signal')}({t.get('market_confidence')}) "
            f"N={t.get('news_signal')}({t.get('news_confidence')}) "
            f"E={t.get('economic_signal')}({t.get('economic_confidence')}) | "
            f"Weights: M={t.get('market_weight')} N={t.get('news_weight')} E={t.get('economic_weight')} | "
            f"Position: buy={t.get('position_buy_pct')} sell={t.get('position_sell_pct')} vol={t.get('volatility_regime')} | "
            f"Reason: {t.get('action_reason', '')[:100]}"
        )
    full_log = "\n".join(log_lines)

    prompt = f"""You are the Meta-Manager of a Bitcoin trading system performing a periodic review.

Review the last 10 trading operations (#{from_op} to #{to_op}) and provide a comprehensive analysis.

== FULL OPERATION LOG ==
{full_log}

== STATISTICS ==
- Total operations: {len(trades)}
- Executed trades: {len(executed)}
- Wins: {wins} | Losses: {len(pnls) - wins}
- Win rate: {win_rate:.0%}
- Total P&L: ${total_pnl:,.2f}
- Average P&L: ${avg_pnl:,.2f}
- Best trade: ${best_pnl:,.2f}
- Worst trade: ${worst_pnl:,.2f}

== YOUR TASK ==
Analyze these 10 operations and provide:
1. Overall performance assessment
2. Which agent performed best and worst, and why
3. Were position sizing decisions appropriate?
4. Were there any patterns in wins vs losses?
5. Specific recommendations for the next 10 operations

Write a clear, actionable review (200-400 words).
"""

    try:
        from config import call_claude
        # Reviews are 200-400 words → ~600-1200 tokens, with headroom for any
        # bullet-list expansion. 4096 max_tokens is safely above that.
        review_text = call_claude(prompt, max_tokens=4096)
        print(f"  Meta review completed — saving to DB.")
    except Exception as e:
        review_text = f"LLM review failed: {e}"
        print(f"  Meta review LLM call failed: {e}")

    # ── Save review
    review_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    conn = _get_conn()
    try:
        conn.execute(
            """INSERT INTO meta_reviews
               (user_id, review_date, from_op, to_op, total_trades, wins, losses,
                win_rate, total_pnl, avg_pnl, best_trade_pnl, worst_trade_pnl, review_text)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (user_id, review_date, from_op, to_op, len(executed), wins,
             len(pnls) - wins, round(win_rate, 4),
             round(total_pnl, 2), round(avg_pnl, 2),
             round(best_pnl, 2), round(worst_pnl, 2), review_text),
        )
        conn.commit()
    finally:
        conn.close()

    print(f"  Meta review saved: ops {from_op}-{to_op} | WR {win_rate:.0%} | P&L ${total_pnl:,.2f}")


# ── User Management ─────────────────────────────────────────────────────────

def create_user(
    email: str,
    hashed_password: str | None = None,
    full_name: str | None = None,
    google_id: str | None = None,
    is_admin: bool = False,
) -> int:
    """
    Create a new user. Either hashed_password or google_id must be provided.
    Raises sqlite3.IntegrityError if email already exists.
    Returns: new user_id.
    """
    if not hashed_password and not google_id:
        raise ValueError("Either hashed_password or google_id is required.")

    conn = _get_conn()
    try:
        cur = conn.execute(
            """INSERT INTO users (email, hashed_password, google_id, full_name, is_admin)
               VALUES (?, ?, ?, ?, ?)""",
            (email.lower().strip(), hashed_password, google_id, full_name, 1 if is_admin else 0),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_by_email(email: str) -> dict | None:
    """Return user row by email (case-insensitive), or None."""
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.lower().strip(),),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> dict | None:
    """Return user row by id, or None."""
    conn = _get_conn()
    try:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def list_users_with_trades() -> list[dict]:
    """Return one row per user that has at least one trade, joined with the
    user's email/name so the admin Performance panel can label each row
    without a second round-trip per user."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            """SELECT u.id, u.email, u.full_name, u.is_admin
               FROM users u
               WHERE EXISTS (SELECT 1 FROM trades t WHERE t.user_id = u.id)
               ORDER BY u.id"""
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def list_all_users_with_metrics() -> list[dict]:
    """Return every user joined with lightweight trade metrics for the admin
    Users page. One round-trip; performance-heavy fields (CR, drawdown, etc.)
    are computed in the API layer from load_history()."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            """SELECT u.id, u.email, u.full_name, u.is_admin, u.created_at,
                      u.auto_trade_enabled, u.admin_suspended, u.admin_suspended_at,
                      u.binance_api_key IS NOT NULL                 AS has_keys,
                      u.use_testnet,
                      u.risk_paused,
                      (SELECT COUNT(*)         FROM trades t WHERE t.user_id = u.id) AS trade_count,
                      (SELECT MAX(t.date)      FROM trades t WHERE t.user_id = u.id) AS last_trade_date,
                      (SELECT t.portfolio_after FROM trades t
                          WHERE t.user_id = u.id ORDER BY t.date DESC LIMIT 1)       AS last_portfolio,
                      (SELECT t.btc_after      FROM trades t
                          WHERE t.user_id = u.id ORDER BY t.date DESC LIMIT 1)       AS last_btc,
                      (SELECT t.usdt_after     FROM trades t
                          WHERE t.user_id = u.id ORDER BY t.date DESC LIMIT 1)       AS last_usdt,
                      (SELECT t.btc_price      FROM trades t
                          WHERE t.user_id = u.id ORDER BY t.date DESC LIMIT 1)       AS last_btc_price
               FROM users u
               ORDER BY u.created_at DESC"""
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


def append_audit(
    actor_id: int | None,
    action: str,
    target_id: int | None = None,
    metadata: dict | None = None,
    ip: str | None = None,
    user_agent: str | None = None,
) -> None:
    """Insert an audit_log row. Failures are swallowed — losing telemetry must
    never break the action it was tracking. Callers should still surface a
    server-side log line so we can detect a quiet audit outage."""
    try:
        conn = _get_conn()
        try:
            conn.execute(
                "INSERT INTO audit_log (actor_id, action, target_id, metadata, ip, user_agent) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    actor_id,
                    action,
                    target_id,
                    json.dumps(metadata) if metadata else None,
                    ip,
                    (user_agent[:300] if user_agent else None),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        print(f"[audit_log] WARN: failed to append {action!r}: {e}")


def set_user_suspended(user_id: int, suspended: bool, admin_id: int | None = None) -> None:
    """Admin moderation toggle. Suspending also clears auto_trade_enabled so the
    scheduler stops picking the user up. Unsuspending does NOT re-enable auto-
    trading — the user has to opt back in themselves, which is the safer default."""
    conn = _get_conn()
    try:
        if suspended:
            conn.execute(
                """UPDATE users
                   SET admin_suspended = 1,
                       admin_suspended_at = datetime('now'),
                       admin_suspended_by = ?,
                       auto_trade_enabled = 0
                   WHERE id = ?""",
                (admin_id, user_id),
            )
        else:
            conn.execute(
                """UPDATE users
                   SET admin_suspended = 0,
                       admin_suspended_at = NULL,
                       admin_suspended_by = NULL
                   WHERE id = ?""",
                (user_id,),
            )
        conn.commit()
    finally:
        conn.close()


def update_binance_keys(
    user_id: int,
    api_key_encrypted: str,
    secret_encrypted: str,
    use_testnet: bool = True,
) -> None:
    """Save Fernet-encrypted Binance credentials for a user."""
    conn = _get_conn()
    try:
        conn.execute(
            """UPDATE users
               SET binance_api_key = ?, binance_secret = ?, use_testnet = ?
               WHERE id = ?""",
            (api_key_encrypted, secret_encrypted, 1 if use_testnet else 0, user_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_binance_keys(user_id: int) -> dict | None:
    """
    Return encrypted Binance credentials for a user, or None if missing.
    Shape: {"api_key": str, "secret": str, "use_testnet": bool}
    The keys are still encrypted — caller must decrypt with Fernet.
    """
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT binance_api_key, binance_secret, use_testnet FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        if not row or not row["binance_api_key"]:
            return None
        return {
            "api_key":     row["binance_api_key"],
            "secret":      row["binance_secret"],
            "use_testnet": bool(row["use_testnet"]),
        }
    finally:
        conn.close()


def delete_binance_keys(user_id: int) -> None:
    """Remove a user's Binance credentials."""
    conn = _get_conn()
    try:
        conn.execute(
            "UPDATE users SET binance_api_key = NULL, binance_secret = NULL WHERE id = ?",
            (user_id,),
        )
        conn.commit()
    finally:
        conn.close()


# ── Risk management (drawdown stop-loss) ────────────────────────────────────

def get_risk_settings(user_id: int) -> dict:
    """Return the user's risk settings, with sensible defaults."""
    conn = _get_conn()
    try:
        row = conn.execute(
            """SELECT risk_enabled, risk_stop_loss_pct, risk_peak_portfolio,
                      risk_paused, risk_last_check
               FROM users WHERE id = ?""",
            (user_id,),
        ).fetchone()
    finally:
        conn.close()

    if not row:
        return {
            "enabled": False, "stop_loss_pct": 0.50,
            "peak_portfolio": None, "paused": False, "last_check": None,
        }
    return {
        "enabled":        bool(row["risk_enabled"]),
        "stop_loss_pct":  float(row["risk_stop_loss_pct"] or 0.50),
        "peak_portfolio": float(row["risk_peak_portfolio"]) if row["risk_peak_portfolio"] is not None else None,
        "paused":         bool(row["risk_paused"]),
        "last_check":     row["risk_last_check"],
    }


def update_risk_settings(
    user_id: int,
    *,
    enabled: bool | None = None,
    stop_loss_pct: float | None = None,
    peak_portfolio: float | None = None,
    paused: bool | None = None,
    last_check: str | None = None,
    reset_peak: bool = False,
) -> None:
    """Patch any subset of the user's risk settings."""
    fields, params = [], []
    if enabled is not None:        fields.append("risk_enabled = ?");        params.append(1 if enabled else 0)
    if stop_loss_pct is not None:  fields.append("risk_stop_loss_pct = ?");  params.append(float(stop_loss_pct))
    if peak_portfolio is not None: fields.append("risk_peak_portfolio = ?"); params.append(float(peak_portfolio))
    if paused is not None:         fields.append("risk_paused = ?");         params.append(1 if paused else 0)
    if last_check is not None:     fields.append("risk_last_check = ?");     params.append(last_check)
    if reset_peak:                 fields.append("risk_peak_portfolio = NULL")

    if not fields:
        return
    params.append(user_id)

    conn = _get_conn()
    try:
        conn.execute(f"UPDATE users SET {', '.join(fields)} WHERE id = ?", params)
        conn.commit()
    finally:
        conn.close()



def list_risk_enabled_users() -> list[dict]:
    """Return all users with risk monitoring enabled (used by background monitor)."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            """SELECT id, email, is_admin,
                      risk_stop_loss_pct, risk_peak_portfolio, risk_paused
               FROM users WHERE risk_enabled = 1"""
        ).fetchall()
    finally:
        conn.close()
    return [dict(r) for r in rows]


# ── System settings (key/value store) ────────────────────────────────────────

def get_system_setting(key: str) -> str | None:
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT value FROM system_settings WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else None
    finally:
        conn.close()


def set_system_setting(key: str, value: str) -> None:
    conn = _get_conn()
    try:
        conn.execute(
            "INSERT INTO system_settings (key, value, updated_at) "
            "VALUES (?, ?, datetime('now')) "
            "ON CONFLICT(key) DO UPDATE SET "
            "value = excluded.value, updated_at = datetime('now')",
            (key, value),
        )
        conn.commit()
    finally:
        conn.close()


# ── Auto-trade scheduling: admin's global run-times + per-user opt-in ────────
#
# The admin picks N times per day (max 6). Each user opts INTO a subset of
# those times — their wallet only auto-trades at the slots they checked.
#
# Storage:
#   • Admin times          → system_settings['auto_trade_times'] (JSON list)
#   • Per-user opt-in list → users.auto_trade_time_et (JSON list, repurposed
#                            from its old single-string use; NULL = none)
#
# When the admin saves a new schedule we auto-prune each user's opt-in list
# so it never references a time the admin removed (silent decay would be
# confusing — "I checked 06:00 but nothing fires" if admin had since dropped
# 06:00 from the schedule).

_AUTO_TRADE_TIMES_KEY = "auto_trade_times"


def get_admin_run_times() -> list[str]:
    """The admin-configured list of HH:MM slots. Empty = no schedule active."""
    raw = get_system_setting(_AUTO_TRADE_TIMES_KEY)
    if not raw:
        return []
    try:
        v = json.loads(raw)
    except (ValueError, TypeError):
        return []
    return [t for t in v if isinstance(t, str)] if isinstance(v, list) else []


def set_admin_run_times(times: list[str]) -> None:
    """Persist the admin's run-times list. Caller is responsible for validating
    format / count / uniqueness — this layer only serialises."""
    set_system_setting(_AUTO_TRADE_TIMES_KEY, json.dumps(list(times)))


def get_user_run_times(user_id: int) -> list[str]:
    """The user's opt-in subset of the admin schedule. Empty = participates in
    nothing (auto_trade_enabled may still be on but no slots are selected)."""
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT auto_trade_time_et FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    finally:
        conn.close()
    if not row or not row["auto_trade_time_et"]:
        return []
    try:
        v = json.loads(row["auto_trade_time_et"])
    except (ValueError, TypeError):
        return []
    return [t for t in v if isinstance(t, str)] if isinstance(v, list) else []


def set_user_run_times(user_id: int, times: list[str]) -> None:
    """Save the user's opt-in list. Caller is responsible for ensuring these
    are a subset of the admin's current schedule (or empty)."""
    payload = json.dumps(list(times)) if times else None
    conn = _get_conn()
    try:
        conn.execute(
            "UPDATE users SET auto_trade_time_et = ? WHERE id = ?",
            (payload, user_id),
        )
        conn.commit()
    finally:
        conn.close()


def list_users_opted_into_slot(slot: str) -> list[dict]:
    """Active users whose opt-in list contains `slot`. Excludes admin-suspended
    and stop-loss-paused users so the scheduler never trades them. Used by the
    multi-time fan-out at each scheduled tick."""
    conn = _get_conn()
    try:
        rows = conn.execute(
            """SELECT id, email, full_name, auto_trade_time_et
               FROM users
               WHERE auto_trade_enabled  = 1
                 AND COALESCE(admin_suspended, 0) = 0
                 AND COALESCE(risk_paused, 0)     = 0
                 AND auto_trade_time_et IS NOT NULL"""
        ).fetchall()
    finally:
        conn.close()

    out = []
    for r in rows:
        try:
            times = json.loads(r["auto_trade_time_et"] or "[]")
        except (ValueError, TypeError):
            continue
        if isinstance(times, list) and slot in times:
            out.append(dict(r))
    return out


def prune_user_run_times_to(allowed: list[str]) -> int:
    """Drop any user opt-ins for slots no longer in the admin's schedule.
    Returns the number of users whose list shrank — useful for telemetry but
    callers don't have to consume it. Idempotent."""
    allowed_set = set(allowed)
    conn = _get_conn()
    changed = 0
    try:
        rows = conn.execute(
            "SELECT id, auto_trade_time_et FROM users "
            "WHERE auto_trade_time_et IS NOT NULL"
        ).fetchall()
        for r in rows:
            try:
                cur = json.loads(r["auto_trade_time_et"] or "[]")
            except (ValueError, TypeError):
                cur = []
            if not isinstance(cur, list):
                continue
            kept = [t for t in cur if t in allowed_set]
            if len(kept) != len(cur):
                payload = json.dumps(kept) if kept else None
                conn.execute(
                    "UPDATE users SET auto_trade_time_et = ? WHERE id = ?",
                    (payload, r["id"]),
                )
                changed += 1
        conn.commit()
    finally:
        conn.close()
    return changed


def set_user_auto_trade(
    user_id: int,
    enabled: bool,
    default_times: list[str] | None = None,
) -> None:
    """Toggle the user's master auto-trade switch. When enabling AND the user
    has no opt-in list yet, seed it with `default_times` (typically the full
    admin schedule) so the new opt-in is meaningful — otherwise the user would
    flip auto-trade ON but participate in zero slots, which is a confusing
    no-op state. Disabling never touches the saved opt-in list — re-enabling
    later restores the previous selection."""
    conn = _get_conn()
    try:
        if enabled:
            existing = conn.execute(
                "SELECT auto_trade_time_et FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            has_list = existing and existing["auto_trade_time_et"]
            if not has_list and default_times:
                conn.execute(
                    "UPDATE users SET auto_trade_enabled = 1, "
                    "auto_trade_time_et = ? WHERE id = ?",
                    (json.dumps(list(default_times)), user_id),
                )
            else:
                conn.execute(
                    "UPDATE users SET auto_trade_enabled = 1 WHERE id = ?",
                    (user_id,),
                )
        else:
            conn.execute(
                "UPDATE users SET auto_trade_enabled = 0 WHERE id = ?",
                (user_id,),
            )
        conn.commit()
    finally:
        conn.close()


