"""
Trading Memory — persistent log of all agent decisions and trade results.

Uses SQLite for reliable storage with proper types and fast queries. One
row per day (no duplicates) — re-running the same date upserts the row.

Tables:
  trades        — one row per trading day (signals + decision + execution)
  meta_runs     — one row per Meta-Manager run (weights only after refactor)
  meta_reviews  — analytics review on a rolling 7-day cadence (LLM commentary)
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
import logging
import sqlite3
from datetime import datetime, timezone

logger = logging.getLogger("btc.memory")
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
    # Trading-limits columns (legacy, retired by migration 006). Kept in this
    # list because migration 001's rebuild references them — they need to
    # exist on the source table when 001 runs against a fresh DB. The legacy
    # ALTER loop below skips them once 006 is applied so they are never
    # silently re-added after the cleanup.
    ("max_trades_per_day",   "INTEGER DEFAULT 5"),
    ("cooldown_after_losses","INTEGER DEFAULT 2"),
    # Admin moderation — set by an admin from the Users page. Independent of
    # the user's own auto_trade_enabled flag so an admin can suspend without
    # losing the user's previous opt-in state.
    ("admin_suspended",      "INTEGER DEFAULT 0"),
    ("admin_suspended_at",   "TEXT"),
    ("admin_suspended_by",   "INTEGER"),             # user_id of the admin who suspended
]

# Columns that historically lived on `users` but have been dropped by a
# migration. The legacy idempotent ALTER loop in `_initialize_schema` checks
# `schema_migrations` and skips these once their cleanup migration has run,
# so the loop never re-adds a column the DB has deliberately retired.
_USERS_RETIRED_COLUMNS: dict[str, set[str]] = {
    "2026_05_01_06_users_drop_dead_columns": {
        "max_trades_per_day", "cooldown_after_losses",
    },
}

_COLUMNS = [
    "user_id",
    "date",
    "ts_utc",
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
    # Explainability + reproducibility (migration 008). Populated by save_trade
    # from data already in `state` — no extra LLM calls or external fetches.
    "explanation_text", "explanation_json",
    "agent_snapshot_json", "meta_snapshot_json", "decision_context_json",
    # True realised P&L tracking (migration 014). FIFO-matched per SELL trade;
    # always 0 on BUY/HOLD. `open_qty` carries the unconsumed BTC from a BUY.
    "realised_pnl_usdt", "open_qty",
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


def _retired_user_columns(conn: sqlite3.Connection) -> set[str]:
    """Return user-table column names that have been dropped by an applied
    migration. The legacy idempotent ALTER loop in `_initialize_schema`
    consults this so retired columns are never re-added after cleanup."""
    try:
        applied = {r[0] for r in conn.execute(
            "SELECT name FROM schema_migrations").fetchall()}
    except sqlite3.OperationalError:
        return set()  # schema_migrations table not yet created
    retired: set[str] = set()
    for migration_name, cols in _USERS_RETIRED_COLUMNS.items():
        if migration_name in applied:
            retired |= cols
    return retired


def _initialize_schema(conn: sqlite3.Connection) -> None:
    """Idempotent schema + migrations. Called once at app startup."""
    conn.execute(_SCHEMA)
    conn.execute(_META_REVIEWS_SCHEMA)
    conn.execute(_META_RUNS_SCHEMA)
    conn.execute(_USERS_SCHEMA)

    # ── users: add any newly-introduced columns. Skip columns that an applied
    # migration has retired — otherwise this loop would silently re-add them
    # after the cleanup migration ran.
    retired = _retired_user_columns(conn)
    existing_users = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    for col_name, col_type in _USERS_NEW_COLUMNS:
        if col_name in retired:
            continue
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


def _migration_006_users_drop_dead_columns(conn: sqlite3.Connection) -> None:
    """Drop the legacy `Daily Limits` columns from users — they were left
    over from a feature that was removed (commit 2092a6e). Nothing reads
    them anymore. Keeps `auto_trade_time_et` (which has been repurposed to
    hold the per-user JSON list of run-time slots; see get_user_run_times).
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

            risk_enabled             INTEGER NOT NULL DEFAULT 0
                                     CHECK (risk_enabled IN (0, 1)),
            risk_stop_loss_pct       REAL DEFAULT 0.10,
            risk_peak_portfolio      REAL,
            risk_paused              INTEGER NOT NULL DEFAULT 0
                                     CHECK (risk_paused IN (0, 1)),
            risk_last_check          TEXT,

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
            risk_enabled, risk_stop_loss_pct, risk_peak_portfolio,
            risk_paused, risk_last_check,
            admin_suspended, admin_suspended_at, admin_suspended_by,
            created_at
        )
        SELECT
            id, email, hashed_password, google_id, full_name, is_admin,
            binance_api_key, binance_secret, use_testnet,
            auto_trade_enabled, auto_trade_time_et,
            COALESCE(risk_enabled, 0), COALESCE(risk_stop_loss_pct, 0.10),
            risk_peak_portfolio,
            COALESCE(risk_paused, 0), risk_last_check,
            COALESCE(admin_suspended, 0), admin_suspended_at, admin_suspended_by,
            COALESCE(created_at, datetime('now'))
        FROM users
    """)
    conn.executescript("""
        DROP TABLE users;
        ALTER TABLE users_new RENAME TO users;
        CREATE INDEX IF NOT EXISTS idx_users_google_id ON users(google_id);
    """)


def _migration_007_trades_id_pk(conn: sqlite3.Connection) -> None:
    """Replace the (user_id, date) composite PK on `trades` with an
    autoincrement `id`, and add a `ts_utc` column so multiple runs per
    day are recorded as distinct rows instead of overwriting each other.

    Backfill `ts_utc` from `date` for existing rows ('YYYY-MM-DD 00:00:00')
    so chronological ordering is preserved.
    """
    conn.executescript("""
        CREATE TABLE trades_new (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id              INTEGER NOT NULL
                                 REFERENCES users(id) ON DELETE CASCADE,
            date                 TEXT NOT NULL,
            ts_utc               TEXT NOT NULL DEFAULT (datetime('now')),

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
            meta_run_id         INTEGER REFERENCES meta_runs(id) ON DELETE SET NULL
        );
    """)
    conn.execute("""
        INSERT INTO trades_new (
            user_id, date, ts_utc,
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
            user_id, date, date || ' 00:00:00',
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
        FROM trades
        ORDER BY user_id, date
    """)
    conn.executescript("""
        DROP TABLE trades;
        ALTER TABLE trades_new RENAME TO trades;
        CREATE INDEX IF NOT EXISTS idx_trades_user_date
            ON trades(user_id, date);
        CREATE INDEX IF NOT EXISTS idx_trades_user_ts
            ON trades(user_id, ts_utc);
        CREATE INDEX IF NOT EXISTS idx_trades_user_status
            ON trades(user_id, execution_status, action);
    """)


def _migration_010_backtest_runs(conn: sqlite3.Connection) -> None:
    """Create `backtest_runs` — one row per backtest invocation.

    Backtest data is fully isolated from live `trades` / `meta_runs`. The
    Backtest page lists per-user runs, so `user_id` carries an FK with
    CASCADE so a deleted user's runs disappear cleanly. `config_json` is
    the canonical record of what was simulated (start/end, agents,
    fees_bps, slippage_bps, position sizing knobs, surrogate flags) — same
    config + same `seed` + same cached data → bit-identical results.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS backtest_runs (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id         INTEGER NOT NULL
                            REFERENCES users(id) ON DELETE CASCADE,
            started_at      TEXT NOT NULL DEFAULT (datetime('now')),
            completed_at    TEXT,
            status          TEXT NOT NULL DEFAULT 'running'
                            CHECK (status IN ('running','complete','failed')),
            config_json     TEXT NOT NULL,
            seed            INTEGER NOT NULL,
            start_date      TEXT NOT NULL,
            end_date        TEXT NOT NULL,
            error           TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_backtest_runs_user
            ON backtest_runs(user_id, started_at DESC);
    """)


def _migration_011_backtest_trades(conn: sqlite3.Connection) -> None:
    """Create `backtest_trades` — one row per simulated day per run.

    Stores HOLD rows too (not just executed BUY/SELL) so the equity curve
    can be reconstructed without joining to a separate prices table. The
    weekly-evolving Meta weights are inlined as `weights_json` per row,
    which removes the need for a parallel `backtest_meta_runs` table.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS backtest_trades (
            run_id              INTEGER NOT NULL
                                REFERENCES backtest_runs(id) ON DELETE CASCADE,
            ts_utc              TEXT NOT NULL,
            action              TEXT NOT NULL
                                CHECK (action IN ('BUY','SELL','HOLD')),
            combined_score      REAL,
            btc_price           REAL NOT NULL,
            size_usdt           REAL,
            btc_amount          REAL,
            usdt_after          REAL NOT NULL,
            btc_after           REAL NOT NULL,
            portfolio_after     REAL NOT NULL,
            pnl_usdt            REAL,
            fee_usdt            REAL DEFAULT 0,
            agent_signals_json  TEXT,
            weights_json        TEXT,
            PRIMARY KEY (run_id, ts_utc)
        );
        CREATE INDEX IF NOT EXISTS idx_backtest_trades_action
            ON backtest_trades(run_id, action);
    """)


def _migration_012_backtest_metrics(conn: sqlite3.Connection) -> None:
    """Create `backtest_metrics` — denormalised summary per run.

    One row per `backtest_runs.id` so the Backtest list/detail views can
    render headline numbers (return, vs B&H, max DD, win rate, fees)
    without scanning the full `backtest_trades` history every load.
    """
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS backtest_metrics (
            run_id              INTEGER PRIMARY KEY
                                REFERENCES backtest_runs(id) ON DELETE CASCADE,
            total_return_usdt   REAL NOT NULL,
            total_return_pct    REAL NOT NULL,
            bh_return_usdt      REAL NOT NULL,
            bh_return_pct       REAL NOT NULL,
            max_drawdown_pct    REAL NOT NULL,
            num_trades          INTEGER NOT NULL,
            win_rate_pct        REAL NOT NULL,
            fees_paid_usdt      REAL NOT NULL,
            computed_at         TEXT NOT NULL DEFAULT (datetime('now'))
        );
    """)


def _migration_008_trades_explainability(conn: sqlite3.Connection) -> None:
    """Add five additive nullable TEXT columns to `trades` for explainability
    and reproducibility (issue: explanability + traceability layer).

    These are pure-additive: every column defaults to NULL so old rows stay
    valid and existing readers ignore unknown keys. No data is moved or
    dropped. New trades populate them via save_trade()'s helpers.

      • explanation_text       — multi-line human-readable summary + bullets
      • explanation_json       — structured form ({summary, bullets[]})
      • agent_snapshot_json    — per-agent signal/confidence/reasons/weight/impact
      • meta_snapshot_json     — weights, thresholds, lookback, meta_run_id
      • decision_context_json  — manager inputs/outputs (action, gates, sizing)

    Implemented as ALTER TABLE ADD COLUMN rather than the 12-step rebuild —
    SQLite supports adding nullable columns in place, and the additive shape
    means we don't need FK or CHECK changes here.
    """
    conn.executescript("""
        ALTER TABLE trades ADD COLUMN explanation_text       TEXT;
        ALTER TABLE trades ADD COLUMN explanation_json       TEXT;
        ALTER TABLE trades ADD COLUMN agent_snapshot_json    TEXT;
        ALTER TABLE trades ADD COLUMN meta_snapshot_json     TEXT;
        ALTER TABLE trades ADD COLUMN decision_context_json  TEXT;
    """)


def _migration_013_trades_user_op_index(conn: sqlite3.Connection) -> None:
    """Add a compound index on `trades(user_id, operation_number)`.

    `trigger_meta_review` ranges by `user_id AND operation_number BETWEEN ?`
    each review cycle, and the existing indexes (user_id+date, user_id+ts_utc)
    don't cover that predicate — SQLite was falling back to a per-user scan.
    Pure additive, transactional, idempotent (`IF NOT EXISTS`).
    """
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trades_user_op "
        "ON trades(user_id, operation_number)"
    )


def _migration_014_realised_pnl_and_open_qty(conn: sqlite3.Connection) -> None:
    """Introduce true-realised-P&L tracking with FIFO matching.

    Two new columns on `trades` (both pure-additive — old rows keep working,
    legacy `pnl_usdt` is left untouched and continues to mean "portfolio
    drift since last trade"):

      • realised_pnl_usdt REAL  — the realised gain/loss attributable to
        THIS trade. Always 0 for BUY and HOLD (a BUY opens a lot, no P&L
        is realised until the matching SELL closes it). For SELL rows it
        is the FIFO-matched (sell_price − lot_buy_price) × matched_qty
        summed across all consumed lots (see compute_realised_pnl()).

      • open_qty REAL  — remaining BTC qty from THIS BUY row that has not
        yet been consumed by a SELL. For SELL/HOLD rows = 0. Each new SELL
        decrements `open_qty` on the oldest BUY rows (FIFO) until the
        sell quantity is exhausted.

    Backfill for existing rows:
      • realised_pnl_usdt → DEFAULT 0 covers every existing row.
      • open_qty → for existing executed BUY rows, set to (btc_after −
        btc_before). Since there are zero SELL rows in any user's history
        at the time this migration is written, no FIFO consumption needs
        to be replayed. Verified via:
          SELECT COUNT(*) FROM trades WHERE action='SELL' AND execution_status='executed';
        → 0 rows on the live DB at migration-write time.
    """
    conn.executescript("""
        ALTER TABLE trades ADD COLUMN realised_pnl_usdt REAL DEFAULT 0;
        ALTER TABLE trades ADD COLUMN open_qty REAL DEFAULT 0;

        UPDATE trades
           SET open_qty = COALESCE(btc_after, 0) - COALESCE(btc_before, 0)
         WHERE action = 'BUY'
           AND execution_status = 'executed'
           AND COALESCE(btc_after, 0) - COALESCE(btc_before, 0) > 0;
    """)


def _migration_015_meta_runs_reasoning_backfill(conn: sqlite3.Connection) -> None:
    """Replace legacy `meta_runs.reasoning` rows that reference the removed
    10-trade gate.

    Old rows were written by a path that has since been removed (the gate
    that held weights at zero until 10 trades were executed). The text
    "Insufficient trades (5 < 10). Using equal weights." still rendered raw
    on the Meta page, telling users about a rule that no longer applies.

    Idempotent: rewrites only rows whose `reasoning` LIKE '%Insufficient
    trades%< 10%' (any prior count, e.g. "(5 < 10)" or "(0 < 10)"). Rich
    LLM-era reasoning and current generic strings are untouched.
    """
    conn.execute(
        "UPDATE meta_runs "
        "SET reasoning = 'Legacy: pre-removal of 10-trade gate.' "
        "WHERE reasoning LIKE '%Insufficient trades%< 10%'"
    )


_MIGRATIONS: list[tuple[str, callable]] = [
    ("2026_04_30_01_users_constraints",  _migration_001_users_constraints),
    ("2026_04_30_02_trades_with_fk",     _migration_002_trades_with_fk),
    ("2026_04_30_03_meta_runs_with_fk",  _migration_003_meta_runs_with_fk),
    ("2026_04_30_04_meta_reviews_with_fk", _migration_004_meta_reviews_with_fk),
    ("2026_04_30_05_audit_log",          _migration_005_audit_log),
    ("2026_05_01_06_users_drop_dead_columns", _migration_006_users_drop_dead_columns),
    ("2026_05_01_07_trades_id_pk",       _migration_007_trades_id_pk),
    ("2026_05_01_08_trades_explainability", _migration_008_trades_explainability),
    ("2026_05_02_10_backtest_runs",         _migration_010_backtest_runs),
    ("2026_05_02_11_backtest_trades",       _migration_011_backtest_trades),
    ("2026_05_02_12_backtest_metrics",      _migration_012_backtest_metrics),
    ("2026_05_02_13_trades_user_op_index",  _migration_013_trades_user_op_index),
    ("2026_05_02_14_realised_pnl_and_open_qty", _migration_014_realised_pnl_and_open_qty),
    ("2026_05_10_15_meta_runs_reasoning_backfill", _migration_015_meta_runs_reasoning_backfill),
]


def init_db() -> None:
    """Public entry-point: ensure the schema is in place at app startup."""
    conn = _get_conn()
    conn.close()


# ── Explainability + reproducibility helpers ────────────────────────────────
#
# Every saved trade carries five additive fields (see migration 008) that
# make the decision both readable and replayable:
#
#   explanation_text / explanation_json — what a human sees on the page
#   agent_snapshot_json                 — exact agent IO at decision time
#   meta_snapshot_json                  — weights/thresholds/run_id used
#   decision_context_json               — manager inputs/outputs + sizing
#
# All builders are pure functions over the trading-graph `state` dict — no
# extra LLM calls, no I/O, no dependency on the wider app. The output is
# deterministic given the same `state`, which is what makes a stored
# explanation reproducible from raw fields if anything ever needs replay.

_AGENTS_FOR_EXPLANATION: tuple[tuple[str, str, str, str], ...] = (
    # (state-key prefix, label,    bullish-tone, bearish-tone)
    ("market",   "Market",    "Bullish",  "Bearish"),
    ("news",     "News",      "Positive", "Negative"),
    ("economic", "Economy",   "Bullish",  "Bearish"),
    ("onchain",  "On-chain",  "Bullish",  "Bearish"),
)


def _confidence_qualifier(conf: float | None) -> str:
    """Bucket a [0, 1] confidence into a human-readable strength prefix.

    Why bucket: per the product spec, raw "85%" numbers are noise; readers
    want a sense of conviction. Three buckets keep prose terse without
    losing the strong/weak distinction the manager itself uses to size."""
    try:
        c = float(conf)
    except (TypeError, ValueError):
        return ""
    if c >= 0.80:
        return "Strong "
    if c < 0.60:
        return "Mildly "
    return ""


def _truncate_driver(text: str, limit: int = 90) -> str:
    """Cap a single-line driver phrase so the bullet stays scannable."""
    text = (text or "").strip().rstrip(".")
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _build_explanation(state: dict) -> dict:
    """Compose the human-readable explanation for a trade.

    Returns a dict with `summary` (1–2 sentences) and `bullets` (one entry
    per agent). Pure function over `state`: no LLM call, no I/O. Reading
    `agent_reasons[0]` for the driver line trusts the agent to put its
    most-load-bearing reason first, which is the convention enforced by
    the per-agent system prompts.
    """
    bullets: list[dict] = []
    bullish = bearish = 0

    for prefix, label, bull_tone, bear_tone in _AGENTS_FOR_EXPLANATION:
        signal     = state.get(f"{prefix}_signal")
        confidence = state.get(f"{prefix}_confidence")
        reasons    = state.get(f"{prefix}_reasons") or []

        if not signal:
            bullets.append({
                "agent":      prefix,
                "label":      label,
                "tone":       "Unavailable",
                "confidence": None,
                "driver":     "Data unavailable for this run",
            })
            continue

        sig = str(signal).lower()
        if sig == "bullish":
            tone_word = bull_tone
            bullish  += 1
        elif sig == "bearish":
            tone_word = bear_tone
            bearish  += 1
        else:
            # Some agents may emit "neutral" or empty — treat as no contribution.
            tone_word = signal.title() if signal else "Neutral"

        tone   = (_confidence_qualifier(confidence) + tone_word).strip()
        driver = _truncate_driver(reasons[0] if reasons else f"{tone_word.lower()} signal")

        bullets.append({
            "agent":      prefix,
            "label":      label,
            "tone":       tone,
            "confidence": confidence,
            "driver":     driver,
        })

    action        = (state.get("action") or "HOLD").upper()
    action_reason = state.get("action_reason") or ""
    active        = bullish + bearish

    if action == "BUY" and active:
        summary = f"BTC signals lean bullish ({bullish} of {active} agents) → BUY."
    elif action == "SELL" and active:
        summary = f"BTC signals lean bearish ({bearish} of {active} agents) → SELL."
    elif action_reason:
        summary = f"{action_reason} → HOLD."
    else:
        summary = f"Mixed or low-conviction signals ({bullish} bullish, {bearish} bearish) → HOLD."

    return {"summary": summary, "bullets": bullets, "action": action}


def _format_explanation_text(explanation: dict) -> str:
    """Render the structured explanation as a single readable string the
    UI can show verbatim. Mirrors the spec's example layout."""
    lines = [f"Summary: {explanation['summary']}"]
    for b in explanation["bullets"]:
        lines.append(f"- {b['label']}: {b['tone']} — {b['driver']}")
    return "\n".join(lines)


def _build_agent_snapshot(state: dict, weights: dict) -> dict:
    """Capture each agent's IO + its computed impact at decision time.

    `impact` = direction (+1 / −1 / 0) × confidence × weight. This is the
    quantity the trading manager actually compares; including it here
    means a saved trade can be replayed without recomputing combine logic.

    `model_version` is read from the agent's trace meta (set by
    `call_claude_with_meta` from the SDK response, so it reflects the exact
    model id Anthropic served — including any pinned date suffix). When the
    LLM call failed before round-trip, the trace meta is empty and the
    field is None."""
    snapshot: dict = {}
    for prefix, _label, _bull, _bear in _AGENTS_FOR_EXPLANATION:
        sig    = state.get(f"{prefix}_signal")
        conf   = state.get(f"{prefix}_confidence")
        reasons = state.get(f"{prefix}_reasons") or []
        weight = weights.get(prefix)

        trace      = state.get(f"{prefix}_trace") or {}
        trace_meta = trace.get("meta") or {}
        model_ver  = trace_meta.get("model")

        if sig is None:
            direction = 0
            impact    = None
        else:
            sig_l = str(sig).lower()
            direction = 1 if sig_l == "bullish" else (-1 if sig_l == "bearish" else 0)
            try:
                impact = round(direction * float(conf or 0) * float(weight or 0), 4)
            except (TypeError, ValueError):
                impact = None

        snapshot[prefix] = {
            "signal":        sig,
            "confidence":    conf,
            "reasons":       list(reasons),
            "weight":        weight,
            "direction":     direction,
            "impact":        impact,
            "model_version": model_ver,
        }
    return snapshot


def _build_meta_snapshot(state: dict, weights: dict, prev_weights: dict,
                         meta_run_id: int | None) -> dict:
    """Snapshot the meta-manager state that fed this trade — enough to
    replay why the agents had the influence they did.

    `models` records the LLM tier configuration that was active when this
    trade was decided. The Meta-Manager itself is pure math (no LLM), but
    we still pin `agent_model` so a stored row reveals which model produced
    its signals, and `meta_review_model` so the corresponding 10-op review
    can be tied back to the model that wrote it.
    """
    from config import AGENT_MODEL, META_MODEL  # late import to avoid cycle
    meta_report = state.get("meta_report") or {}
    return {
        "meta_run_id":      meta_run_id,
        "weights":          dict(weights or {}),
        "previous_weights": dict(prev_weights or {}),
        "weight_changes":   list(meta_report.get("weight_changes") or []),
        "lookback_days":    meta_report.get("lookback_days"),
        "trades_in_window": meta_report.get("trades_in_window"),
        "thresholds": {
            "buy":      state.get("buy_threshold"),
            "sell":     state.get("sell_threshold"),
            "conflict": state.get("conflict_threshold"),
        },
        "reasoning":        meta_report.get("reasoning"),
        "models": {
            "agent_model":       AGENT_MODEL,
            "meta_review_model": META_MODEL,
        },
    }


def _build_decision_context(state: dict, btc_price: float,
                            wallet_before: dict, wallet_after: dict,
                            position_size: dict, action: str,
                            execution_status: str) -> dict:
    """Snapshot the manager-side inputs/outputs that drove this decision.

    Captured so a future audit can answer "why did the gate fire?" or
    "what wallet state did position-sizing see?" without rebuilding state.

    Risk-rule values fall back to the live `config` constants when the
    pipeline state doesn't carry them explicitly — that way the saved row
    always records the policy that was in effect at decision time, even
    when the manager didn't propagate them through `state`."""
    from config import (  # late import to avoid module-load cycle
        DRAWDOWN_LIMIT_USDT, STOP_LOSS_PCT,
        MIN_ACTIVE_AGENTS, ACT_CONFIDENCE, CONFLICT_THRESHOLD,
    )
    details = state.get("execution_details") or {}
    return {
        "action":           action,
        "action_reason":    state.get("action_reason") or "",
        "combined_score":   state.get("combined_score"),
        "execution_status": execution_status,
        "execution":        {
            "order_id": details.get("order_id"),
            "amount":   details.get("amount"),
            "error":    details.get("error"),
        },
        "btc_price_at_decision": btc_price,
        "wallet_before":  dict(wallet_before or {}),
        "wallet_after":   dict(wallet_after or {}),
        "position_size":  dict(position_size or {}),
        "position_size_reasoning": state.get("position_size_reasoning") or "",
        "volatility_regime":      state.get("market_volatility_regime") or "",
        "gates": {
            "drawdown_limit_usdt": state.get("drawdown_limit_usdt", DRAWDOWN_LIMIT_USDT),
            "stop_loss_pct":       state.get("stop_loss_pct",       STOP_LOSS_PCT),
            "min_active_agents":   state.get("min_active_agents",   MIN_ACTIVE_AGENTS),
            "act_confidence":      state.get("act_confidence",      ACT_CONFIDENCE),
            "conflict_threshold":  state.get("conflict_threshold",  CONFLICT_THRESHOLD),
        },
    }


def _to_json(value) -> str:
    """JSON-encode a snapshot dict tolerantly. `default=str` covers stray
    datetimes / Decimals / numpy scalars without crashing the save path."""
    return json.dumps(value, default=str, ensure_ascii=False)


# ── Realised P&L: FIFO matching ──────────────────────────────────────────────

def compute_realised_pnl(
    user_id: int,
    sell_btc_qty: float,
    sell_price: float,
    conn: sqlite3.Connection,
) -> float:
    """
    Match a SELL against open BUY lots oldest-first (FIFO) and return the
    realised gain/loss in USDT. Mutates the matched BUY rows' `open_qty`
    in-place inside the caller's transaction.

    Returns:
        realised_pnl_usdt — sum of (sell_price - buy_price) * matched_qty
        across every consumed lot. Positive = profit, negative = loss.

    Pre-conditions:
        • `sell_btc_qty` > 0 (a real SELL with non-zero size).
        • `sell_price` > 0 (BTC price the SELL went through at).
        • Caller holds an open transaction on `conn` (we INSERT/UPDATE
          inside it; the outer `save_trade` commits or rolls back as one).

    Behaviour:
        • Walks open lots ASC by ts_utc (oldest first).
        • If the user is over-selling (sell_qty > sum of open_qty across
          lots), we consume everything available and stop. The remainder
          is silently dropped — the trade's realised P&L only covers
          what was actually backed by a prior BUY. This matches what
          Binance reports: you can't sell BTC you don't have.
        • Numerical guard: lots with open_qty <= 1e-12 are treated as
          empty and skipped.

    The caller is `save_trade` for action='SELL' — see there for how
    `realised_pnl_usdt` is then written onto the new SELL row.
    """
    if sell_btc_qty <= 0 or sell_price <= 0:
        return 0.0

    # Pull all BUY rows still holding open quantity, oldest first.
    rows = conn.execute(
        "SELECT id, btc_price, open_qty FROM trades "
        "WHERE user_id = ? AND action = 'BUY' "
        "AND execution_status = 'executed' "
        "AND open_qty > 1e-12 "
        "ORDER BY ts_utc ASC, id ASC",
        (user_id,),
    ).fetchall()

    realised = 0.0
    remaining = float(sell_btc_qty)

    for row in rows:
        if remaining <= 1e-12:
            break
        lot_id    = row["id"]
        lot_price = float(row["btc_price"] or 0.0)
        lot_qty   = float(row["open_qty"]  or 0.0)
        if lot_qty <= 1e-12 or lot_price <= 0:
            continue

        consumed       = lot_qty if lot_qty <= remaining else remaining
        new_open       = lot_qty - consumed
        realised      += (float(sell_price) - lot_price) * consumed
        remaining     -= consumed

        # Decrement this lot's open_qty so the same BTC isn't matched twice
        # by a later SELL. Stays inside the caller's transaction.
        conn.execute(
            "UPDATE trades SET open_qty = ? WHERE id = ?",
            (round(new_open, 12), lot_id),
        )

    return round(realised, 2)


# ── Layer 2: open-position reconciliation ───────────────────────────────────
#
# Cross-checks the DB's idea of how much BTC the user holds (SUM of unconsumed
# `open_qty` across executed BUY rows) against Binance's live free balance.
# Read-only: never mutates rows. The caller decides what to do with a
# divergent result (log it, surface a banner, block SELLs, etc.).
#
# Tolerance is intentionally tighter than the write-time tolerance
# (1e-6 BTC at write time vs 1e-7 here) because at runtime we're comparing
# a sum of fully-rounded recorded values, not a single trade's noisy
# real-time reading. If the sum drifts even 100 sats from Binance, that's
# a signal that something has changed since the last recorded trade.

RECONCILE_TOLERANCE_BTC = 1e-7   # 10 sats — anything beyond this is real drift


def reconcile_open_qty(user_id: int, live_btc: float) -> dict | None:
    """
    Compare the user's recorded open BTC (SUM of `open_qty` across executed
    BUY rows) against the live Binance balance.

    Returns:
        None if within RECONCILE_TOLERANCE_BTC (everything's fine)
        dict {sum_open_qty, live_btc, diff_btc, tolerance_btc} otherwise

    Read-only — never mutates the trades table. Callers (the `/api/wallet`
    response, the SELL gate, the optional `/api/reconcile/btc` endpoint)
    decide how to react to a divergence.
    """
    if not user_id:
        return None

    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(open_qty), 0.0) AS sum_open "
            "  FROM trades "
            " WHERE user_id = ? "
            "   AND action = 'BUY' "
            "   AND execution_status = 'executed'",
            (user_id,),
        ).fetchone()
    finally:
        conn.close()

    sum_open = float(row["sum_open"] or 0.0)
    try:
        live = float(live_btc or 0.0)
    except (TypeError, ValueError):
        live = 0.0

    diff = sum_open - live
    if abs(diff) <= RECONCILE_TOLERANCE_BTC:
        return None

    return {
        "sum_open_qty":  round(sum_open, 8),
        "live_btc":      round(live,     8),
        "diff_btc":      round(diff,     8),
        "tolerance_btc": RECONCILE_TOLERANCE_BTC,
    }


def reconcile_collapse_excess_open_qty(user_id: int, live_btc: float) -> dict:
    """
    Operator-controlled fix: when DB SUM(open_qty) > Binance live BTC, walk
    the user's executed BUY rows newest-first and zero out `open_qty` until
    the difference is below RECONCILE_TOLERANCE_BTC. Affected rows get
    `execution_status = 'reconciliation_pending'` so they're auditable and
    excluded from FIFO / open positions.

    Direction is intentionally one-way:
      • DB > Binance → collapse newest lots (most likely to be the
        phantom — the older rows already reconciled cleanly).
      • DB < Binance → no-op + return a flag. Means Binance grew the
        balance some other way (deposit, manual buy, testnet reset),
        which is NOT a phantom-lot problem and shouldn't be fixed by
        this helper.

    Returns:
        {applied, rows_changed, before, after, reason}

    Mutates the trades table inside its own transaction. Caller must have
    already authorised the operation (typed-RECONCILE confirmation, etc.).
    """
    if not user_id:
        return {"applied": False, "rows_changed": 0, "reason": "missing user_id"}

    conn = _get_conn()
    changed_ids: list[int] = []
    try:
        conn.execute("BEGIN IMMEDIATE")

        # Recompute sum inside the transaction — avoids racing with a
        # concurrent save_trade that might have just written a new row.
        sum_row = conn.execute(
            "SELECT COALESCE(SUM(open_qty), 0.0) AS sum_open "
            "  FROM trades WHERE user_id = ? AND action = 'BUY' "
            "  AND execution_status = 'executed'",
            (user_id,),
        ).fetchone()
        sum_open = float(sum_row["sum_open"] or 0.0)
        live     = float(live_btc or 0.0)
        diff     = sum_open - live

        if diff <= RECONCILE_TOLERANCE_BTC:
            # Nothing to collapse — either already in sync, or the DB
            # actually has LESS BTC than Binance (handled by the caller).
            conn.commit()
            return {
                "applied":      False,
                "rows_changed": 0,
                "before":       round(sum_open, 8),
                "after":        round(sum_open, 8),
                "reason":       "no excess to collapse" if diff < -RECONCILE_TOLERANCE_BTC
                                else "already reconciled",
            }

        # Collapse newest first: the most recent rows are the ones most
        # likely to have been reverted by Binance after the fact.
        rows = conn.execute(
            "SELECT id, open_qty FROM trades "
            " WHERE user_id = ? AND action = 'BUY' "
            "   AND execution_status = 'executed' "
            "   AND open_qty > 1e-12 "
            " ORDER BY ts_utc DESC, id DESC",
            (user_id,),
        ).fetchall()

        excess = diff
        for r in rows:
            if excess <= RECONCILE_TOLERANCE_BTC:
                break
            lot_id  = r["id"]
            lot_qty = float(r["open_qty"] or 0.0)
            if lot_qty <= 1e-12:
                continue

            # If this lot is bigger than the remaining excess, zero just
            # this lot anyway — partial-collapse would leave the row in
            # `executed` status while only some of its qty is phantom,
            # which is harder to audit. Whole-lot collapse is cleaner for
            # a POC; can be refined later if real partial reverts happen.
            conn.execute(
                "UPDATE trades "
                "   SET open_qty = 0, "
                "       execution_status = 'reconciliation_pending' "
                " WHERE id = ?",
                (lot_id,),
            )
            changed_ids.append(lot_id)
            excess -= lot_qty

        # Recompute after applying.
        new_sum_row = conn.execute(
            "SELECT COALESCE(SUM(open_qty), 0.0) AS sum_open "
            "  FROM trades WHERE user_id = ? AND action = 'BUY' "
            "  AND execution_status = 'executed'",
            (user_id,),
        ).fetchone()
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    new_sum = float(new_sum_row["sum_open"] or 0.0)
    logger.warning(
        "reconcile_collapse_excess_open_qty: user=%s collapsed %d row(s) "
        "(ids=%s); SUM(open_qty) %.8f → %.8f; live=%.8f",
        user_id, len(changed_ids), changed_ids, sum_open, new_sum, live_btc,
    )

    return {
        "applied":      True,
        "rows_changed": len(changed_ids),
        "row_ids":      changed_ids,
        "before":       round(sum_open, 8),
        "after":        round(new_sum,  8),
        "live_btc":     round(float(live_btc or 0.0), 8),
        "reason":       "collapsed newest open lots until DB matched Binance",
    }


# ── Public API ───────────────────────────────────────────────────────────────

def save_trade(state: dict, user_id: int) -> None:
    """
    Save a trading result to the database (scoped to the given user).

    Each call inserts a NEW row — multiple runs in the same day are kept as
    distinct rows (e.g. the 09:30 and 15:30 slots both appear in history).
    Per-row P&L is computed against the *immediately preceding* trade by
    `ts_utc`, so same-day slots show their incremental contribution.
    """
    if not user_id:
        raise ValueError("save_trade requires a user_id")
    now_utc = datetime.now(timezone.utc)
    today   = now_utc.strftime("%Y-%m-%d")
    ts_utc  = now_utc.strftime("%Y-%m-%d %H:%M:%S")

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
            "WHERE user_id = ? ORDER BY ts_utc ASC LIMIT 1",
            (user_id,),
        ).fetchone()
        initial_capital = init_row["portfolio_before"] if init_row else portfolio_before

        # Previous trade = most-recent row strictly before this one. With
        # multi-run days this picks up an earlier slot from today rather
        # than yesterday, so per-row P&L stays accurate.
        prev_row = conn.execute(
            "SELECT portfolio_after FROM trades "
            "WHERE user_id = ? ORDER BY ts_utc DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        prev_portfolio = prev_row["portfolio_after"] if prev_row else initial_capital

        pnl_usdt  = round(portfolio_after - prev_portfolio, 2)
        cumul_pnl = round(portfolio_after - initial_capital, 2)

        # ── Realised P&L (migration 014). FIFO matches a SELL against the
        # user's prior open BUY lots; BUY/HOLD always realise 0. open_qty
        # carries the unconsumed BTC from THIS row forward (BUY = qty
        # bought, SELL = 0, HOLD = 0).
        #
        # Layer 1 safeguard — write-time reconciliation: a BUY's open_qty
        # used to come straight from `btc_after - btc_before` (the live
        # Binance balance delta). That trusts get_balances() to be the
        # truth, but Binance can later REVERT a fill (testnet quirk) —
        # which already bit us once on row #7 (a real order_id with a
        # real balance bump that disappeared minutes later, leaving a
        # phantom 0.01075 BTC in open_qty). To catch this at write time,
        # we cross-check the balance delta against Binance's own
        # authoritative `fills` array. If they disagree beyond rounding
        # tolerance, the row is marked `reconciliation_pending` with
        # open_qty=0 so it cannot enter FIFO or any open-position calc.
        WRITE_TIME_TOLERANCE_BTC = 1e-6   # 100 sats — wider than Binance step
        action_now = (state.get("action") or "").upper()
        status_now = (state.get("execution_status") or "").lower()
        realised_pnl_usdt = 0.0
        open_qty_now      = 0.0
        if status_now == "executed":
            if action_now == "BUY":
                btc_bought_delta = max(0.0, float(btc_after) - float(btc_before))

                # Cross-check #1: the order's `fills` array. Each fill carries
                # qty + commission (in BTC by default on Binance spot). The
                # net qty actually credited to the user = sum(qty) − sum(fee).
                fills = details.get("fills") or []
                qty_filled = 0.0
                fee_btc    = 0.0
                for f in fills:
                    try:
                        qty_filled += float(f.get("qty", 0) or 0)
                    except (TypeError, ValueError):
                        pass
                    try:
                        if str(f.get("commissionAsset", "")).upper() == "BTC":
                            fee_btc += float(f.get("commission", 0) or 0)
                    except (TypeError, ValueError):
                        pass
                qty_net_fees = max(0.0, qty_filled - fee_btc)

                # Only enforce the check when fills data is available. Old
                # rows / non-Binance test paths that don't carry fills fall
                # through to the legacy "trust the delta" behaviour.
                if qty_filled > 0 and abs(btc_bought_delta - qty_net_fees) > WRITE_TIME_TOLERANCE_BTC:
                    logger.warning(
                        "save_trade: balance/fills mismatch for user=%s — "
                        "delta=%.10f qty_filled_net=%.10f diff=%.10f — "
                        "marking reconciliation_pending so this lot is "
                        "excluded from FIFO and open positions.",
                        user_id, btc_bought_delta, qty_net_fees,
                        abs(btc_bought_delta - qty_net_fees),
                    )
                    status_now   = "reconciliation_pending"
                    open_qty_now = 0.0
                else:
                    open_qty_now = round(btc_bought_delta, 12)
            elif action_now == "SELL":
                btc_sold = max(0.0, float(btc_before) - float(btc_after))
                if btc_sold > 0 and btc_price > 0:
                    realised_pnl_usdt = compute_realised_pnl(
                        user_id, btc_sold, btc_price, conn,
                    )

        row_op = conn.execute(
            "SELECT COALESCE(MAX(operation_number), 0) AS max_op FROM trades WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        op_number = row_op["max_op"] + 1

        # Peek the pending meta_run for this user so the meta snapshot can
        # reference its id. The post-insert linkage block below reuses the
        # same value (still consistent because we're inside BEGIN IMMEDIATE).
        meta_row = conn.execute(
            "SELECT id FROM meta_runs WHERE user_id = ? AND applied_to_trade IS NULL "
            "ORDER BY id DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        pending_meta_run_id = meta_row["id"] if meta_row else None

        # Compose explainability + reproducibility payloads (additive — see
        # migration 008). Pure functions over the data already in scope.
        explanation_obj  = _build_explanation(state)
        agent_snapshot   = _build_agent_snapshot(state, weights)
        meta_snapshot    = _build_meta_snapshot(
            state, weights, prev_weights, pending_meta_run_id
        )
        decision_context = _build_decision_context(
            state, btc_price,
            wallet_before={"USDT": usdt_before, "BTC": btc_before},
            wallet_after={"USDT": usdt_after,  "BTC": btc_after},
            position_size=pos_size,
            action=(state.get("action") or ""),
            execution_status=(state.get("execution_status") or ""),
        )

        record = {
            "user_id":              user_id,
            "date":                 today,
            "ts_utc":               ts_utc,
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
            # `status_now` may have been overridden to 'reconciliation_pending'
            # by the Layer 1 write-time safeguard above (balance/fills
            # mismatch). Use the local var so the override actually persists.
            "execution_status":        status_now or state.get("execution_status") or "",
            # Non-executed trades have no Binance order_id — store NULL rather
            # than an empty string so "no order" and "order id was empty" are
            # not confused. Frontend uses `res.order_id || '--'` so both forms
            # render identically.
            "order_id":                (str(details["order_id"])
                                        if details.get("order_id") not in (None, "")
                                        else None),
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
            # ── Explainability + reproducibility (migration 008)
            "explanation_text":        _format_explanation_text(explanation_obj),
            "explanation_json":        _to_json(explanation_obj),
            "agent_snapshot_json":     _to_json(agent_snapshot),
            "meta_snapshot_json":      _to_json(meta_snapshot),
            "decision_context_json":   _to_json(decision_context),
            # ── True realised P&L tracking (migration 014). FIFO matched
            #    above; BUY rows carry their unconsumed open_qty forward.
            "realised_pnl_usdt":       round(realised_pnl_usdt, 2),
            "open_qty":                round(open_qty_now, 12),
        }

        placeholders = ", ".join(["?"] * len(_COLUMNS))
        col_names    = ", ".join(_COLUMNS)
        values       = [record.get(c) for c in _COLUMNS]
        cur = conn.execute(
            f"INSERT INTO trades ({col_names}) VALUES ({placeholders})",
            values,
        )
        new_trade_id = cur.lastrowid

        # Mark the user's latest pending meta_run as picked up by THIS trade
        # row — same connection so it can't end up half-applied. Reuses the
        # `pending_meta_run_id` peeked above; no second SELECT needed.
        if pending_meta_run_id is not None:
            conn.execute(
                "UPDATE meta_runs SET applied_to_trade = ? WHERE id = ?",
                (today, pending_meta_run_id),
            )
            conn.execute(
                "UPDATE trades SET meta_run_id = ? WHERE id = ?",
                (pending_meta_run_id, new_trade_id),
            )

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    logger.info(
        "save_trade: user=%s date=%s op#%s action=%s status=%s pnl=%+,.2f cumul=%+,.2f",
        user_id, today, op_number,
        record["action"], record["execution_status"], pnl_usdt, cumul_pnl,
    )

    # Periodic review is triggered out-of-band by the API layer (see
    # api.py _maybe_run_periodic_review) — we used to call trigger_meta_review
    # here synchronously, which blocked the trade response on a slow LLM call.


def load_history(user_id: int, limit: int | None = None) -> list[dict]:
    """Return trade rows for the given user, ordered chronologically (oldest
    first). Uses ts_utc so multiple slots in the same day appear in slot
    order rather than sharing a single date-level position.

    `limit`, when provided, caps the result at the *most recent* `limit`
    rows but still returns them in ASC order — callers see the latest N
    trades as if the user only had that many. Defaults to unlimited so
    existing callers (UI history, performance metrics) keep working.

    The graph nodes (meta scoring, manager preview, risk gate) only need a
    recent window — passing `limit=200` keeps the read bounded as the
    trades table grows. 200 covers ~30 lookback days at 6 slots/day.
    """
    if not user_id:
        raise ValueError("load_history requires a user_id")
    conn = _get_conn()
    try:
        if limit is None:
            rows = conn.execute(
                "SELECT * FROM trades WHERE user_id = ? ORDER BY ts_utc ASC, id ASC",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        # Pull the newest `limit` rows then flip them back to ASC so callers
        # don't have to know the query trick.
        rows = conn.execute(
            "SELECT * FROM trades WHERE user_id = ? "
            "ORDER BY ts_utc DESC, id DESC LIMIT ?",
            (user_id, int(limit)),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]
    finally:
        conn.close()


# ── Equity series — execution-driven invariant ──────────────────────────────
#
# A HOLD never moves money, so trusting `portfolio_after` on every row makes
# any bad reading from `get_balances` (testnet routinely returns transient or
# stale balances) a permanent spike in the chart. The fix is structural: the
# series only changes on real fills. Non-execution rows carry the prior value
# forward. This makes the entire class of bug impossible by construction and
# matches how equity curves are drawn in any standard backtester (Backtrader,
# vectorbt, QuantConnect — same logic).
#
# Output is a list of {t, bot_value, hodl_value} step points, with an explicit
# anchor at period_start so the bot/HODL lines start at the same value and
# the question "did the bot beat holding BTC in this window?" is apples-to-
# apples.

def _is_execution_row(r: dict) -> bool:
    """A row that actually moved the wallet — BUY/SELL with executed status.
    Stop-loss auto-fills count: they're real Binance fills against open lots
    even though no agent placed them. HOLDs never qualify regardless of
    status.

    The status set is inlined rather than referencing the module-level
    EXECUTED_STATUSES constant — that constant lives in an in-flight diff
    that is not part of this PR. The named-constant refactor lands once
    both PRs are in the tree.
    """
    return (
        (r.get("execution_status") or "") in ("executed", "executed_via_stoploss")
        and (r.get("action") or "").upper() in ("BUY", "SELL")
    )


def compute_equity_series(
    user_id: int,
    period_start: str | None = None,
    period_end:   str | None = None,
) -> list[dict]:
    """Equity step-series for the given user, period-scoped.

    Args:
        user_id:      user whose history to read.
        period_start: ISO date "YYYY-MM-DD" or None for "all". Inclusive.
        period_end:   ISO date "YYYY-MM-DD" or None for "no upper bound".
                      Inclusive.

    Returns a list of {t, bot_value, hodl_value} dicts. The first point is the
    anchor — bot and HODL share the same value there by construction. Each
    in-window row appends a point: bot_value steps on executions and carries
    forward otherwise; hodl_value scales the anchor by btc_price ratio.

    Returns [] if the user has no history at all.
    """
    rows = load_history(user_id)
    if not rows:
        return []

    # Partition by window. Compare YYYY-MM-DD strings, mirroring how the
    # dashboard's range filter works ([dashboard.html] _filterByRange).
    pre_window: list[dict] = []
    in_window: list[dict] = []
    for r in rows:
        date = (r.get("date") or "")[:10]
        if period_start and date < period_start:
            pre_window.append(r)
        elif period_end and date > period_end:
            continue
        else:
            in_window.append(r)

    # ── Bot anchor at period_start ─────────────────────────────────────────
    # Case 1: user has executions before the window — anchor at the last
    #   pre-window execution's portfolio_after. Honest to "where the bot
    #   stood when this window opened."
    # Case 2/3: no pre-window executions — anchor at the user's initial
    #   capital (very first row's portfolio_before). Matches the spec's
    #   acceptance test: 0-execution accounts are flat at starting balance.
    pre_executions = [r for r in pre_window if _is_execution_row(r)]
    if pre_executions:
        last_exec = pre_executions[-1]
        bot_anchor    = float(last_exec.get("portfolio_after") or 0.0)
        anchor_btc_px = float(last_exec.get("btc_price") or 0.0)
    else:
        first = rows[0]
        bot_anchor    = float(first.get("portfolio_before") or first.get("portfolio_after") or 0.0)
        anchor_btc_px = float(first.get("btc_price") or 0.0)

    # ── Anchor timestamp ───────────────────────────────────────────────────
    # When period_start is set, plant the anchor exactly there so the line
    # opens at the user's chosen window edge. Without period_start, fall
    # back to the first row's timestamp (period=all case).
    if period_start:
        anchor_t = period_start
    else:
        anchor_t = (rows[0].get("ts_utc") or rows[0].get("date") or "")

    series: list[dict] = [{
        "t":          anchor_t,
        "bot_value":  round(bot_anchor, 2),
        "hodl_value": round(bot_anchor, 2),
    }]

    # ── Walk the window ────────────────────────────────────────────────────
    bot_running = bot_anchor
    for r in in_window:
        if _is_execution_row(r):
            v = r.get("portfolio_after")
            if v is not None:
                bot_running = float(v)
        # else: HOLD / errored / skipped — equity carries forward unchanged.

        # HODL line: scale the anchor by today's BTC vs. anchor BTC. If we
        # don't have an anchor BTC price (very first row had no btc_price),
        # the HODL line stays flat at the anchor — degenerate but honest.
        btc_px = float(r.get("btc_price") or 0.0)
        if anchor_btc_px > 0 and btc_px > 0:
            hodl_value = round(bot_anchor * (btc_px / anchor_btc_px), 2)
        else:
            hodl_value = round(bot_anchor, 2)

        series.append({
            "t":          r.get("ts_utc") or r.get("date") or "",
            "bot_value":  round(bot_running, 2),
            "hodl_value": hodl_value,
        })

    return series


def needs_meta_review(user_id: int) -> bool:
    """True when this user has at least one trade AND ≥7 days have elapsed
    since their most recent meta review (or they have none yet). Used by the
    API layer to decide whether to fire `trigger_meta_review` in the
    background — aligned with Meta-Manager's rolling 7-day retune cadence."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn = _get_conn()
    try:
        op_row = conn.execute(
            "SELECT COALESCE(MAX(operation_number), 0) AS n FROM trades WHERE user_id = ?",
            (user_id,),
        ).fetchone()
        if not op_row or not op_row["n"]:
            return False
        # Don't double-fire on the same day even if we technically rolled
        # past the 7-day mark a few hours ago.
        already_today = conn.execute(
            "SELECT 1 FROM meta_reviews WHERE user_id = ? "
            "AND substr(review_date, 1, 10) = ? LIMIT 1",
            (user_id, today),
        ).fetchone()
        if already_today:
            return False
        last = conn.execute(
            "SELECT review_date FROM meta_reviews WHERE user_id = ? "
            "ORDER BY review_date DESC LIMIT 1",
            (user_id,),
        ).fetchone()
        if not last:
            return True
        try:
            last_dt = datetime.fromisoformat(str(last["review_date"]).replace("Z", "+00:00"))
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            return True
        elapsed_days = (datetime.now(timezone.utc).date() - last_dt.date()).days
        return elapsed_days >= 7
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
        logger.info("meta_review: no trades found in op range — skipping")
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
        from config import META_MODEL, call_claude
        # Reviews are 200-400 words → ~600-1200 tokens, with headroom for any
        # bullet-list expansion. 4096 max_tokens is safely above that.
        # Routed to META_MODEL (Opus) because this review is the only place
        # the system reasons across many trades at once — the multi-trade
        # synthesis is where the more capable tier earns its cost.
        review_text = call_claude(prompt, max_tokens=4096, model=META_MODEL)
        logger.info("meta_review: LLM call complete (model=%s) — saving to DB", META_MODEL)
    except Exception as e:
        review_text = f"LLM review failed: {e}"
        logger.exception("meta_review: LLM call failed")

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

    logger.info(
        "meta_review: saved ops %s-%s | WR %.0f%% | P&L $%,.2f",
        from_op, to_op, win_rate * 100, total_pnl,
    )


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
    are computed in the API layer from load_history().

    Source-safety: BTC and portfolio used to be read from the latest row's
    `btc_after` / `portfolio_after`, but if that row is `reconciliation_pending`
    (Layer-1 caught a phantom-BUY mismatch), those numbers are poisoned.
      • `last_btc`  is now SUM(open_qty) over executed BUY rows — the actual
        unconsumed BTC the FIFO accounting believes the user holds, which by
        construction excludes reconciliation_pending lots (they're zeroed).
      • `last_usdt`, `last_btc_price`, `last_portfolio` are restricted to the
        latest *executed* row so a reconciliation_pending tail can't poison
        the snapshot. The API layer derives `portfolio_now` from these safe
        components rather than trusting the historical `portfolio_after`.
    """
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
                          WHERE t.user_id = u.id
                            AND t.execution_status = 'executed'
                          ORDER BY t.ts_utc DESC LIMIT 1)                            AS last_portfolio,
                      (SELECT COALESCE(SUM(t.open_qty), 0.0) FROM trades t
                          WHERE t.user_id = u.id
                            AND t.action = 'BUY'
                            AND t.execution_status = 'executed')                     AS last_btc,
                      (SELECT t.usdt_after     FROM trades t
                          WHERE t.user_id = u.id
                            AND t.execution_status = 'executed'
                          ORDER BY t.ts_utc DESC LIMIT 1)                            AS last_usdt,
                      (SELECT t.btc_price      FROM trades t
                          WHERE t.user_id = u.id
                            AND t.execution_status = 'executed'
                          ORDER BY t.ts_utc DESC LIMIT 1)                            AS last_btc_price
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
    except Exception:
        logger.exception("audit_log: failed to append action=%r", action)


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


# ── Backtest persistence ─────────────────────────────────────────────────────
#
# Backtests live in their own three tables (`backtest_runs`, `backtest_trades`,
# `backtest_metrics`) so simulated data never collides with live `trades` /
# `meta_runs`. Every loader is scoped by `user_id` so one user can't read
# another user's runs — same isolation contract as `load_history`.

def save_backtest_run(
    user_id: int,
    config: dict,
    seed: int,
    start_date: str,
    end_date: str,
) -> int:
    """Insert a new `backtest_runs` row in `running` state and return its id.

    The caller fills in trades/metrics as the simulation runs and finishes
    by calling `complete_backtest_run` to flip status to `complete` (or
    `failed` with an error message)."""
    if not user_id:
        raise ValueError("save_backtest_run requires a user_id")
    conn = _get_conn()
    try:
        cur = conn.execute(
            """INSERT INTO backtest_runs
                 (user_id, status, config_json, seed, start_date, end_date)
               VALUES (?, 'running', ?, ?, ?, ?)""",
            (user_id, json.dumps(config), int(seed), start_date, end_date),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def complete_backtest_run(
    run_id: int,
    status: str = "complete",
    error: str | None = None,
) -> None:
    """Close out a backtest run — sets `completed_at` + `status` (+ `error`
    when failed). Idempotent: a second call just rewrites the same fields."""
    if status not in ("complete", "failed"):
        raise ValueError(f"invalid status: {status!r}")
    conn = _get_conn()
    try:
        conn.execute(
            """UPDATE backtest_runs
                  SET completed_at = datetime('now'),
                      status       = ?,
                      error        = ?
                WHERE id = ?""",
            (status, error, run_id),
        )
        conn.commit()
    finally:
        conn.close()


def bulk_save_backtest_trades(run_id: int, trades: list[dict]) -> None:
    """Batch-insert daily simulation rows. One row per simulated day (HOLD
    rows included) so the equity curve can be rebuilt without joining a
    separate prices table.

    Each `trades` entry must carry: ts_utc, action, btc_price, usdt_after,
    btc_after, portfolio_after. All other fields are optional."""
    if not trades:
        return
    rows = [
        (
            run_id,
            t["ts_utc"],
            t["action"],
            t.get("combined_score"),
            t["btc_price"],
            t.get("size_usdt"),
            t.get("btc_amount"),
            t["usdt_after"],
            t["btc_after"],
            t["portfolio_after"],
            t.get("pnl_usdt"),
            t.get("fee_usdt", 0.0),
            json.dumps(t["agent_signals"]) if t.get("agent_signals") else None,
            json.dumps(t["weights"])       if t.get("weights")       else None,
        )
        for t in trades
    ]
    conn = _get_conn()
    try:
        conn.executemany(
            """INSERT INTO backtest_trades
                 (run_id, ts_utc, action, combined_score, btc_price,
                  size_usdt, btc_amount, usdt_after, btc_after, portfolio_after,
                  pnl_usdt, fee_usdt, agent_signals_json, weights_json)
               VALUES (?,?,?,?,?, ?,?,?,?,?, ?,?,?,?)""",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def save_backtest_metrics(run_id: int, metrics: dict) -> None:
    """Persist the headline summary for a finished backtest. Required keys:
    total_return_usdt, total_return_pct, bh_return_usdt, bh_return_pct,
    max_drawdown_pct, num_trades, win_rate_pct, fees_paid_usdt."""
    conn = _get_conn()
    try:
        conn.execute(
            """INSERT OR REPLACE INTO backtest_metrics
                 (run_id, total_return_usdt, total_return_pct,
                  bh_return_usdt, bh_return_pct,
                  max_drawdown_pct, num_trades, win_rate_pct, fees_paid_usdt,
                  computed_at)
               VALUES (?,?,?, ?,?, ?,?,?,?, datetime('now'))""",
            (
                run_id,
                metrics["total_return_usdt"],  metrics["total_return_pct"],
                metrics["bh_return_usdt"],     metrics["bh_return_pct"],
                metrics["max_drawdown_pct"],   metrics["num_trades"],
                metrics["win_rate_pct"],       metrics["fees_paid_usdt"],
            ),
        )
        conn.commit()
    finally:
        conn.close()


def load_backtest_run(run_id: int, user_id: int) -> dict | None:
    """Return one run + its metrics, scoped to the owning user. Returns None
    if the run doesn't exist OR belongs to a different user (same shape as
    `get_user_by_id`'s "missing/forbidden = None" contract)."""
    if not user_id:
        return None
    conn = _get_conn()
    try:
        run = conn.execute(
            """SELECT * FROM backtest_runs
                WHERE id = ? AND user_id = ?""",
            (run_id, user_id),
        ).fetchone()
        if not run:
            return None
        out = dict(run)
        m = conn.execute(
            "SELECT * FROM backtest_metrics WHERE run_id = ?", (run_id,)
        ).fetchone()
        out["metrics"] = dict(m) if m else None
        return out
    finally:
        conn.close()


def list_backtest_runs(user_id: int, limit: int = 50) -> list[dict]:
    """Return the user's recent backtest runs (newest first), each joined
    with its metrics row when present. Used by the Backtest page sidebar."""
    if not user_id:
        return []
    conn = _get_conn()
    try:
        rows = conn.execute(
            """SELECT r.*,
                      m.total_return_pct, m.bh_return_pct,
                      m.max_drawdown_pct, m.num_trades, m.win_rate_pct
                 FROM backtest_runs r
            LEFT JOIN backtest_metrics m ON m.run_id = r.id
                WHERE r.user_id = ?
             ORDER BY r.started_at DESC, r.id DESC
                LIMIT ?""",
            (user_id, int(limit)),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def load_backtest_trades(
    run_id: int,
    user_id: int,
    limit: int | None = None,
) -> list[dict]:
    """Return all daily rows for a run, scoped to the owning user. The
    user-scope check is a JOIN to `backtest_runs` — if the run doesn't
    belong to the user, the query returns 0 rows (no separate "forbidden"
    branch needed)."""
    if not user_id:
        return []
    conn = _get_conn()
    try:
        sql = """SELECT t.* FROM backtest_trades t
                  JOIN backtest_runs r ON r.id = t.run_id
                 WHERE t.run_id = ? AND r.user_id = ?
              ORDER BY t.ts_utc ASC"""
        params: tuple = (run_id, user_id)
        if limit is not None:
            sql += " LIMIT ?"
            params = params + (int(limit),)
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


