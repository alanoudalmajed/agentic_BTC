# BTC Agentic Trading System

A multi-user Bitcoin trading system where four specialized LLM agents
analyze independent data sources, a Meta-Manager rebalances their
influence over time, and a Trading Manager applies safety gates before
executing a trade on Binance. The system runs on configurable schedules,
exposes a multi-page web UI, and persists every decision in SQLite.

---

## Architecture

```
                        ┌──────────────────┐
                        │   Data Sources   │
                        └────────┬─────────┘
                                 │
            ┌────────┬───────────┼───────────┬────────────┐
            ▼        ▼           ▼           ▼            ▼
       ┌────────┐┌────────┐┌────────────┐┌──────────────┐
       │ Binance││Crypto- ││  yfinance  ││  Glassnode / │
       │  REST  ││News API││ + FRED API ││ Coinglass    │
       └───┬────┘└───┬────┘└─────┬──────┘└──────┬───────┘
           ▼          ▼           ▼              ▼
      ┌────────┐ ┌────────┐ ┌──────────┐ ┌───────────┐
      │ Market │ │ News   │ │ Economic │ │  OnChain  │
      │ Agent  │ │ Agent  │ │  Agent   │ │  Agent    │
      └────┬───┘ └────┬───┘ └────┬─────┘ └─────┬─────┘
           │          │          │             │
           └──────────┴────┬─────┴─────────────┘
                           ▼
                  ┌───────────────────┐
                  │  Meta-Manager     │
                  │  (weights + risk  │
                  │  calibration)     │
                  └─────────┬─────────┘
                            ▼
                  ┌───────────────────┐
                  │ Trading Manager   │
                  │ • Risk gate       │
                  │ • Conflict gate   │
                  │ • Score → action  │
                  │ • Position sizing │
                  └─────────┬─────────┘
                            ▼
                  ┌───────────────────┐
                  │ Binance Spot      │
                  │ (testnet or live) │
                  └─────────┬─────────┘
                            ▼
                  ┌───────────────────┐
                  │   SQLite log      │
                  │  (trading.db)     │
                  └───────────────────┘
```

---

## Technology stack

| Component       | Technology                                            |
|-----------------|-------------------------------------------------------|
| Orchestration   | LangGraph (StateGraph)                                |
| LLM             | Anthropic Claude (`claude-opus-4-7`, see `config.py`) |
| Market data     | Binance REST (OHLCV + indicators)                     |
| News data       | CryptoNews API                                        |
| Macro data      | yfinance (equities/commodities) + FRED                |
| On-chain data   | Glassnode / Coinglass (see `data/onchain.py`)         |
| Trade execution | Binance Spot (testnet by default; opt-in live)        |
| Backend         | FastAPI + Server-Sent Events (SSE)                    |
| Frontend        | Jinja2 templates + Tailwind utility classes + vanilla JS |
| Charts          | lightweight-charts (in-page)                          |
| Auth            | JWT bearer + bcrypt + optional Google OAuth           |
| Persistence     | SQLite (`memory/trading.db`) with versioned migrations |
| Scheduler       | `schedule` library; runs inside the FastAPI process   |
| Language        | Python 3.11+                                          |

---

## Project layout

```
btc_agentic_project/
├── api.py                    # FastAPI app + all HTTP routes + scheduler/risk/meta loops
├── config.py                 # Anthropic client, model name, env-tunable risk knobs
├── main.py                   # CLI: run a single end-to-end pipeline
├── scheduler.py              # Standalone CLI scheduler (alternative to in-process loop)
├── backtest.py               # Heuristic backtester (no LLM)
├── setup_user.py             # CLI helper to bootstrap an admin user
│
├── auth/                     # JWT + bcrypt + Google OAuth
│   ├── auth_router.py        # /auth/register /auth/login /auth/me /auth/logout
│   ├── dependencies.py       # CurrentUser / AdminUser FastAPI deps
│   └── security.py           # Token signing, password hashing, secret validation
│
├── graph/                    # LangGraph pipeline
│   ├── state.py              # Shared TradingState TypedDict
│   ├── graph.py              # Wires nodes: data → agents → meta → manager
│   ├── agent_helpers.py      # LLM wrapper + JSON parsing
│   ├── market_node.py        # Market agent (technical analysis)
│   ├── news_node.py          # News agent (sentiment)
│   ├── economic_node.py      # Economic agent (macro)
│   ├── onchain_node.py       # OnChain agent (on-chain + derivatives)
│   ├── meta_manager_node.py  # Meta: rebalance weights, calibrate thresholds
│   ├── manager_node.py       # Trading manager: gates + execution
│   ├── risk_gate.py          # Drawdown / consecutive-loss gate
│   └── utils.py              # JSON-from-LLM helper
│
├── data/                     # Data fetchers (Binance, CryptoNews, FRED, on-chain)
├── wallet/                   # Binance signed REST + balance helpers
├── memory/
│   ├── trading_memory.py     # All DB I/O + versioned migrations
│   ├── trading.db            # SQLite (gitignored)
│   └── backups/              # Pre-migration / scheduled backups (gitignored)
├── notifications/            # Email notifications (post-trade)
├── scripts/                  # Operational one-offs (force_meta_run, backup_db)
├── docs/                     # Architecture diagram script + rendered PDF/PNG
│
├── templates/                # Jinja2 pages (multi-page UI)
│   ├── base.html             # Shared layout
│   ├── login.html            # /login
│   ├── main.html             # /          — Overview (price chart, onboarding, system health for admins)
│   ├── execute.html          # /execute   — SSE-streamed pipeline runner + confirm trade
│   ├── dashboard.html        # /dashboard — My Results (P&L, leaderboard, history table)
│   ├── meta.html             # /meta      — Meta Agent (weights, thresholds, run history)
│   ├── settings.html         # /settings  — Binance keys, risk, scheduler opt-in
│   ├── admin_users.html      # /admin/users — admin user management
│   └── partials/             # Nav + mobile drawer + footer
└── static/
    ├── css/app.css           # Small shared styles (most styling is in-template)
    └── js/app.js             # Auth helpers + nav glue
```

---

## The four agents

Each agent independently produces `(signal, confidence, reasons)` where
`signal ∈ {bullish, bearish}` and `confidence ∈ [0, 1]`.

| Agent    | Data source                                              | Output                          |
|----------|----------------------------------------------------------|---------------------------------|
| Market   | Binance OHLCV (90 days) + SMA/RSI/ATR/MACD               | technical signal                |
| News     | CryptoNews API (top BTC articles, scored + ranked)        | sentiment signal                |
| Economic | yfinance (equities, oil, gold) + FRED (CPI, FFR, M2, 10Y) | macro signal                    |
| OnChain  | Glassnode / Coinglass (flows, funding, OI, MVRV)         | on-chain + derivatives signal   |

If an agent's data fetch or LLM call fails, it returns `None` and the
pipeline continues with the remaining agents (meta-manager treats missing
agents as "weight 0" for that run).

---

## Meta-Manager

The Meta-Manager re-evaluates each agent's recent accuracy and emits
fresh weights for the next trade. It also calibrates the trading-manager
thresholds.

- **Lookback:** `META_LOOKBACK_DAYS` env var (default 30 days).
- **Min trades:** `META_MIN_TRADES_FOR_ADJUSTMENT` (default 10) — below
  this, weights stay equal.
- **Bounds:** each agent's weight is clamped to `[WEIGHT_MIN, WEIGHT_MAX]`
  (defaults `0.10` / `0.60`); weights always sum to 1.0.
- **Persistence:** every run is logged to `meta_runs`. The most recent
  pending row is "consumed" by the next executed trade (linked via
  `trades.meta_run_id`).
- **Scheduling:** the in-process meta-retrain loop wakes daily at 04:30
  UTC; per-user retune eligibility is decided by a rolling 7-day rule
  (≥7 days since the user's last run). Cold-start sweeps are unchanged.

On the same rolling 7-day cadence, an analytics review is also generated
and written to `meta_reviews` (win rate, total/best/worst P&L, narrative).

---

## Trading Manager

Final decision node. Runs **before** placing any order:

1. **Risk gate** (`graph/risk_gate.py`) — rejects with HOLD if
   cumulative drawdown is below `DRAWDOWN_LIMIT_USDT` (default `-300`).
2. **Conflict gate** — if any two agents disagree above
   `CONFLICT_THRESHOLD` (default `0.70`), force HOLD.
3. **Min active agents** — if fewer than `MIN_ACTIVE_AGENTS` (default
   `3`) produced a signal, force HOLD.
4. **Score** — weighted average of `direction × confidence` over active
   agents.
5. **Action** — BUY if score ≥ buy-threshold, SELL if score ≤
   sell-threshold, else HOLD. Thresholds come from the latest meta-run
   (Meta-Manager calibrates them) or fall back to `ACT_CONFIDENCE`.
6. **Position sizing** — confidence-tiered fraction of available
   USDT/BTC, capped by `MIN_NOTIONAL_USDT` (default `10`).
7. **Execution** — Binance signed REST (testnet or live).

The pipeline does NOT auto-confirm a live trade. The user clicks
"Confirm" via `/api/confirm_trade`, which re-runs the staged plan
against the live wallet.

---

## Persistence

SQLite, single file at `memory/trading.db`. All schema changes go through
versioned migrations (`memory/trading_memory.py:_MIGRATIONS`) — the
framework records applied migrations in `schema_migrations` and runs
each in a transaction.

| Table              | Purpose                                                                |
|--------------------|------------------------------------------------------------------------|
| `users`            | Accounts (email, hashed password / Google ID), Binance keys (Fernet-encrypted), risk + scheduler opt-in. |
| `trades`           | One row per pipeline run (multi-run-per-day supported via `id` PK + `ts_utc`). Includes signals, weights snapshot, action, execution result, wallet before/after, P&L, plus per-row **explainability + reproducibility** payloads (see below). |
| `meta_runs`        | One row per Meta-Manager run (weights, score per agent, calibration thresholds). Linked to the trade that consumed it via `trades.meta_run_id`. |
| `meta_reviews`     | Analytics review on a rolling 7-day cadence (win rate, P&L stats, narrative). |
| `audit_log`        | Append-only record of sensitive admin actions.                          |
| `system_settings`  | Small key/value store (admin scheduler slots, etc.).                    |
| `schema_migrations`| Tracks which migrations have been applied.                              |

### Explainability & reproducibility fields on `trades`

Every saved trade carries five additive nullable columns (migration 008)
that make a decision both readable and replayable. They are populated
deterministically from the run's `state` — no extra LLM calls — so loading
history can render the original reasoning without recomputation, and any
trade can be reconstructed from the row alone.

| Column                   | Type | Contents                                                                                  |
|--------------------------|------|-------------------------------------------------------------------------------------------|
| `explanation_text`       | TEXT | Multi-line human-readable summary + one bullet per agent (e.g. `"Market: Bullish — …"`). |
| `explanation_json`       | TEXT | Structured form: `{summary, bullets: [{agent, label, tone, confidence, driver}], action}`.  |
| `agent_snapshot_json`    | TEXT | Per-agent snapshot: `signal`, `confidence`, `reasons`, `weight`, `direction`, `impact`.    |
| `meta_snapshot_json`     | TEXT | Meta state: `meta_run_id`, `weights`, `previous_weights`, `weight_changes`, `thresholds`, `lookback_days`, `trades_in_window`, `reasoning`. |
| `decision_context_json`  | TEXT | Manager I/O: `action`, `combined_score`, `execution`, `btc_price_at_decision`, `wallet_before/after`, `position_size`, `gates`. |

Pre-migration rows have `NULL` for all five fields and remain fully
readable by existing UI (the additive shape never breaks frontend
contracts). The builders live alongside `save_trade` in
`memory/trading_memory.py`.

---

## Web UI

Served by the same FastAPI app. Multi-page (Jinja templates).

| Route          | Page         | Purpose                                                         |
|----------------|--------------|-----------------------------------------------------------------|
| `/`            | Overview     | Live BTC chart, onboarding, system-health (admin)               |
| `/execute`     | Trade        | SSE-streamed pipeline run, agent timeline, confirm step         |
| `/dashboard`   | My Results   | P&L charts, trade history table, leaderboard (admin)            |
| `/meta`        | Meta Agent   | Active weights, calibrated thresholds, run/review history       |
| `/settings`    | Settings     | Binance keys (testnet/live), risk dials, scheduler opt-in       |
| `/admin/users` | Users (admin)| Admin user list with actions (suspend, reveal email)            |
| `/login`       | Login        | Email/password + Google OAuth                                   |

`/api/run` streams pipeline progress as SSE events: `agent_start`,
`agent_done`, `agent_unavailable`, `agent_error`, `meta_manager_done`,
`manager_start`, `manager_done`, `complete`. Because `EventSource`
cannot send headers, the frontend exchanges its bearer JWT for a
single-use SSE ticket via `POST /api/sse_ticket`.

---

## Background workers

Three loops run inside the FastAPI process (started on `@app.on_event("startup")`):

1. **Scheduler** — fires at user-opted-in slots. Each tick fans out to
   the users opted into that slot and runs their per-user pipeline.
   Time slots are persisted in `system_settings` (admin-defined) and
   per-user opt-ins live in `users.auto_trade_time_et` (a JSON array;
   the column name is legacy but still in use).
2. **Risk monitor** — hourly drawdown check across all opt-in users.
   Pauses auto-trading when a user's `risk_stop_loss_pct` is breached.
3. **Meta-retrain** — re-runs the Meta-Manager on its cadence so the
   next trade sees fresh weights and thresholds.

---

## Configuration

All secrets and tunables live in `.env` (see `.env.example`).

```
ANTHROPIC_API_KEY=...                # Claude
BINANCE_TESTNET_API_KEY=...          # Binance testnet (default)
BINANCE_TESTNET_SECRET_KEY=...
CRYPTONEWS_API_TOKEN=...
FRED_API_KEY=...
JWT_SECRET=...                       # 32+ random bytes
ENCRYPTION_KEY=...                   # Fernet key for wallet credentials
GOOGLE_CLIENT_ID=...                 # optional, for Google OAuth
GOOGLE_CLIENT_SECRET=...
GOOGLE_REDIRECT_URI=...
```

Tunables (see `config.py` for the full list and defaults):
`DRAWDOWN_LIMIT_USDT`, `STOP_LOSS_PCT`, `ACT_CONFIDENCE`,
`CONFLICT_THRESHOLD`, `MIN_ACTIVE_AGENTS`, `META_LOOKBACK_DAYS`,
`META_MIN_TRADES_FOR_ADJUSTMENT`, `WEIGHT_MIN`, `WEIGHT_MAX`,
`MIN_NOTIONAL_USDT`.

---

## Running

```bash
# 1. Create an admin user (one-time, interactive)
python setup_user.py

# 2. Start the web app (in-process scheduler + risk monitor)
uvicorn api:app --port 8000
# Open http://localhost:8000

# 3. Run a single pipeline from the CLI
python main.py

# 4. Run the scheduler standalone (alternative to in-process loop)
python scheduler.py

# 5. Run a heuristic backtest (no LLM calls)
python backtest.py --days 90
```

---

## Testing

```bash
pytest tests/
```

Coverage focuses on graph nodes (manager, meta-scoring), per-user
analysis state, rate-limiting, and the Binance live-mode confirmation
guard. There is no end-to-end suite covering API routes; integration
testing is currently manual.
