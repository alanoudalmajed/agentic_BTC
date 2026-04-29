# BTC Agentic Trading System

## Overview

A fully autonomous Bitcoin trading system built with **LangGraph** that uses three specialized AI agents to analyze market conditions and execute trades on Binance. Each agent processes a different data source (technical indicators, news sentiment, macro-economic data), and a Meta-Manager dynamically adjusts their influence based on historical accuracy. The system runs daily, streams live results through a modern web dashboard, and logs every decision for performance tracking.

---

## Architecture

```
                    ┌──────────────────┐
                    │   Data Sources   │
                    └────────┬─────────┘
                             │
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
      ┌──────────────┐ ┌─────────────┐ ┌────────────────┐
      │ Binance API  │ │ CryptoNews  │ │ yfinance/FRED  │
      │  (OHLCV +    │ │   API       │ │  (Macro data)  │
      │  indicators) │ │ (BTC news)  │ │                │
      └──────┬───────┘ └──────┬──────┘ └───────┬────────┘
             │                │                 │
             ▼                ▼                 ▼
      ┌──────────────┐ ┌─────────────┐ ┌────────────────┐
      │ Market Agent │ │ News Agent  │ │ Economic Agent │
      │  (GPT-5.4)   │ │  (GPT-5.4)  │ │   (GPT-5.4)   │
      │  bullish/    │ │  bullish/   │ │   bullish/     │
      │  bearish +   │ │  bearish +  │ │   bearish +    │
      │  confidence  │ │  confidence │ │   confidence   │
      └──────┬───────┘ └──────┬──────┘ └───────┬────────┘
             │                │                 │
             └────────────────┼─────────────────┘
                              ▼
                    ┌──────────────────┐
                    │  Meta-Manager    │
                    │  (Weight Adj.)   │
                    │  10% - 70% per   │
                    │  agent, weekly   │
                    └────────┬─────────┘
                             ▼
                    ┌──────────────────┐
                    │ Trading Manager  │
                    │ - Drawdown check │
                    │ - Conflict check │
                    │ - Weighted score │
                    │ - BUY/SELL/HOLD  │
                    └────────┬─────────┘
                             ▼
                    ┌──────────────────┐
                    │ Binance Testnet  │
                    │ (Order Execution)│
                    └────────┬─────────┘
                             ▼
                    ┌──────────────────┐
                    │  Trading Memory  │
                    │   (CSV Log)      │
                    └──────────────────┘
```

---

## Technology Stack

| Component       | Technology                                    |
|-----------------|-----------------------------------------------|
| Orchestration   | LangGraph (StateGraph)                        |
| LLM             | OpenAI GPT-5.4 via Responses API              |
| Market Data     | Binance REST API (OHLCV candles)              |
| News Data       | CryptoNews API (cryptonews-api.com)           |
| Economic Data   | yfinance (equities/commodities) + FRED API    |
| Trade Execution | Binance Testnet (HMAC-signed REST)            |
| Backend         | FastAPI + Server-Sent Events (SSE)            |
| Frontend        | Custom HTML/CSS/JS (dark financial terminal)  |
| Charts          | Chart.js                                      |
| Scheduling      | Python `schedule` library (daily at 9:30 ET)  |
| Memory          | SQLite database (persistent trading log)      |
| Language        | Python 3.11+                                  |

---

## Project Structure

```
btc_agentic_project/
├── config.py                  # OpenAI client + model config (GPT-5.4)
├── main.py                    # CLI entry point — runs one trading cycle
├── scheduler.py               # Daily auto-runner (9:30 AM ET default)
├── api.py                     # FastAPI backend (REST + SSE streaming)
├── backtest.py                # Historical backtesting engine
│
├── graph/                     # LangGraph pipeline
│   ├── state.py               # TradingState TypedDict (shared state schema)
│   ├── utils.py               # JSON parsing utility for LLM responses
│   ├── graph.py               # Graph wiring: agents → meta → manager → END
│   ├── market_node.py         # Agent 1: Technical analysis (Binance data)
│   ├── news_node.py           # Agent 2: News sentiment (CryptoNews API)
│   ├── economic_node.py       # Agent 3: Macro analysis (yfinance + FRED)
│   ├── meta_manager_node.py   # Meta-Manager: dynamic weight adjustment
│   └── manager_node.py        # Trading Manager: decision + execution
│
├── data/                      # Data fetching layer
│   ├── market.py              # Binance OHLCV + SMA, RSI, ATR, MACD
│   ├── news.py                # CryptoNews API with relevance scoring
│   └── economic.py            # yfinance markets + FRED macro rates
│
├── wallet/                    # Trade execution layer
│   └── binance_executor.py    # Binance testnet: balances, orders, signing
│
├── memory/                    # Persistent storage
│   ├── trading_memory.py      # SQLite read/write logic
│   └── trading.db             # SQLite database (one row per day)
│
├── static/                    # Frontend
│   └── index.html             # Full terminal UI (3 tabs, charts, SSE)
│
└── .env                       # API keys (OpenAI, Binance, CryptoNews, FRED)
```

---

## The Three Agents

### 1. Market Agent (Technical Analysis)

**Data Source**: Binance API — 90 days of daily OHLCV candles

**Indicators Computed**:
- SMA-20 and SMA-50 (trend direction)
- RSI-14 (overbought/oversold)
- ATR-14 (volatility)
- MACD, MACD Signal, MACD Histogram (momentum)
- Golden Cross / Death Cross detection (SMA20 vs SMA50)
- Volume trend (7d vs 30d average)

**Process**: Raw data is compressed into a structured summary (current price, returns at 7d/30d/90d, all indicators, recent candles). This summary is sent to GPT-5.4 with a prompt instructing it to return a `bullish` or `bearish` signal with confidence (0.0–1.0) and reasons.

**Output**: `market_signal`, `market_confidence`, `market_reasons`

### 2. News Agent (Sentiment Analysis)

**Data Source**: CryptoNews API — top 50 recent BTC articles

**Processing Pipeline**:
1. Fetch articles from CryptoNews API (BTC ticker filter)
2. Score each article by keyword relevance (+2 for high-impact terms like "ETF", "SEC", "institutional"; -3 for noise like "casino", "gambling")
3. Boost articles with API-provided sentiment labels
4. Rank by score, return top 10

**LLM Analysis**: Articles are sent to GPT-5.4 with a priority weighting guide:
- HIGH impact: ETF decisions, SEC regulation, institutional buys, Fed decisions
- MEDIUM impact: Whale movements, price milestones, mining news
- LOW impact: Analyst predictions, altcoin news

**Output**: `news_signal`, `news_confidence`, `news_reasons`

### 3. Economic Agent (Macro Analysis)

**Data Sources**:
- yfinance (no API key): Dow Jones, Nasdaq, S&P 500, Brent Oil, Gold
- FRED API: Inflation (CPI YoY), Fed Funds Rate, Unemployment Rate, M2 Money Supply, 10Y Treasury Yield

**Analysis Logic** (embedded in LLM prompt):
- Rising equities → risk-on → bullish BTC
- Rising oil → inflation pressure → bearish BTC
- Falling CPI/rates → Fed may cut → bullish BTC
- Rising M2 → more liquidity → bullish BTC
- Rising Treasury yield → bonds attractive → bearish BTC

**Output**: `economic_signal`, `economic_confidence`, `economic_reasons`

---

## Meta-Manager Agent

The Meta-Manager evaluates each agent's historical accuracy and dynamically adjusts their influence weights.

**Evaluation Window**: Last 7 days of executed trades

**Scoring Formula** (per agent, per trade):
| Condition | Score Change |
|-----------|-------------|
| Correct direction + trade was profitable | +confidence |
| Correct direction + trade lost money | -confidence x 0.5 |
| Wrong direction | -confidence |
| Agent was unavailable | 0 (skip) |

**Weight Constraints**:
- Minimum: 10% (no agent fully ignored)
- Maximum: 70% (no agent dominates alone)
- Sum: always 100%
- Fallback: equal 33.3% each if fewer than 3 executed trades in the window

**Weight Change Tracking**: Previous weights are stored in the CSV. Each adjustment is logged with a human-readable description of what changed and why.

---

## Trading Manager

The Trading Manager is the final decision-making node. It runs three safety checks before combining signals.

### Decision Pipeline

1. **Drawdown Protection**: If cumulative P&L ≤ -$300, force HOLD regardless of signals. This prevents runaway losses.

2. **Conflict Detection**: If any two agents give opposing signals (one bullish, one bearish) both with confidence ≥ 65%, force HOLD. This prevents the system from acting on contradictory information.

3. **Signal Combination**: Compute weighted score using Meta-Manager weights:
   ```
   score = sum(direction × confidence × weight) / sum(weight)
   where direction = +1 (bullish) or -1 (bearish)
   ```

4. **Decision**:
   - Score ≥ 0.70 → **BUY**
   - Score ≤ 0.30 → **SELL**
   - Between 0.30–0.70 → **HOLD**

5. **Position Sizing** (confidence-based):
   - BUY: 10% of USDT (70-79% confidence), 20% (80-89%), 30% (90%+)
   - SELL: 80% of BTC (70-79%), 90% (80-89%), 100% (90%+)

6. **Execution**: Place MARKET order on Binance Testnet with HMAC-SHA256 authentication. Minimum order size: $10 USDT.

7. **Memory**: Save all signals, weights, decision, execution result, wallet state, and P&L to CSV.

---

## Web Interface

A modern dark-themed financial terminal built with FastAPI + custom HTML/CSS/JS.

### Three Tabs

1. **Terminal**: Live pipeline execution with SSE streaming. Shows each agent activating in real-time with status indicators, confidence scores, and reasons. Pipeline visualization: Market Agent → News Agent → Economic Agent → Meta-Manager → Trading Manager.

2. **Dashboard**: Trade history with filters (date range, action, agent, signal). BTC price chart with SMA overlays and trade markers. Cumulative P&L chart. Full history table.

3. **Backtest**: Run historical simulations with configurable day range. Compares strategy performance against Buy & Hold benchmark. Shows portfolio chart, trade count, win rate.

### Sidebar
- Live wallet balances (USDT, BTC, portfolio value)
- Cumulative P&L
- Run Analysis button (triggers full pipeline)
- Scheduler controls (start/stop, set time)

### Real-Time Streaming
Uses Server-Sent Events (SSE) to stream pipeline progress to the browser. Events: `agent_start`, `agent_done`, `agent_unavailable`, `agent_error`, `meta_manager_done`, `manager_start`, `manager_done`, `complete`.

---

## Backtesting Engine

A standalone backtester that simulates the technical strategy on historical data.

**Method**: Uses the same technical indicators (RSI, MACD, SMA cross) as the Market Agent, but generates signals via heuristic rules instead of LLM calls (for speed and cost).

**Signal Generation**:
- Count bullish factors: price > SMA20, price > SMA50, RSI 40-70, MACD > signal, golden cross
- Count bearish factors: price < SMA20, price < SMA50, RSI > 75 or < 30, MACD < signal, death cross
- Signal = majority direction; confidence = agreement ratio (0.5-1.0)

**Simulation Parameters**:
- Starting capital: $10,000 USDT
- Position size: 20% of available USDT per BUY
- Confidence threshold: 70%
- Benchmark: Buy & Hold (buy all BTC on day 1)

**Output**: Final portfolio value, total P&L, win rate, number of trades, daily portfolio values, and comparison against Buy & Hold.

---

## Scheduling

The system can run automatically every day using the built-in scheduler.

- **Default time**: 9:30 AM Eastern Time (when US stock markets open — peak BTC volume)
- **Timezone handling**: Automatically converts ET to UTC, handles daylight saving
- **Failure resilience**: Each run is wrapped in try-except; a failed run doesn't kill the scheduler
- **Modes**: `python scheduler.py` (daily loop), `python scheduler.py --once` (single run), `python scheduler.py --time 10:00` (custom time)

---

## Error Handling

- **LLM failures**: All three agent nodes wrap API calls in try-except. If an agent's LLM call fails, it returns `None` signal and the pipeline continues with remaining agents.
- **Data layer failures**: Binance API has 3-retry with backoff. FRED API has 3-retry with 5s delays. CryptoNews API has 3-retry.
- **RSI edge case**: Division-by-zero guard when average loss equals zero (sets RSI = 100).
- **Async safety**: FastAPI endpoints use non-blocking `httpx.AsyncClient` for external API calls.
- **Minimum order guard**: BUY orders below $10 USDT are rejected with a clear error message.

---

## Configuration

All API keys are stored in `.env`:
```
OPENAI_API_KEY=...              # GPT-5.4 access
BINANCE_TESTNET_API_KEY=...     # Binance testnet trading
BINANCE_TESTNET_SECRET_KEY=...  # Binance testnet signing
CRYPTONEWS_API_TOKEN=...        # News data
FRED_API_KEY=...                # Economic data (free)
```

---

## How to Run

```bash
# Single trading cycle (CLI)
python main.py

# Web interface
uvicorn api:app --port 8000
# Then open http://localhost:8000

# Daily scheduler
python scheduler.py                  # daily at 9:30 AM ET
python scheduler.py --time 10:00     # custom time
python scheduler.py --once           # run once now

# Backtest
python backtest.py --days 90
```
