# System Architecture — AI Crypto Futures Intelligence & Autonomous Paper Trading Platform

> **Safety Invariant:** Strictly **`PAPER_ONLY`** USDT-Margined Perpetual Futures (`live_trading_enabled: false` enforced by Pydantic config validators, read-only `GET`-only CoinSwitch Futures client, and zero live order execution endpoints anywhere in the codebase).

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    subgraph MarketAndResearch["External Read-Only Data Layer (Zero Live Write Endpoints)"]
        CS["CoinSwitch PRO Futures v2 (EXCHANGE_2, Ed25519 GET-only)"]
        BN["Binance USDT-M Futures Public Fallback (fapi / data-api)"]
        SCAN[">$45M Dual-Liquidity Non-Meme Universe Scanner"]
        FUND["CoinGecko + DefiLlama + GitHub API"]
        NEWS["Crypto RSS + Alternative.me Fear & Greed + Optional CryptoPanic"]
    end

    subgraph Agents["Multi-Agent Intelligence Layer (Agents 1-9)"]
        A1["Agent 1: Market Research"]
        A2["Agent 2: Fundamental Analysis"]
        A3["Agent 3: MTF Technical Analysis (15m/1h/4h/1d)"]
        A4["Agent 4: News & Sentiment + Veto"]
        A5["Agent 5: Strategy Research (5 Symmetric Long/Short Strategies)"]
        A9["Agent 9: AI Coordinator & Disagreement Resolver"]
        A6["Agent 6: Risk Management & Persistent Kill Switch"]
        A7["Agent 7: Paper Trading Execution Agent"]
        A8["Agent 8: Independent Performance Auditor & 4-Tier Gate"]
    end

    subgraph PersistenceAndUI["Storage, Reports & Interactive Monitoring"]
        DB[("SQLite WAL Database (15 Tables)")]
        ENG["Internal Virtual Paper Engine ($100 USDT, Isolated <=2x, 8h Funding)"]
        EXP["Idempotent Exporters (Markdown / CSV / JSON / PDF)"]
        UI["8-Section Streamlit Dashboard (Sections A-H)"]
        GHA["GitHub Actions (CI + 4h/Daily + Weekly Audit)"]
    end

    CS --> SCAN
    BN --> SCAN
    SCAN --> A1
    SCAN --> A3
    SCAN --> A5
    FUND --> A2
    NEWS --> A4

    A1 --> A9
    A2 --> A9
    A3 --> A9
    A4 --> A9
    A5 --> A9

    A9 -->|"Consensus EXECUTABLE_PAPER_SIGNAL"| A6
    A6 -->|"Approved Size & Margin"| A7
    A7 --> ENG
    ENG --> DB
    DB --> A8
    A8 --> EXP
    DB --> UI
    EXP --> GHA
```

---

## 2. Core Engineering Guarantees

1. **Pure USDT-Margined Perpetual Futures:** All prices, volumes, margin allocations, funding settlements, fees, slippage, equity curves, and reports are denominated cleanly in **USDT** (zero INR conversion).
2. **Dual `>$45M USDT` Liquidity Universe Filter:** Every contract must pass **both** `current 24h quote volume >= $45,000,000 USDT` and `7-day rolling average daily quote volume >= $45,000,000 USDT` (preventing 1-day pump spikes). Meme coins (`DOGE`, `SHIB`, `PEPE`, `WIF`, `1000*` multipliers, etc.) and stablecoin pairs are strictly excluded.
3. **Capital Preservation & Isolated Margin Safety (`$100.00 USDT`):**
   - Isolated margin only (`1.0x` default, hard cap `2.0x` max); cross margin, borrowing, martingale, averaging down, and same-symbol hedging are rejected by config validation AND Agent 6.
   - Risk per trade: `0.5%–1.0%` of equity (confidence-scaled), max `45%` margin per position, `>= $5.00 USDT` min notional, `>= 1.5` minimum Risk/Reward, max `2` concurrent positions (`1` per symbol).
   - Futures-specific filters: `0.08%` per-8h adverse funding crowded-trade filter and `>= 5%` Stop-Loss safety buffer inside isolated liquidation price.
   - Persistent SQLite-backed Kill Switch trips at `-2.0%` daily loss, `-5.0%` weekly loss, or `10.0%` peak-to-trough drawdown and requires explicit manual reset with an audit note.
4. **Zero-Lookahead Backtesting & 4-Tier Validation:**
   - Strictly causal indicators, next-bar open fills, conservative intra-bar **Liquidation → Stop-Loss → Take-Profit** ordering, and 8-hour perpetual funding deductions.
   - Strategies must pass chronological In-Sample/Out-of-Sample + Rolling Walk-Forward validation **AND** at least 30 consecutive days of paper trading with zero risk-limit breaches before reaching `ELIGIBLE FOR MANUAL LIVE-TRADING REVIEW`.

---

## 3. SQLite 15-Table Relational Schema ([`database/schema.sql`](../database/schema.sql))

| # | Table | Purpose |
| :--- | :--- | :--- |
| 1 | `system_state` | Persistent Kill Switch state (`kill_switch_active`, `kill_switch_reason`) and runtime keys |
| 2 | `market_prices` | Timestamped USDT perpetual tickers, 24h quote volumes, 8h funding rates & source provenance |
| 3 | `historical_candles` | Deduplicated multi-timeframe OHLCV bars (`15m`, `1h`, `4h`, `1d`) |
| 4 | `fundamental_research` | Evidence-grounded MCap, FDV, TVL, GitHub dev score, unlock status & source citations |
| 5 | `news_sentiment` | Verified news articles with mandatory URL, UTC timestamp, catalyst, rumour/confirmed & manipulation flags |
| 6 | `strategy_configs` | Versioned strategy definitions and parameters |
| 7 | `trading_signals` | Idempotent (`signal_hash`) signals strictly separating `RESEARCH_OPINION` vs `EXECUTABLE_PAPER_SIGNAL` |
| 8 | `open_positions` | Active isolated-margin virtual positions with live mark-to-market unrealized P&L & accrued 8h funding |
| 9 | `pending_orders` | Resting simulated Limit orders reserving virtual margin until fill or expiry |
| 10 | `closed_positions` | Complete closed trade ledger with gross P&L, fees, slippage, funding P&L, net P&L, and entry/exit reasoning |
| 11 | `trade_execution_logs` | Immutable audit trail of every simulated order attempt (`FILLED`, `PENDING`, `REJECTED`, `DUPLICATE_BLOCKED`) |
| 12 | `portfolio_snapshots` | Chronological equity, available balance, margin locked, drawdown, and Kill Switch telemetry |
| 13 | `daily_reports` | Metadata index for exported daily Markdown/JSON reports |
| 14 | `weekly_reports` | Metadata index for exported weekly audit Markdown/JSON/PDF reports |
| 15 | `agent_decisions` | Full explainability trace across Agents 1–9 including explicit `disagreement_flag` & `disagreement_details` |

---

## 4. Cloud State Continuity, Streamlit Cloud & Live API Resilience

1. **Git-Backed Continuous State Sync ([`pipelines/state_sync.py`](../pipelines/state_sync.py)):**
   - Ephemeral GitHub Actions runners and Streamlit Community Cloud instances do not share a persistent local `.db` file.
   - Before every pipeline or dashboard startup, `hydrate_repository_from_git_state()` restores SQLite idempotently from `data/processed/paper_state_sync.json` (preserving portfolio snapshots, open positions, closed trades, signals, agent decisions, fundamentals, and Kill Switch state across runs).
   - After every 4h/daily and weekly cycle, `export_git_state_snapshot()` writes the updated snapshot back to `data/processed/paper_state_sync.json` for automated Git commits.
2. **Streamlit Community Cloud Dashboard ([`dashboard/app.py`](../dashboard/app.py)):**
   - Root `requirements.txt` delegates to `crypto-intelligence/requirements.txt` and `dashboard/app.py` bridges `st.secrets` into environment variables so the 8-section dashboard can be hosted directly from GitHub (`main` branch).
   - Includes a live **Run 9-Agent Paper Cycle Now** control alongside the automated 4h GitHub Actions schedule.
3. **LLM & Data Provider Resilience:**
   - When `GEMINI_API_KEY` is configured (and `LLM_PROVIDER` is not explicitly overridden), `load_config()` automatically activates Google Gemini (`gemini-3.5-flash-lite`) with deterministic offline fallback on any API error.
   - CoinSwitch PRO Futures v2 (`EXCHANGE_2`) falls back cleanly from bulk all-pairs ticker to per-symbol `/trade/api/v2/futures/ticker`, and backfills 24h quote volume and 24h % change from live `1h`/`1d` candles if omitted by the REST ticker.
   - Unauthenticated CoinGecko fundamental requests use polite 6.5s pacing and up to 4 progressive-backoff retries on HTTP 429.

