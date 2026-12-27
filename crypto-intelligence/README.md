# AI Crypto Futures Intelligence & Autonomous Paper Trading System

> **Safety Notice:** This platform operates strictly in **`PAPER_ONLY`** mode with **`$100.00 USDT`** virtual futures capital, **Isolated Margin**, and **`1x–2x` max leverage**. Live exchange order execution is technically disabled. No strategy is assumed profitable without statistically validated out-of-sample and 30+ day paper-trading evidence.

---

## Completed Architecture (Phases 1–7)

- **Phase 1 (Foundation):** Project scaffold, safety-locked USDT Futures YAML/env config loader (`PAPER_ONLY`, `ISOLATED` margin, `<= 2x` leverage), canonical Pydantic v2 Long/Short schemas, secret-redacting logger, and SQLite database (15 tables including `pending_orders` & persistent Kill Switch `system_state`).
- **Phase 2 (Market & Research Providers):** CoinSwitch PRO **Futures v2** (`EXCHANGE_2`) read-only client (Ed25519 + `X-AUTH-EPOCH`, clock sync, 429/5xx backoff), pure-USDT Binance USDT-M Futures fallback provider, `MarketDataRouter`, **Hybrid `> $45M USDT` Dual-Liquidity Scanner** (7d avg ≥ `$45M` AND 24h ≥ `$45M`, Core 10 non-meme majors + up to 5 dynamic additions), and verified Fundamental (CoinGecko/DefiLlama/GitHub) + News/Sentiment (RSS/Fear & Greed/CryptoPanic) providers.
- **Phase 3 (Indicators, 5 Strategies & Validation):** Strictly causal technical indicator suite (`RSI`, `MACD`, `EMA 9/20/50/200`, `Bollinger Bands`, `ATR`, `VWAP`, volume, causal S/R, breakouts & structure), all **5 Symmetric Long & Short** strategies, zero-lookahead isolated-margin Futures backtester (fees + slippage + 8h funding + Liquidation → SL → TP collision ordering), chronological walk-forward/OOS validator, and 4-tier 30-day validation gate.
- **Phase 4 (Risk & Paper Execution):** **Agent 6 (`RiskManagementAgent`)** enforcing `0.5%–1%` risk/trade, `2%` daily & `5%` weekly loss limits, `10%` drawdown halt, persistent Kill Switch, `0.08%` 8h crowded-funding filter, liquidation safety buffer, max 2 concurrent positions & 1 per symbol; and **Agent 7 (`PaperTradingExecutionAgent` + `PaperTradingEngine`)** supporting Market & Limit orders, L2 book slippage, 8h funding accrual, SL/TP/Liquidation exits, and idempotent duplicate-order prevention.
- **Phase 5 (9-Agent Intelligence Pipeline):** Configurable Gemini / OpenAI-compatible / offline deterministic LLM client ([`core/llm_client.py`](core/llm_client.py)), plus **Agents 1 (Market Research), 2 (Fundamental Analysis), 3 (Multi-Timeframe Technical 15m/1h/4h/1d), 4 (News & Sentiment + Veto), 5 (Strategy Research), 8 (Independent Performance Auditor), and 9 (AI Coordinator & Disagreement Resolver)**.
- **Phase 6 (Interactive Streamlit Dashboard):** Responsive 8-section Streamlit web monitor ([`dashboard/app.py`](dashboard/app.py)) covering **Sections A–H** (Overview, Live Market, Dummy Trades, Trade History with filters/CSV, Strategy Comparison, Fundamental Research, AI Signals distinguishing Research vs Executable + Disagreements, and Weekly Report) with configurable auto-refresh and manual live refresh.
- **Phase 7 (Automation, Reports & Docs):** Idempotent Markdown/CSV/JSON/PDF report exporters ([`pipelines/report_exporter.py`](pipelines/report_exporter.py)), automated 4h/daily ([`pipelines/run_daily.py`](pipelines/run_daily.py)) and weekly ([`pipelines/run_weekly.py`](pipelines/run_weekly.py)) pipelines, root GitHub Actions workflows (`.github/workflows/{ci,daily_pipeline,weekly_audit}.yml`), and full documentation.

---

## Documentation Index

- [`docs/architecture.md`](docs/architecture.md) — End-to-end system architecture, Mermaid workflow, safety locks & 15-table SQLite schema.
- [`docs/agents.md`](docs/agents.md) — Complete specification of Agents 1 through 9 and disagreement/veto rules.
- [`docs/api_setup_coinswitch.md`](docs/api_setup_coinswitch.md) — Read-only CoinSwitch PRO Futures v2 (`EXCHANGE_2`) Ed25519 key setup & fallback details.
- [`docs/validation_methodology.md`](docs/validation_methodology.md) — Zero-lookahead backtesting, walk-forward validation & 4-tier 30-day graduation gate.

---

## Quick Start

```bash
cd crypto-intelligence
pip install -r requirements.txt
cp .env.example .env  # Optional: add CoinSwitch / Gemini keys locally; NEVER commit .env

# 1. Initialize SQLite database, verify configs, and seed $100.00 USDT virtual wallet
python3 -m pipelines.bootstrap

# 2. Verify live provider connectivity and scan >$45M USDT perpetuals
python3 -m pipelines.check_providers

# 3. Run reproducible 5-strategy Long/Short walk-forward backtest comparison
python3 -m pipelines.run_backtest --symbol ETHUSDT --timeframe 4h --limit 500 --leverage 1.0

# 4. Run one 4-hour / daily 9-agent autonomous paper-trading & reporting cycle
python3 -m pipelines.run_daily --refresh-fundamentals

# 5. Run weekly independent performance audit (generates Markdown, JSON & PDF)
python3 -m pipelines.run_weekly

# 6. Launch the 8-section interactive Streamlit monitoring dashboard
streamlit run dashboard/app.py

# 7. Run full lint, static typing, and unit + integration test suite
ruff check . && ruff format --check . && mypy core database strategies backtesting paper_trading agents pipelines dashboard && pytest -v
```

---

## GitHub Actions Automation Secrets

Configure optional credentials under **GitHub Repository Settings → Secrets and variables → Actions** (never commit secrets or `.env` files):

- `COINSWITCH_API_KEY` & `COINSWITCH_SECRET_KEY` (optional — read-only Futures v2 `EXCHANGE_2`; falls back cleanly to Binance USDT-M Futures public API when absent)
- `GEMINI_API_KEY` (optional — falls back cleanly to deterministic rule-based synthesis when absent)
- `COINGECKO_API_KEY`, `CRYPTOPANIC_API_KEY` (optional free-tier rate-limit enhancers)
