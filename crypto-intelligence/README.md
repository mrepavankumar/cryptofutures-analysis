# AI Crypto Futures Intelligence & Autonomous Paper Trading System

> **Safety Notice:** This platform operates strictly in **`PAPER_ONLY`** mode with **`$100.00 USDT`** virtual futures capital, **Isolated Margin**, and **`1x–2x` max leverage**. Live exchange order execution is technically disabled. No strategy is assumed profitable without statistically validated out-of-sample and 30+ day paper-trading evidence.

## Core Foundation Status (Committed on `main`)

- **Phase 1 (Complete):** Project scaffold, safety-locked USDT Futures YAML/env config loader (`PAPER_ONLY`, `ISOLATED` margin, `<= 2x` leverage), canonical Pydantic v2 Long/Short schemas, secret-redacting logger, and SQLite database (15 tables including `pending_orders` & persistent Kill Switch `system_state`).
- **Phase 2 (Complete):** CoinSwitch PRO **Futures v2** (`EXCHANGE_2`) read-only client (Ed25519 + `X-AUTH-EPOCH`, clock sync, 429/5xx backoff), pure-USDT Binance USDT-M Futures fallback provider, `MarketDataRouter`, **Hybrid `> $45M USDT` Dual-Liquidity Scanner** (7d avg ≥ `$45M` AND 24h ≥ `$45M`, Core 10 non-meme majors + up to 5 dynamic additions), and verified Fundamental (CoinGecko/DefiLlama/GitHub) + News/Sentiment (RSS/Fear & Greed) providers.
- **Phase 3 (Complete):** Strictly causal technical indicator suite (`RSI`, `MACD`, `EMA 9/20/50/200`, `Bollinger Bands`, `ATR`, `VWAP`, volume, causal S/R, breakouts & structure), all **5 Symmetric Long & Short** strategies, zero-lookahead isolated-margin Futures backtester (fees + slippage + 8h funding + liquidation-first collision order), chronological walk-forward/OOS validator, and 4-tier 30-day validation gate.
- **Phase 4 (Complete):** **Agent 6 (`RiskManagementAgent`)** enforcing 0.5%–1% risk/trade, 2% daily & 5% weekly loss limits, 10% drawdown halt, persistent Kill Switch, `0.08%` 8h crowded-funding filter, liquidation safety buffer, max 2 concurrent positions & 1 per symbol; and **Agent 7 (`PaperTradingExecutionAgent` + `PaperTradingEngine`)** supporting Market & Limit orders, L2 book slippage, 8h funding accrual, SL/TP/Liquidation exits, and idempotent duplicate-order prevention.

## Upcoming Phases (Feature Branches)

- **Phase 5:** Multi-Agent Intelligence Pipeline (Agents 1, 2, 3, 4, 5, 8, 9 + Gemini/offline LLM + Coordinator conflict resolution)
- **Phase 6:** Interactive Streamlit Dashboard (Sections A–H, pure USDT)
- **Phase 7:** Markdown/CSV/JSON/PDF Report Exporters, 4h/Daily/Weekly GitHub Actions Workflows & Complete Docs

## Quick Start

```bash
cd crypto-intelligence
pip install -r requirements.txt
cp .env.example .env  # Optional: add CoinSwitch / Gemini keys locally; NEVER commit .env

# Initialize SQLite database, verify configs, and seed $100.00 USDT virtual wallet
python3 -m pipelines.bootstrap

# Verify live provider connectivity and scan >$45M USDT perpetuals
python3 -m pipelines.check_providers

# Run reproducible 5-strategy Long/Short walk-forward backtest comparison
python3 -m pipelines.run_backtest --symbol ETHUSDT --timeframe 4h --limit 500 --leverage 1.0

# Run full unit & integration test suite
pytest -v
```
