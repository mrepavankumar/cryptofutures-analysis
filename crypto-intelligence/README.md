# AI Crypto Intelligence & Autonomous Paper Trading System

> **Safety Notice:** This platform operates strictly in **`PAPER_ONLY`** mode with **₹5,000 virtual INR capital**. Live exchange order execution is technically disabled. No trading strategy is guaranteed profitable—capital preservation, realistic fees/slippage, statistical validation, and risk limits take priority.

## Current Build Status

- **Phase 1 (Complete):** Project scaffold, safety-locked YAML/env configuration loader, canonical Pydantic v2 data schemas, secret-redacting logger, and SQLite database (all 13 core tables + persistent kill-switch state + typed CRUD repositories).
- **Phase 2 (Complete):** CoinSwitch PRO Spot v2 read-only client (Ed25519 + `X-AUTH-EPOCH`, server-time sync, rate-limit backoff, timestamp validator), configurable public spot fallback provider with live USD/INR FX conversion, `MarketDataRouter`, and verified fundamental (CoinGecko/DefiLlama/GitHub) + news/sentiment (RSS/Fear & Greed/CryptoPanic) providers.
- **Phase 3 (Complete):** Strictly causal technical indicator suite (`RSI`, `MACD`, `EMA 9/20/50/200`, `Bollinger Bands`, `ATR`, `VWAP`, volume, causal S/R, breakouts & structure), all 5 Spot trading strategies, zero-lookahead event-driven backtester (with fees + GST + slippage + conservative SL-first fills), chronological walk-forward/OOS validator, and 4-tier live-readiness validation gate.
- **Upcoming Phases:**
  - Phase 4: Risk Management Agent (₹5,000 rules + Kill Switch) & Paper Trading Execution Engine
  - Phase 5: Multi-Agent Intelligence Pipeline (Agents 1–9 + 30-day Validation Gate)
  - Phase 6: Interactive Streamlit Dashboard (Sections A–H)
  - Phase 7: Automated Reports, GitHub Actions Workflows & Full Documentation

## Quick Start

```bash
cd crypto-intelligence
pip install -r requirements.txt
cp .env.example .env  # Optional: add keys later; NEVER commit .env

# Initialize SQLite database, verify configs, and seed ₹5,000 virtual balance
python3 -m pipelines.bootstrap

# Test live provider connectivity (uses CoinSwitch if keys set, else tagged public fallback)
python3 -m pipelines.check_providers

# Run reproducible 5-strategy walk-forward backtest comparison
python3 -m pipelines.run_backtest --symbol ETH/INR --timeframe 4h --limit 500

# Run test suite
pytest -v
```
