# AI Crypto Intelligence & Autonomous Paper Trading System

> **Safety Notice:** This platform operates strictly in **`PAPER_ONLY`** mode with **₹5,000 virtual INR capital**. Live exchange order execution is technically disabled. No trading strategy is guaranteed profitable—capital preservation, realistic fees/slippage, statistical validation, and risk limits take priority.

## Current Build Status

- **Phase 1 (Complete):** Project scaffold, safety-locked YAML/env configuration loader, canonical Pydantic v2 data schemas, secret-redacting logger, and SQLite database (all 13 core tables + persistent kill-switch state + typed CRUD repositories).
- **Upcoming Phases:**
  - Phase 2: CoinSwitch PRO Spot v2 read-only client (Ed25519 + `X-AUTH-EPOCH`) & configurable fallback market/fundamental/news providers
  - Phase 3: Multi-timeframe technical indicators (`15m`/`1h`/`4h`/`1d`), 5+ strategies & zero-lookahead walk-forward backtester
  - Phase 4: Risk Management Agent (₹5,000 rules + Kill Switch) & Paper Trading Execution Engine
  - Phase 5: Multi-Agent Intelligence Pipeline (Agents 1–9 + 30-day Validation Gate)
  - Phase 6: Interactive Streamlit Dashboard (Sections A–H)
  - Phase 7: Automated Reports, GitHub Actions Workflows & Full Documentation

## Quick Start (Phase 1)

```bash
cd crypto-intelligence
pip install -r requirements.txt
cp .env.example .env  # Optional: add keys later; NEVER commit .env

# Initialize SQLite database, verify configs, and seed ₹5,000 virtual balance
python3 -m pipelines.bootstrap

# Run unit tests
pytest
```
