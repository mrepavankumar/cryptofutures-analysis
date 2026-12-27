# Multi-Agent Specification (Agents 1 through 9)

Every agent inherits from [`BaseAgent`](../agents/base.py), emits typed [`AgentMessage`](../core/models.py) envelopes, and persists explainable audit records into SQLite `agent_decisions`. Quantitative calculations are strictly deterministic; configurable LLM synthesis ([`core/llm_client.py`](../core/llm_client.py)) operates strictly on verified evidence JSON with a zero-network rule-based fallback.

---

## Agent 1 — Market Research Agent ([`agents/market_research.py`](../agents/market_research.py))

- **Inputs:** Active `>$45M` USDT perpetual tickers, 4h candles for BTC/ETH, and optional [`UniverseScanResult`](../core/data_providers/universe_scanner.py).
- **Outputs:** `MarketResearchReport` (`market_regime`, `btc_regime`, `eth_regime`, `breadth_positive_pct`, `avg_funding_rate_8h`, `top_10_coins`, `unusual_movers`, `sector_rotation`, causal BTC/ETH `important_market_levels`, bullish/bearish evidence bullets, confidence score, and daily market summary).

## Agent 2 — Fundamental Analysis Agent ([`agents/fundamental_analysis.py`](../agents/fundamental_analysis.py))

- **Inputs:** Verified `RawFundamentalSnapshot` from [`CompositeFundamentalProvider`](../core/data_providers/fundamentals.py) (CoinGecko + DefiLlama + GitHub API).
- **Outputs:** [`FundamentalRecord`](../core/models.py) scored 0–100 and categorized (`FUNDAMENTALLY_STRONG`, `UNDERVALUED_CANDIDATE`, `FAIRLY_VALUED`, `OVERVALUED`, `WEAK_FUNDAMENTALS`, `EMERGING_PROTOCOL`, or `INSUFFICIENT_DATA`).
- **Hard Guardrails:**
  - **Never** classifies a coin as undervalued based on a low unit token price.
  - **Never** fabricates unlock cliffs; unavailable data explicitly reports `DATA_UNAVAILABLE`.
  - Sets `severe_red_flag=True` on extreme FDV dilution (`MCap/FDV < 0.25` at `>= $1B` FDV), abandoned GitHub repos (`> 180` days stale + 0 recent commits), or meme categorization.

## Agent 3 — Technical Analysis Agent ([`agents/technical_analysis.py`](../agents/technical_analysis.py))

- **Inputs:** Multi-timeframe OHLCV candles across **15m, 1h, 4h, and 1d**.
- **Indicators:** Strictly causal EMA 9/20/50/200, RSI(14), MACD(12,26,9), Bollinger Bands(20,2), ATR(14), rolling VWAP, volume ratio, causal support/resistance pivots, breakouts/breakdowns, price action, and causal market structure (`BULLISH_HH_HL` / `BEARISH_LH_LL` / `CONSOLIDATION`).
- **Hard Guardrail:** Never emits a directional `LONG` or `SHORT` technical bias from a single indicator — requires at least 2 independent confirming factors.

## Agent 4 — News & Sentiment Agent ([`agents/news_sentiment.py`](../agents/news_sentiment.py))

- **Inputs:** RSS feeds (CoinDesk, CoinTelegraph, Decrypt), Alternative.me Fear & Greed Index, and optional CryptoPanic API.
- **Hard Guardrails:**
  - Every retained item must carry a verified `source_url` and UTC `published_at`.
  - Separates `CONFIRMED`, `RUMOUR`, and `UNVERIFIED` items and tags potential manipulation alerts.
  - Sets `veto_long=True` whenever a coin has a confirmed `SECURITY_INCIDENT`, `DELISTING`, or `manipulation_flag`.

## Agent 5 — Strategy Research Agent ([`agents/strategy_research.py`](../agents/strategy_research.py))

- **Strategies (All 5 Symmetric Long & Short):**
  1. `ema_trend_following` ([`strategies/ema_trend.py`](../strategies/ema_trend.py))
  2. `rsi_mean_reversion` ([`strategies/rsi_mean_reversion.py`](../strategies/rsi_mean_reversion.py))
  3. `volume_confirmed_breakout` ([`strategies/volume_breakout.py`](../strategies/volume_breakout.py))
  4. `momentum_trading` ([`strategies/momentum.py`](../strategies/momentum.py))
  5. `btc_regime_altcoin` ([`strategies/btc_regime_altcoin.py`](../strategies/btc_regime_altcoin.py)) — Altcoin Longs gated strictly to BTC Bullish; Altcoin Shorts gated strictly to BTC Bearish.
- **Outputs:** Live candidate `RESEARCH_OPINION` signals (with deterministic `signal_hash`) plus comparative chronological Out-of-Sample & Walk-Forward rankings scored by OOS durability (never raw historical return alone).

## Agent 6 — Risk Management Agent ([`agents/risk_management.py`](../agents/risk_management.py))

- **Hard Enforcements:** `$100.00 USDT` virtual equity sizing (`0.5%–1.0%` risk/trade), Isolated Margin `1.0x–2.0x` max, `<= 45%` margin/position, `>= 1.5` R/R, `>= $5.00 USDT` min notional, max `2` concurrent positions (`1`/symbol), `0.08%` adverse 8h funding filter, `>= 5%` liquidation buffer, and persistent Kill Switch (`-2%` daily / `-5%` weekly / `10%` drawdown).

## Agent 7 — Paper Trading Execution Agent ([`agents/paper_execution.py`](../agents/paper_execution.py))

- **Engine:** Wraps [`PaperTradingEngine`](../paper_trading/engine.py) for 100% internal simulated Market & Limit fills, L2 order-book/spread slippage, maker/taker fees, 8-hour funding accruals, worst-case SL/TP/Liquidation exits, and strict `signal_hash` / `client_order_id` idempotency.

## Agent 8 — Performance Auditor Agent ([`agents/performance_auditor.py`](../agents/performance_auditor.py))

- **Responsibilities:** Independently audits closed paper trades & equity snapshots by strategy, coin, direction (`LONG`/`SHORT`), and timeframe; evaluates all strategies through [`StrategyValidationGate`](../backtesting/validation_gate.py) to assign one of the 4 official verdicts without ever distorting unprofitable outcomes.

## Agent 9 — AI Coordinator Agent ([`agents/ai_coordinator.py`](../agents/ai_coordinator.py))

- **10-Step Workflow:** Synchronizes existing positions → gathers Agents 1–5 → detects strategy-vs-strategy, fundamental red-flag, news veto, and strong multi-timeframe technical disagreements → records `disagreement_flag=True` & rejects conflicted entries (never forces a trade) → scopes strategy exits strictly to the owning strategy → promotes validated consensus entries to `EXECUTABLE_PAPER_SIGNAL` → routes through Agent 6 & Agent 7 → triggers Agent 8 audit.
