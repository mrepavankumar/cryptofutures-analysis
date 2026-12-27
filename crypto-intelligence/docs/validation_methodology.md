# Strategy Validation & Backtesting Methodology

> **Core Principle:** Historical profitability is never proof of future performance. A strategy must NEVER be approved for live trading simply because it made money during one week or had the highest historical backtest return.

---

## 1. Zero-Lookahead & Anti-Leakage Engineering

All indicators ([`strategies/indicators.py`](../strategies/indicators.py)) and backtesting loops ([`backtesting/engine.py`](../backtesting/engine.py)) enforce strict causality:

1. **Past-Only Indicators:** Every indicator at bar `t` uses strictly bars `0..t`. Support/resistance pivots are only confirmed after `pivot_span` subsequent bars have closed; breakout levels use `high.shift(1).rolling(N).max()`.
2. **Next-Bar Open Fills:** A signal evaluated on bar `t` close is queued and executed no earlier than **bar `t+1` open** plus adverse slippage and exchange fees.
3. **Conservative Intra-Bar Collision Rule:** If a bar's `[low, high]` range spans multiple exit triggers, the engine conservatively checks **Isolated Liquidation first**, then **Stop-Loss**, then **Take-Profit** (never optimistic TP-first ordering).
4. **Realistic Futures Cost & Capital Constraints:** Every simulated Long and Short perpetual trade deducts maker/taker exchange fees (`0.02%` / `0.05%`), order-book/spread slippage, and **8-hour perpetual funding accruals** (`00:00`, `08:00`, `16:00` UTC), while enforcing `$100.00 USDT` virtual equity sizing (`0.5%–1.0%` risk/trade, Isolated Margin `1.0x–2.0x`, `max 45%` margin/position, `min $5.00 USDT` notional, and `>= 5%` liquidation buffer).

---

## 2. Out-of-Sample & Rolling Walk-Forward Validation

[`WalkForwardValidator`](../backtesting/walk_forward.py) splits OHLCV time series chronologically without shuffling:

- **In-Sample / Out-of-Sample Split:** Default 65% chronological IS / 35% unseen OOS (with pre-split warmup bars excluded from OOS trade counting).
- **Rolling Walk-Forward Windows:** Evaluates at least 3 sequential chronological OOS windows (`positive_window_ratio` measures consistency across market regimes).
- **Overfitting Detection:** Computes `oos_degradation_ratio = max(0, (IS_PF - OOS_PF) / IS_PF)`. Steep degradation (> 50%) triggers an overfitting warning and penalizes the strategy's robustness score.
- **Robustness Ranking:** Strategies are ranked by composite OOS durability (OOS profit factor, positive net expectancy, walk-forward consistency, drawdown control, sample size, minus overfitting penalty) — never solely by highest raw return.

---

## 3. Four-Tier Live-Readiness Gate

[`StrategyValidationGate`](../backtesting/validation_gate.py) evaluates historical, walk-forward, and independent paper-trading evidence from Agent 8 (`PerformanceAuditor`) against [`config/validation_gates.yaml`](../config/validation_gates.yaml):

| Verdict | Criteria |
| :--- | :--- |
| **`REJECT STRATEGY`** | Any risk-limit breach (`> 0`), excessive drawdown (> 12% paper / > 15% historical), or net profit factor `< 0.85` across ≥ 15 paper or ≥ 30 historical trades. |
| **`NEEDS MORE TESTING`** | Insufficient historical/OOS sample size, negative OOS expectancy, walk-forward consistency `< 60%`, or overfitting degradation `> 50%`. |
| **`APPROVED FOR EXTENDED PAPER TRADING`** | Passed historical, OOS, and walk-forward gates, but has not yet completed ≥ 30 consecutive paper-trading days with ≥ 15 closed paper trades and positive net expectancy. |
| **`ELIGIBLE FOR MANUAL LIVE-TRADING REVIEW`** | Passed all historical + walk-forward gates **AND** ≥ 30 consecutive days of paper trading, ≥ 15 closed paper trades, positive net expectancy (PF ≥ 1.15), max drawdown ≤ 8%, **zero** risk-limit breaches, and completed independent audit. |

> **Hard Lock:** Even when a strategy reaches `ELIGIBLE FOR MANUAL LIVE-TRADING REVIEW`, **live trading remains technically disabled**. Transitioning to live capital requires explicit human review and a separate authorized implementation.
