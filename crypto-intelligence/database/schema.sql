-- AI Crypto Futures Intelligence & Autonomous Paper Trading System
-- Pure USDT-Margined Perpetual Futures SQLite Schema (WAL Mode, Foreign Keys Enabled)

PRAGMA foreign_keys = ON;

-- Persistent runtime safety state (Kill Switch, Paper-Trading Start Date)
CREATE TABLE IF NOT EXISTS system_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

-- 1. Market Prices (Perpetual Futures Tickers + Funding Rate + Open Interest)
CREATE TABLE IF NOT EXISTS market_prices (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    source TEXT NOT NULL,
    is_fallback INTEGER NOT NULL DEFAULT 0,
    last_price REAL NOT NULL CHECK (last_price > 0),
    mark_price REAL,
    index_price REAL,
    bid_price REAL,
    ask_price REAL,
    open_24h REAL,
    high_24h REAL,
    low_24h REAL,
    base_volume_24h REAL NOT NULL DEFAULT 0.0,
    quote_volume_24h_usdt REAL NOT NULL DEFAULT 0.0,
    pct_change_24h REAL,
    funding_rate_8h REAL,
    next_funding_time TEXT,
    open_interest_usdt REAL,
    data_timestamp TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    UNIQUE(symbol, exchange, data_timestamp)
);
CREATE INDEX IF NOT EXISTS idx_market_prices_symbol_ts
    ON market_prices(symbol, data_timestamp DESC);

-- 2. Historical Candles (OHLCV in USDT)
CREATE TABLE IF NOT EXISTS historical_candles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    source TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    open_time TEXT NOT NULL,
    open REAL NOT NULL CHECK (open > 0),
    high REAL NOT NULL CHECK (high > 0),
    low REAL NOT NULL CHECK (low > 0),
    close REAL NOT NULL CHECK (close > 0),
    volume REAL NOT NULL CHECK (volume >= 0),
    quote_volume_usdt REAL,
    UNIQUE(symbol, exchange, timeframe, open_time)
);
CREATE INDEX IF NOT EXISTS idx_candles_lookup
    ON historical_candles(symbol, timeframe, open_time DESC);

-- 3. Fundamental Research
CREATE TABLE IF NOT EXISTS fundamental_research (
    research_id TEXT PRIMARY KEY,
    coin TEXT NOT NULL,
    symbol TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    market_cap_usd REAL,
    fdv_usd REAL,
    circulating_supply REAL,
    total_supply REAL,
    max_supply REAL,
    mcap_fdv_ratio REAL,
    token_unlock_status TEXT NOT NULL DEFAULT 'DATA_UNAVAILABLE',
    dev_activity_score REAL,
    tvl_usd REAL,
    ecosystem_notes TEXT NOT NULL DEFAULT '',
    token_utility_notes TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL,
    fundamental_score REAL NOT NULL,
    catalysts_json TEXT NOT NULL DEFAULT '[]',
    red_flags_json TEXT NOT NULL DEFAULT '[]',
    severe_red_flag INTEGER NOT NULL DEFAULT 0,
    sources_json TEXT NOT NULL DEFAULT '[]',
    summary TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(coin, as_of_date)
);

-- 4. News and Sentiment
CREATE TABLE IF NOT EXISTS news_sentiment (
    news_id TEXT PRIMARY KEY,
    coin TEXT,
    headline TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_url TEXT NOT NULL UNIQUE,
    published_at TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    sentiment_label TEXT NOT NULL,
    sentiment_score REAL NOT NULL,
    catalyst_type TEXT NOT NULL DEFAULT 'GENERAL',
    verification_status TEXT NOT NULL DEFAULT 'UNVERIFIED',
    manipulation_flag INTEGER NOT NULL DEFAULT 0,
    summary TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_news_published
    ON news_sentiment(published_at DESC);

-- 5. Strategy Configurations
CREATE TABLE IF NOT EXISTS strategy_configs (
    config_id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL,
    version TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    description TEXT NOT NULL DEFAULT '',
    parameters_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(strategy_name, version)
);

-- 6. Trading Signals (RESEARCH_OPINION vs EXECUTABLE_PAPER_SIGNAL)
CREATE TABLE IF NOT EXISTS trading_signals (
    signal_id TEXT PRIMARY KEY,
    signal_hash TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    signal_class TEXT NOT NULL,
    action TEXT NOT NULL,
    entry_price REAL,
    stop_loss REAL,
    target_price REAL,
    risk_reward REAL,
    requested_leverage REAL NOT NULL DEFAULT 1.0,
    order_type TEXT NOT NULL DEFAULT 'MARKET',
    confidence REAL NOT NULL,
    indicators_used_json TEXT NOT NULL DEFAULT '[]',
    reasoning TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_signals_created
    ON trading_signals(created_at DESC);

-- 7. Open Positions (Active Isolated-Margin USDT Perpetual Positions)
CREATE TABLE IF NOT EXISTS open_positions (
    position_id TEXT PRIMARY KEY,
    trade_id TEXT NOT NULL UNIQUE,
    symbol TEXT NOT NULL UNIQUE,
    strategy_name TEXT NOT NULL,
    position_side TEXT NOT NULL,
    margin_mode TEXT NOT NULL DEFAULT 'ISOLATED',
    leverage REAL NOT NULL CHECK (leverage >= 1.0 AND leverage <= 2.0),
    entry_timestamp TEXT NOT NULL,
    entry_price REAL NOT NULL CHECK (entry_price > 0),
    quantity REAL NOT NULL CHECK (quantity > 0),
    notional_usdt REAL NOT NULL CHECK (notional_usdt > 0),
    margin_used_usdt REAL NOT NULL CHECK (margin_used_usdt > 0),
    liquidation_price REAL NOT NULL CHECK (liquidation_price > 0),
    stop_loss REAL NOT NULL CHECK (stop_loss > 0),
    target_price REAL NOT NULL CHECK (target_price > 0),
    current_price REAL NOT NULL CHECK (current_price > 0),
    unrealized_pnl_usdt REAL NOT NULL DEFAULT 0.0,
    entry_fees_usdt REAL NOT NULL DEFAULT 0.0,
    entry_slippage_usdt REAL NOT NULL DEFAULT 0.0,
    accrued_funding_usdt REAL NOT NULL DEFAULT 0.0,
    last_funding_applied_at TEXT,
    entry_reasoning TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'OPEN'
);

-- 7b. Pending Simulated Limit Orders
CREATE TABLE IF NOT EXISTS pending_orders (
    order_id TEXT PRIMARY KEY,
    client_order_id TEXT NOT NULL UNIQUE,
    signal_hash TEXT NOT NULL UNIQUE,
    symbol TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    position_side TEXT NOT NULL,
    order_type TEXT NOT NULL DEFAULT 'LIMIT',
    limit_price REAL NOT NULL CHECK (limit_price > 0),
    quantity REAL NOT NULL CHECK (quantity > 0),
    leverage REAL NOT NULL CHECK (leverage >= 1.0 AND leverage <= 2.0),
    reserved_margin_usdt REAL NOT NULL CHECK (reserved_margin_usdt > 0),
    stop_loss REAL NOT NULL CHECK (stop_loss > 0),
    target_price REAL NOT NULL CHECK (target_price > 0),
    entry_reasoning TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PENDING',
    created_at TEXT NOT NULL,
    expires_at TEXT
);

-- 8. Closed Positions (Complete Futures Trade History in USDT)
CREATE TABLE IF NOT EXISTS closed_positions (
    trade_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    position_side TEXT NOT NULL,
    leverage REAL NOT NULL DEFAULT 1.0,
    entry_timestamp TEXT NOT NULL,
    entry_price REAL NOT NULL CHECK (entry_price > 0),
    quantity REAL NOT NULL CHECK (quantity > 0),
    notional_usdt REAL NOT NULL CHECK (notional_usdt > 0),
    margin_used_usdt REAL NOT NULL CHECK (margin_used_usdt > 0),
    stop_loss REAL NOT NULL CHECK (stop_loss > 0),
    target_price REAL NOT NULL CHECK (target_price > 0),
    exit_timestamp TEXT NOT NULL,
    exit_price REAL NOT NULL CHECK (exit_price > 0),
    gross_pnl_usdt REAL NOT NULL,
    fees_usdt REAL NOT NULL CHECK (fees_usdt >= 0),
    slippage_usdt REAL NOT NULL CHECK (slippage_usdt >= 0),
    funding_pnl_usdt REAL NOT NULL DEFAULT 0.0,
    net_pnl_usdt REAL NOT NULL,
    return_on_margin_pct REAL NOT NULL,
    trade_status TEXT NOT NULL,
    entry_reasoning TEXT NOT NULL,
    exit_reasoning TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_closed_trades_exit
    ON closed_positions(exit_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_closed_trades_strategy
    ON closed_positions(strategy_name, exit_timestamp DESC);

-- 9. Trade Execution Logs (Idempotent Order Audit Trail)
CREATE TABLE IF NOT EXISTS trade_execution_logs (
    log_id TEXT PRIMARY KEY,
    client_order_id TEXT NOT NULL UNIQUE,
    signal_hash TEXT NOT NULL,
    trade_id TEXT,
    symbol TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    order_type TEXT NOT NULL,
    side TEXT NOT NULL,
    position_side TEXT NOT NULL,
    requested_price REAL NOT NULL,
    executed_price REAL,
    quantity REAL NOT NULL,
    leverage REAL NOT NULL DEFAULT 1.0,
    fee_usdt REAL NOT NULL DEFAULT 0.0,
    slippage_usdt REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL,
    rejection_reason TEXT,
    executed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exec_logs_signal_hash
    ON trade_execution_logs(signal_hash);

-- 10. Portfolio Snapshots (Pure USDT Futures Wallet)
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    starting_capital_usdt REAL NOT NULL,
    available_balance_usdt REAL NOT NULL,
    margin_locked_usdt REAL NOT NULL,
    total_equity_usdt REAL NOT NULL,
    realized_pnl_usdt REAL NOT NULL,
    unrealized_pnl_usdt REAL NOT NULL,
    cumulative_funding_usdt REAL NOT NULL DEFAULT 0.0,
    drawdown_pct REAL NOT NULL DEFAULT 0.0,
    open_positions_count INTEGER NOT NULL DEFAULT 0,
    kill_switch_active INTEGER NOT NULL DEFAULT 0,
    kill_switch_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_snapshots_ts
    ON portfolio_snapshots(timestamp DESC);

-- 11. Daily Reports
CREATE TABLE IF NOT EXISTS daily_reports (
    report_date TEXT PRIMARY KEY,
    market_regime TEXT NOT NULL,
    top_coins_json TEXT NOT NULL DEFAULT '[]',
    summary_md_path TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

-- 12. Weekly Reports
CREATE TABLE IF NOT EXISTS weekly_reports (
    iso_week TEXT PRIMARY KEY,
    start_date TEXT NOT NULL,
    end_date TEXT NOT NULL,
    starting_balance_usdt REAL NOT NULL,
    ending_balance_usdt REAL NOT NULL,
    total_pnl_usdt REAL NOT NULL,
    profitable_trades INTEGER NOT NULL DEFAULT 0,
    losing_trades INTEGER NOT NULL DEFAULT 0,
    best_strategy TEXT,
    worst_strategy TEXT,
    max_drawdown_pct REAL NOT NULL DEFAULT 0.0,
    validation_decisions_json TEXT NOT NULL DEFAULT '{}',
    lessons_learned_json TEXT NOT NULL DEFAULT '[]',
    next_week_priorities_json TEXT NOT NULL DEFAULT '[]',
    report_md_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 13. Agent Decisions & Disagreement Log
CREATE TABLE IF NOT EXISTS agent_decisions (
    decision_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    decision TEXT NOT NULL,
    confidence REAL NOT NULL,
    disagreement_flag INTEGER NOT NULL DEFAULT 0,
    disagreement_details TEXT,
    reasoning TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_decisions_run
    ON agent_decisions(run_id, created_at DESC);
