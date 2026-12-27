"""Typed SQLite CRUD repositories for all 13 trading, research, and audit domains."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from core.models import (
    AgentDecisionRecord,
    Candle,
    ClosedTrade,
    DailyReportRecord,
    FundamentalCategory,
    FundamentalRecord,
    MarketPrice,
    MarketRegime,
    NewsItem,
    OpenPosition,
    OrderSide,
    OrderType,
    PortfolioSnapshot,
    SignalAction,
    SignalClass,
    SourceCitation,
    TradeExecutionLog,
    TradeStatus,
    TradingSignal,
    VerificationStatus,
    WeeklyReportRecord,
)
from database.connection import DatabaseManager


def _iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _parse_dt(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class TradingRepository:
    """Unified typed repository over the SQLite paper-trading & intelligence database."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    # -----------------------------------------------------------------------
    # System State (Kill Switch & Runtime Metadata)
    # -----------------------------------------------------------------------

    def set_state(self, key: str, value: str) -> None:
        now_iso = _iso(datetime.now(UTC))
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO system_state (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now_iso),
            )

    def get_state(self, key: str, default: str | None = None) -> str | None:
        with self.db.transaction() as conn:
            row = conn.execute("SELECT value FROM system_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def is_kill_switch_active(self) -> tuple[bool, str | None]:
        active = self.get_state("kill_switch_active", "false") == "true"
        reason = self.get_state("kill_switch_reason") if active else None
        return active, reason

    def set_kill_switch(self, active: bool, reason: str | None = None) -> None:
        self.set_state("kill_switch_active", "true" if active else "false")
        self.set_state("kill_switch_reason", reason or "")

    # -----------------------------------------------------------------------
    # 1. Market Prices
    # -----------------------------------------------------------------------

    def upsert_market_price(self, price: MarketPrice) -> bool:
        """Insert a market price snapshot; returns False if duplicate (symbol, exchange, timestamp)."""
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO market_prices (
                    symbol, exchange, source, is_fallback, last_price, bid_price, ask_price,
                    open_24h, high_24h, low_24h, base_volume_24h, quote_volume_24h,
                    pct_change_24h, data_timestamp, fetched_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    price.symbol,
                    price.exchange,
                    price.source,
                    1 if price.is_fallback else 0,
                    price.last_price,
                    price.bid_price,
                    price.ask_price,
                    price.open_24h,
                    price.high_24h,
                    price.low_24h,
                    price.base_volume_24h,
                    price.quote_volume_24h,
                    price.pct_change_24h,
                    _iso(price.data_timestamp),
                    _iso(price.fetched_at),
                ),
            )
            return cursor.rowcount > 0

    def get_latest_market_price(self, symbol: str) -> MarketPrice | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM market_prices
                WHERE symbol = ?
                ORDER BY data_timestamp DESC
                LIMIT 1
                """,
                (symbol,),
            ).fetchone()
        if row is None:
            return None
        return MarketPrice(
            symbol=row["symbol"],
            exchange=row["exchange"],
            source=row["source"],
            is_fallback=bool(row["is_fallback"]),
            last_price=row["last_price"],
            bid_price=row["bid_price"],
            ask_price=row["ask_price"],
            open_24h=row["open_24h"],
            high_24h=row["high_24h"],
            low_24h=row["low_24h"],
            base_volume_24h=row["base_volume_24h"],
            quote_volume_24h=row["quote_volume_24h"],
            pct_change_24h=row["pct_change_24h"],
            data_timestamp=_parse_dt(row["data_timestamp"]),
            fetched_at=_parse_dt(row["fetched_at"]),
        )

    # -----------------------------------------------------------------------
    # 2. Historical Candles
    # -----------------------------------------------------------------------

    def save_candles(self, candles: list[Candle]) -> int:
        """Bulk-insert candles with deduplication on (symbol, exchange, timeframe, open_time)."""
        if not candles:
            return 0
        rows = [
            (
                c.symbol,
                c.exchange,
                c.source,
                c.timeframe,
                _iso(c.open_time),
                c.open,
                c.high,
                c.low,
                c.close,
                c.volume,
            )
            for c in candles
        ]
        with self.db.transaction() as conn:
            cursor = conn.executemany(
                """
                INSERT OR IGNORE INTO historical_candles (
                    symbol, exchange, source, timeframe, open_time, open, high, low, close, volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            return max(cursor.rowcount, 0)

    def get_candles(self, symbol: str, timeframe: str, limit: int = 500) -> list[Candle]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                """
                SELECT * FROM historical_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY open_time DESC
                LIMIT ?
                """,
                (symbol, timeframe, limit),
            ).fetchall()
        result = [
            Candle(
                symbol=r["symbol"],
                exchange=r["exchange"],
                source=r["source"],
                timeframe=r["timeframe"],
                open_time=_parse_dt(r["open_time"]),
                open=r["open"],
                high=r["high"],
                low=r["low"],
                close=r["close"],
                volume=r["volume"],
            )
            for r in reversed(rows)
        ]
        return result

    # -----------------------------------------------------------------------
    # 3. Fundamental Research
    # -----------------------------------------------------------------------

    def upsert_fundamental_research(self, record: FundamentalRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO fundamental_research (
                    research_id, coin, symbol, as_of_date, market_cap_usd, fdv_usd,
                    circulating_supply, total_supply, max_supply, mcap_fdv_ratio,
                    token_unlock_status, dev_activity_score, tvl_usd,
                    ecosystem_notes, token_utility_notes, category, fundamental_score,
                    catalysts_json, red_flags_json, severe_red_flag, sources_json,
                    summary, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(coin, as_of_date) DO UPDATE SET
                    market_cap_usd = excluded.market_cap_usd,
                    fdv_usd = excluded.fdv_usd,
                    circulating_supply = excluded.circulating_supply,
                    total_supply = excluded.total_supply,
                    max_supply = excluded.max_supply,
                    mcap_fdv_ratio = excluded.mcap_fdv_ratio,
                    token_unlock_status = excluded.token_unlock_status,
                    dev_activity_score = excluded.dev_activity_score,
                    tvl_usd = excluded.tvl_usd,
                    ecosystem_notes = excluded.ecosystem_notes,
                    token_utility_notes = excluded.token_utility_notes,
                    category = excluded.category,
                    fundamental_score = excluded.fundamental_score,
                    catalysts_json = excluded.catalysts_json,
                    red_flags_json = excluded.red_flags_json,
                    severe_red_flag = excluded.severe_red_flag,
                    sources_json = excluded.sources_json,
                    summary = excluded.summary,
                    created_at = excluded.created_at
                """,
                (
                    record.research_id,
                    record.coin,
                    record.symbol,
                    record.as_of_date,
                    record.market_cap_usd,
                    record.fdv_usd,
                    record.circulating_supply,
                    record.total_supply,
                    record.max_supply,
                    record.mcap_fdv_ratio,
                    record.token_unlock_status,
                    record.dev_activity_score,
                    record.tvl_usd,
                    record.ecosystem_notes,
                    record.token_utility_notes,
                    record.category.value,
                    record.fundamental_score,
                    json.dumps(record.catalysts),
                    json.dumps(record.red_flags),
                    1 if record.severe_red_flag else 0,
                    json.dumps([s.model_dump(mode="json") for s in record.sources]),
                    record.summary,
                    _iso(record.created_at),
                ),
            )

    def get_latest_fundamental(self, coin: str) -> FundamentalRecord | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                """
                SELECT * FROM fundamental_research
                WHERE UPPER(coin) = UPPER(?)
                ORDER BY as_of_date DESC
                LIMIT 1
                """,
                (coin,),
            ).fetchone()
        if row is None:
            return None
        return FundamentalRecord(
            research_id=row["research_id"],
            coin=row["coin"],
            symbol=row["symbol"],
            as_of_date=row["as_of_date"],
            market_cap_usd=row["market_cap_usd"],
            fdv_usd=row["fdv_usd"],
            circulating_supply=row["circulating_supply"],
            total_supply=row["total_supply"],
            max_supply=row["max_supply"],
            mcap_fdv_ratio=row["mcap_fdv_ratio"],
            token_unlock_status=row["token_unlock_status"],
            dev_activity_score=row["dev_activity_score"],
            tvl_usd=row["tvl_usd"],
            ecosystem_notes=row["ecosystem_notes"],
            token_utility_notes=row["token_utility_notes"],
            category=FundamentalCategory(row["category"]),
            fundamental_score=row["fundamental_score"],
            catalysts=json.loads(row["catalysts_json"]),
            red_flags=json.loads(row["red_flags_json"]),
            severe_red_flag=bool(row["severe_red_flag"]),
            sources=[SourceCitation(**s) for s in json.loads(row["sources_json"])],
            summary=row["summary"],
            created_at=_parse_dt(row["created_at"]),
        )

    # -----------------------------------------------------------------------
    # 4. News & Sentiment
    # -----------------------------------------------------------------------

    def save_news_item(self, item: NewsItem) -> bool:
        """Insert a news record; deduplicates strictly by source_url."""
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO news_sentiment (
                    news_id, coin, headline, source_name, source_url, published_at,
                    fetched_at, sentiment_label, sentiment_score, catalyst_type,
                    verification_status, manipulation_flag, summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.news_id,
                    item.coin,
                    item.headline,
                    item.source_name,
                    item.source_url,
                    _iso(item.published_at),
                    _iso(item.fetched_at),
                    item.sentiment_label,
                    item.sentiment_score,
                    item.catalyst_type,
                    item.verification_status.value,
                    1 if item.manipulation_flag else 0,
                    item.summary,
                ),
            )
            return cursor.rowcount > 0

    def list_recent_news(self, coin: str | None = None, limit: int = 50) -> list[NewsItem]:
        query = "SELECT * FROM news_sentiment"
        params: list[Any] = []
        if coin:
            query += " WHERE UPPER(coin) = UPPER(?)"
            params.append(coin)
        query += " ORDER BY published_at DESC LIMIT ?"
        params.append(limit)
        with self.db.transaction() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            NewsItem(
                news_id=r["news_id"],
                coin=r["coin"],
                headline=r["headline"],
                source_name=r["source_name"],
                source_url=r["source_url"],
                published_at=_parse_dt(r["published_at"]),
                fetched_at=_parse_dt(r["fetched_at"]),
                sentiment_label=r["sentiment_label"],
                sentiment_score=r["sentiment_score"],
                catalyst_type=r["catalyst_type"],
                verification_status=VerificationStatus(r["verification_status"]),
                manipulation_flag=bool(r["manipulation_flag"]),
                summary=r["summary"],
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 5. Strategy Configurations
    # -----------------------------------------------------------------------

    def save_strategy_config(
        self,
        config_id: str,
        strategy_name: str,
        version: str,
        timeframe: str,
        enabled: bool,
        description: str,
        parameters: dict[str, Any],
    ) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO strategy_configs (
                    config_id, strategy_name, version, timeframe, enabled,
                    description, parameters_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(strategy_name, version) DO UPDATE SET
                    timeframe = excluded.timeframe,
                    enabled = excluded.enabled,
                    description = excluded.description,
                    parameters_json = excluded.parameters_json
                """,
                (
                    config_id,
                    strategy_name,
                    version,
                    timeframe,
                    1 if enabled else 0,
                    description,
                    json.dumps(parameters, sort_keys=True),
                    _iso(datetime.now(UTC)),
                ),
            )

    def list_strategy_configs(self) -> list[dict[str, Any]]:
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT * FROM strategy_configs ORDER BY strategy_name").fetchall()
        return [
            {
                "config_id": r["config_id"],
                "strategy_name": r["strategy_name"],
                "version": r["version"],
                "timeframe": r["timeframe"],
                "enabled": bool(r["enabled"]),
                "description": r["description"],
                "parameters": json.loads(r["parameters_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 6. Trading Signals
    # -----------------------------------------------------------------------

    def save_trading_signal(self, signal: TradingSignal) -> bool:
        """Persist signal with idempotency protection via UNIQUE(signal_hash)."""
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO trading_signals (
                    signal_id, signal_hash, run_id, symbol, strategy_name, timeframe,
                    signal_class, action, entry_price, stop_loss, target_price,
                    risk_reward, confidence, indicators_used_json, reasoning, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    signal.signal_hash,
                    signal.run_id,
                    signal.symbol,
                    signal.strategy_name,
                    signal.timeframe,
                    signal.signal_class.value,
                    signal.action.value,
                    signal.entry_price,
                    signal.stop_loss,
                    signal.target_price,
                    signal.risk_reward,
                    signal.confidence,
                    json.dumps(signal.indicators_used),
                    signal.reasoning,
                    _iso(signal.created_at),
                ),
            )
            return cursor.rowcount > 0

    def list_signals(
        self,
        signal_class: SignalClass | None = None,
        limit: int = 100,
    ) -> list[TradingSignal]:
        query = "SELECT * FROM trading_signals"
        params: list[Any] = []
        if signal_class:
            query += " WHERE signal_class = ?"
            params.append(signal_class.value)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.db.transaction() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            TradingSignal(
                signal_id=r["signal_id"],
                signal_hash=r["signal_hash"],
                run_id=r["run_id"],
                symbol=r["symbol"],
                strategy_name=r["strategy_name"],
                timeframe=r["timeframe"],
                signal_class=SignalClass(r["signal_class"]),
                action=SignalAction(r["action"]),
                entry_price=r["entry_price"],
                stop_loss=r["stop_loss"],
                target_price=r["target_price"],
                risk_reward=r["risk_reward"],
                confidence=r["confidence"],
                indicators_used=json.loads(r["indicators_used_json"]),
                reasoning=r["reasoning"],
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 7 & 8. Open & Closed Positions
    # -----------------------------------------------------------------------

    def upsert_open_position(self, pos: OpenPosition) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO open_positions (
                    position_id, trade_id, symbol, strategy_name, side, entry_timestamp,
                    entry_price, quantity, notional_inr, stop_loss, target_price,
                    current_price, unrealized_pnl_inr, entry_fees_inr, entry_slippage_inr,
                    entry_reasoning, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(position_id) DO UPDATE SET
                    current_price = excluded.current_price,
                    unrealized_pnl_inr = excluded.unrealized_pnl_inr,
                    stop_loss = excluded.stop_loss,
                    target_price = excluded.target_price,
                    status = excluded.status
                """,
                (
                    pos.position_id,
                    pos.trade_id,
                    pos.symbol,
                    pos.strategy_name,
                    pos.side.value,
                    _iso(pos.entry_timestamp),
                    pos.entry_price,
                    pos.quantity,
                    pos.notional_inr,
                    pos.stop_loss,
                    pos.target_price,
                    pos.current_price,
                    pos.unrealized_pnl_inr,
                    pos.entry_fees_inr,
                    pos.entry_slippage_inr,
                    pos.entry_reasoning,
                    pos.status.value,
                ),
            )

    def list_open_positions(self) -> list[OpenPosition]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM open_positions WHERE status = 'OPEN' ORDER BY entry_timestamp DESC"
            ).fetchall()
        return [
            OpenPosition(
                position_id=r["position_id"],
                trade_id=r["trade_id"],
                symbol=r["symbol"],
                strategy_name=r["strategy_name"],
                side=OrderSide(r["side"]),
                entry_timestamp=_parse_dt(r["entry_timestamp"]),
                entry_price=r["entry_price"],
                quantity=r["quantity"],
                notional_inr=r["notional_inr"],
                stop_loss=r["stop_loss"],
                target_price=r["target_price"],
                current_price=r["current_price"],
                unrealized_pnl_inr=r["unrealized_pnl_inr"],
                entry_fees_inr=r["entry_fees_inr"],
                entry_slippage_inr=r["entry_slippage_inr"],
                entry_reasoning=r["entry_reasoning"],
                status=TradeStatus(r["status"]),
            )
            for r in rows
        ]

    def close_position_atomically(self, position_id: str, closed_trade: ClosedTrade) -> None:
        """Atomically remove open position and write permanent closed trade record."""
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM open_positions WHERE position_id = ?", (position_id,))
            self._insert_closed_trade_conn(conn, closed_trade)

    def save_closed_trade(self, closed_trade: ClosedTrade) -> None:
        with self.db.transaction() as conn:
            self._insert_closed_trade_conn(conn, closed_trade)

    @staticmethod
    def _insert_closed_trade_conn(conn: sqlite3.Connection, trade: ClosedTrade) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO closed_positions (
                trade_id, symbol, strategy_name, side, entry_timestamp, entry_price,
                quantity, stop_loss, target_price, exit_timestamp, exit_price,
                gross_pnl_inr, fees_inr, slippage_inr, estimated_tds_memo_inr,
                net_pnl_inr, return_pct, trade_status, entry_reasoning, exit_reasoning
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade.trade_id,
                trade.symbol,
                trade.strategy_name,
                trade.side.value,
                _iso(trade.entry_timestamp),
                trade.entry_price,
                trade.quantity,
                trade.stop_loss,
                trade.target_price,
                _iso(trade.exit_timestamp),
                trade.exit_price,
                trade.gross_pnl_inr,
                trade.fees_inr,
                trade.slippage_inr,
                trade.estimated_tds_memo_inr,
                trade.net_pnl_inr,
                trade.return_pct,
                trade.trade_status.value,
                trade.entry_reasoning,
                trade.exit_reasoning,
            ),
        )

    def list_closed_trades(
        self,
        symbol: str | None = None,
        strategy_name: str | None = None,
    ) -> list[ClosedTrade]:
        query = "SELECT * FROM closed_positions WHERE 1=1"
        params: list[Any] = []
        if symbol:
            query += " AND symbol = ?"
            params.append(symbol)
        if strategy_name:
            query += " AND strategy_name = ?"
            params.append(strategy_name)
        query += " ORDER BY exit_timestamp DESC"
        with self.db.transaction() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            ClosedTrade(
                trade_id=r["trade_id"],
                symbol=r["symbol"],
                strategy_name=r["strategy_name"],
                side=OrderSide(r["side"]),
                entry_timestamp=_parse_dt(r["entry_timestamp"]),
                entry_price=r["entry_price"],
                quantity=r["quantity"],
                stop_loss=r["stop_loss"],
                target_price=r["target_price"],
                exit_timestamp=_parse_dt(r["exit_timestamp"]),
                exit_price=r["exit_price"],
                gross_pnl_inr=r["gross_pnl_inr"],
                fees_inr=r["fees_inr"],
                slippage_inr=r["slippage_inr"],
                estimated_tds_memo_inr=r["estimated_tds_memo_inr"],
                net_pnl_inr=r["net_pnl_inr"],
                return_pct=r["return_pct"],
                trade_status=TradeStatus(r["trade_status"]),
                entry_reasoning=r["entry_reasoning"],
                exit_reasoning=r["exit_reasoning"],
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 9. Trade Execution Logs
    # -----------------------------------------------------------------------

    def log_execution(self, log: TradeExecutionLog) -> bool:
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO trade_execution_logs (
                    log_id, client_order_id, signal_hash, trade_id, symbol, strategy_name,
                    order_type, side, requested_price, executed_price, quantity,
                    fee_inr, slippage_inr, status, rejection_reason, executed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    log.log_id,
                    log.client_order_id,
                    log.signal_hash,
                    log.trade_id,
                    log.symbol,
                    log.strategy_name,
                    log.order_type.value,
                    log.side.value,
                    log.requested_price,
                    log.executed_price,
                    log.quantity,
                    log.fee_inr,
                    log.slippage_inr,
                    log.status,
                    log.rejection_reason,
                    _iso(log.executed_at),
                ),
            )
            return cursor.rowcount > 0

    def has_executed_signal_hash(self, signal_hash: str) -> bool:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT 1 FROM trade_execution_logs WHERE signal_hash = ? AND status = 'FILLED' LIMIT 1",
                (signal_hash,),
            ).fetchone()
        return row is not None

    def list_execution_logs(self, limit: int = 100) -> list[TradeExecutionLog]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM trade_execution_logs ORDER BY executed_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            TradeExecutionLog(
                log_id=r["log_id"],
                client_order_id=r["client_order_id"],
                signal_hash=r["signal_hash"],
                trade_id=r["trade_id"],
                symbol=r["symbol"],
                strategy_name=r["strategy_name"],
                order_type=OrderType(r["order_type"]),
                side=OrderSide(r["side"]),
                requested_price=r["requested_price"],
                executed_price=r["executed_price"],
                quantity=r["quantity"],
                fee_inr=r["fee_inr"],
                slippage_inr=r["slippage_inr"],
                status=r["status"],
                rejection_reason=r["rejection_reason"],
                executed_at=_parse_dt(r["executed_at"]),
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 10. Portfolio Snapshots
    # -----------------------------------------------------------------------

    def save_portfolio_snapshot(self, snapshot: PortfolioSnapshot) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO portfolio_snapshots (
                    snapshot_id, timestamp, starting_capital_inr, cash_balance_inr,
                    positions_value_inr, total_equity_inr, realized_pnl_inr,
                    unrealized_pnl_inr, drawdown_pct, open_positions_count,
                    kill_switch_active, kill_switch_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.snapshot_id,
                    _iso(snapshot.timestamp),
                    snapshot.starting_capital_inr,
                    snapshot.cash_balance_inr,
                    snapshot.positions_value_inr,
                    snapshot.total_equity_inr,
                    snapshot.realized_pnl_inr,
                    snapshot.unrealized_pnl_inr,
                    snapshot.drawdown_pct,
                    snapshot.open_positions_count,
                    1 if snapshot.kill_switch_active else 0,
                    snapshot.kill_switch_reason,
                ),
            )

    def get_latest_portfolio_snapshot(self) -> PortfolioSnapshot | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM portfolio_snapshots ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return PortfolioSnapshot(
            snapshot_id=row["snapshot_id"],
            timestamp=_parse_dt(row["timestamp"]),
            starting_capital_inr=row["starting_capital_inr"],
            cash_balance_inr=row["cash_balance_inr"],
            positions_value_inr=row["positions_value_inr"],
            total_equity_inr=row["total_equity_inr"],
            realized_pnl_inr=row["realized_pnl_inr"],
            unrealized_pnl_inr=row["unrealized_pnl_inr"],
            drawdown_pct=row["drawdown_pct"],
            open_positions_count=row["open_positions_count"],
            kill_switch_active=bool(row["kill_switch_active"]),
            kill_switch_reason=row["kill_switch_reason"],
        )

    def list_portfolio_snapshots(self, limit: int = 365) -> list[PortfolioSnapshot]:
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM portfolio_snapshots ORDER BY timestamp ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            PortfolioSnapshot(
                snapshot_id=r["snapshot_id"],
                timestamp=_parse_dt(r["timestamp"]),
                starting_capital_inr=r["starting_capital_inr"],
                cash_balance_inr=r["cash_balance_inr"],
                positions_value_inr=r["positions_value_inr"],
                total_equity_inr=r["total_equity_inr"],
                realized_pnl_inr=r["realized_pnl_inr"],
                unrealized_pnl_inr=r["unrealized_pnl_inr"],
                drawdown_pct=r["drawdown_pct"],
                open_positions_count=r["open_positions_count"],
                kill_switch_active=bool(r["kill_switch_active"]),
                kill_switch_reason=r["kill_switch_reason"],
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 11 & 12. Daily & Weekly Reports
    # -----------------------------------------------------------------------

    def upsert_daily_report(self, report: DailyReportRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO daily_reports (
                    report_date, market_regime, top_coins_json, summary_md_path,
                    metrics_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(report_date) DO UPDATE SET
                    market_regime = excluded.market_regime,
                    top_coins_json = excluded.top_coins_json,
                    summary_md_path = excluded.summary_md_path,
                    metrics_json = excluded.metrics_json,
                    created_at = excluded.created_at
                """,
                (
                    report.report_date,
                    report.market_regime.value,
                    json.dumps(report.top_coins),
                    report.summary_md_path,
                    json.dumps(report.metrics),
                    _iso(report.created_at),
                ),
            )

    def get_daily_report(self, report_date: str) -> DailyReportRecord | None:
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM daily_reports WHERE report_date = ?",
                (report_date,),
            ).fetchone()
        if row is None:
            return None
        return DailyReportRecord(
            report_date=row["report_date"],
            market_regime=MarketRegime(row["market_regime"]),
            top_coins=json.loads(row["top_coins_json"]),
            summary_md_path=row["summary_md_path"],
            metrics=json.loads(row["metrics_json"]),
            created_at=_parse_dt(row["created_at"]),
        )

    def upsert_weekly_report(self, report: WeeklyReportRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO weekly_reports (
                    iso_week, start_date, end_date, starting_balance_inr, ending_balance_inr,
                    total_pnl_inr, profitable_trades, losing_trades, best_strategy,
                    worst_strategy, max_drawdown_pct, validation_decisions_json,
                    lessons_learned_json, next_week_priorities_json, report_md_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(iso_week) DO UPDATE SET
                    ending_balance_inr = excluded.ending_balance_inr,
                    total_pnl_inr = excluded.total_pnl_inr,
                    profitable_trades = excluded.profitable_trades,
                    losing_trades = excluded.losing_trades,
                    best_strategy = excluded.best_strategy,
                    worst_strategy = excluded.worst_strategy,
                    max_drawdown_pct = excluded.max_drawdown_pct,
                    validation_decisions_json = excluded.validation_decisions_json,
                    lessons_learned_json = excluded.lessons_learned_json,
                    next_week_priorities_json = excluded.next_week_priorities_json,
                    report_md_path = excluded.report_md_path,
                    created_at = excluded.created_at
                """,
                (
                    report.iso_week,
                    report.start_date,
                    report.end_date,
                    report.starting_balance_inr,
                    report.ending_balance_inr,
                    report.total_pnl_inr,
                    report.profitable_trades,
                    report.losing_trades,
                    report.best_strategy,
                    report.worst_strategy,
                    report.max_drawdown_pct,
                    json.dumps(report.validation_decisions),
                    json.dumps(report.lessons_learned),
                    json.dumps(report.next_week_priorities),
                    report.report_md_path,
                    _iso(report.created_at),
                ),
            )

    def list_weekly_reports(self) -> list[WeeklyReportRecord]:
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT * FROM weekly_reports ORDER BY iso_week DESC").fetchall()
        return [
            WeeklyReportRecord(
                iso_week=r["iso_week"],
                start_date=r["start_date"],
                end_date=r["end_date"],
                starting_balance_inr=r["starting_balance_inr"],
                ending_balance_inr=r["ending_balance_inr"],
                total_pnl_inr=r["total_pnl_inr"],
                profitable_trades=r["profitable_trades"],
                losing_trades=r["losing_trades"],
                best_strategy=r["best_strategy"],
                worst_strategy=r["worst_strategy"],
                max_drawdown_pct=r["max_drawdown_pct"],
                validation_decisions=json.loads(r["validation_decisions_json"]),
                lessons_learned=json.loads(r["lessons_learned_json"]),
                next_week_priorities=json.loads(r["next_week_priorities_json"]),
                report_md_path=r["report_md_path"],
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]

    # -----------------------------------------------------------------------
    # 13. Agent Decisions
    # -----------------------------------------------------------------------

    def save_agent_decision(self, record: AgentDecisionRecord) -> None:
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO agent_decisions (
                    decision_id, run_id, symbol, agent_name, decision, confidence,
                    disagreement_flag, disagreement_details, reasoning, evidence_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.decision_id,
                    record.run_id,
                    record.symbol,
                    record.agent_name,
                    record.decision,
                    record.confidence,
                    1 if record.disagreement_flag else 0,
                    record.disagreement_details,
                    record.reasoning,
                    json.dumps(record.evidence),
                    _iso(record.created_at),
                ),
            )

    def list_agent_decisions(self, run_id: str | None = None, limit: int = 100) -> list[AgentDecisionRecord]:
        query = "SELECT * FROM agent_decisions"
        params: list[Any] = []
        if run_id:
            query += " WHERE run_id = ?"
            params.append(run_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.db.transaction() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            AgentDecisionRecord(
                decision_id=r["decision_id"],
                run_id=r["run_id"],
                symbol=r["symbol"],
                agent_name=r["agent_name"],
                decision=r["decision"],
                confidence=r["confidence"],
                disagreement_flag=bool(r["disagreement_flag"]),
                disagreement_details=r["disagreement_details"],
                reasoning=r["reasoning"],
                evidence=json.loads(r["evidence_json"]),
                created_at=_parse_dt(r["created_at"]),
            )
            for r in rows
        ]
