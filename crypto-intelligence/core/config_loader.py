"""Validated YAML + Environment configuration loader with hard PAPER_ONLY and Isolated <=2x locks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_project_root() -> Path:
    """Resolve the `crypto-intelligence/` directory root."""
    return Path(__file__).resolve().parent.parent


class EnvCredentials(BaseSettings):
    """Environment-sourced secrets and runtime overrides (never hardcoded or committed)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    trading_mode: str = Field(default="PAPER_ONLY", alias="TRADING_MODE")
    coinswitch_api_key: str | None = Field(default=None, alias="COINSWITCH_API_KEY")
    coinswitch_secret_key: str | None = Field(default=None, alias="COINSWITCH_SECRET_KEY")
    coinswitch_exchange: str = Field(default="EXCHANGE_2", alias="COINSWITCH_EXCHANGE")

    llm_provider: str | None = Field(default=None, alias="LLM_PROVIDER")
    llm_model: str | None = Field(default=None, alias="LLM_MODEL")
    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    openai_compat_base_url: str | None = Field(default=None, alias="OPENAI_COMPAT_BASE_URL")
    openai_compat_api_key: str | None = Field(default=None, alias="OPENAI_COMPAT_API_KEY")

    coingecko_api_key: str | None = Field(default=None, alias="COINGECKO_API_KEY")
    cryptopanic_api_key: str | None = Field(default=None, alias="CRYPTOPANIC_API_KEY")
    github_research_token: str | None = Field(default=None, alias="GITHUB_RESEARCH_TOKEN")

    sqlite_db_path: str | None = Field(default=None, alias="SQLITE_DB_PATH")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @model_validator(mode="after")
    def enforce_paper_only_env(self) -> EnvCredentials:
        if self.trading_mode.upper() != "PAPER_ONLY":
            raise ValueError(
                f"Live trading is technically disabled. TRADING_MODE must be 'PAPER_ONLY', got '{self.trading_mode}'."
            )
        return self

    def secret_values(self) -> list[str]:
        """Return non-empty secret strings for automated log redaction."""
        candidates = [
            self.coinswitch_api_key,
            self.coinswitch_secret_key,
            self.gemini_api_key,
            self.openai_compat_api_key,
            self.coingecko_api_key,
            self.cryptopanic_api_key,
            self.github_research_token,
        ]
        return [val for val in candidates if val and len(val) >= 6]


class AppSection(BaseModel):
    name: str
    version: str
    instrument_type: str = "USDT_PERPETUAL_FUTURES"
    trading_mode: str = "PAPER_ONLY"
    live_trading_enabled: bool = False
    timezone: str = "UTC"
    quote_currency: str = "USDT"

    @model_validator(mode="after")
    def enforce_live_trading_disabled(self) -> AppSection:
        if self.live_trading_enabled:
            raise ValueError("Safety violation: live_trading_enabled MUST remain false.")
        if self.trading_mode != "PAPER_ONLY":
            raise ValueError("Safety violation: app.trading_mode MUST remain 'PAPER_ONLY'.")
        return self


class PortfolioSettings(BaseModel):
    starting_capital_usdt: float = Field(default=100.0, gt=0)
    default_maker_fee_pct: float = Field(default=0.0002, ge=0)
    default_taker_fee_pct: float = Field(default=0.0005, ge=0)
    default_slippage_bps: float = Field(default=8.0, ge=0)
    default_funding_rate_8h: float = Field(default=0.0001)
    funding_interval_hours: int = Field(default=8, ge=1)
    maintenance_margin_rate: float = Field(default=0.005, gt=0, lt=0.5)


class MarketDataSettings(BaseModel):
    primary_provider: str = "coinswitch_futures"
    primary_exchange: str = "EXCHANGE_2"
    fallback_provider: str = "binance_futures_public"
    min_avg_daily_volume_usdt: float = Field(default=45_000_000.0, gt=0)
    min_24h_volume_usdt: float = Field(default=45_000_000.0, gt=0)
    max_dynamic_pairs: int = Field(default=5, ge=0)
    max_data_age_seconds: int = Field(default=600, gt=0)
    request_timeout_seconds: float = Field(default=15.0, gt=0)
    max_retries: int = Field(default=4, ge=1)
    timeframes: list[str] = Field(default_factory=lambda: ["15m", "1h", "4h", "1d"])


class LLMSettings(BaseModel):
    provider: str = "rule_based_offline"
    model: str = "gemini-3.5-flash-lite"
    temperature: float = Field(default=0.15, ge=0.0, le=1.0)
    max_output_tokens: int = Field(default=2048, gt=0)
    strict_evidence_grounding: bool = True


class StorageSettings(BaseModel):
    sqlite_db_path: str = "database/paper_trading.db"
    processed_dir: str = "data/processed"
    reports_dir: str = "reports"
    logs_dir: str = "logs"


class RiskCapitalRules(BaseModel):
    starting_capital_usdt: float = Field(default=100.0, gt=0)
    market_type: str = "USDT_PERPETUAL_FUTURES"
    margin_mode: str = "ISOLATED"
    default_leverage: float = Field(default=1.0, ge=1.0, le=2.0)
    max_leverage: float = Field(default=2.0, ge=1.0, le=2.0)
    allow_borrowing: bool = False
    allow_martingale: bool = False
    allow_averaging_down: bool = False
    allow_same_symbol_hedging: bool = False

    @model_validator(mode="after")
    def enforce_isolated_low_leverage(self) -> RiskCapitalRules:
        if self.margin_mode.upper() != "ISOLATED":
            raise ValueError("Risk safety violation: margin_mode MUST be 'ISOLATED' (cross margin disabled).")
        if self.max_leverage > 2.0 or self.default_leverage > self.max_leverage:
            raise ValueError("Risk safety violation: leverage is strictly capped at <= 2.0x.")
        if self.allow_borrowing or self.allow_martingale or self.allow_averaging_down or self.allow_same_symbol_hedging:
            raise ValueError("Risk safety violation: borrowing, martingale, averaging down, and hedging are disabled.")
        return self


class PerTradeRiskRules(BaseModel):
    min_risk_pct: float = Field(default=0.005, gt=0, le=0.02)
    max_risk_pct: float = Field(default=0.01, gt=0, le=0.02)
    max_margin_pct_of_equity: float = Field(default=0.45, gt=0, le=0.5)
    min_risk_reward_ratio: float = Field(default=1.5, ge=1.0)
    default_exchange_min_notional_usdt: float = Field(default=5.0, gt=0)
    liquidation_safety_buffer_pct: float = Field(default=0.05, ge=0.02, le=0.5)
    max_adverse_funding_rate_8h: float = Field(default=0.0008, gt=0, le=0.01)


class PortfolioRiskRules(BaseModel):
    max_concurrent_positions: int = Field(default=2, ge=1, le=2)
    max_positions_per_symbol: int = Field(default=1, ge=1, le=1)
    daily_loss_limit_pct: float = Field(default=0.02, gt=0, le=0.10)
    weekly_loss_limit_pct: float = Field(default=0.05, gt=0, le=0.20)
    max_portfolio_drawdown_pct: float = Field(default=0.10, gt=0, le=0.50)


class KillSwitchRules(BaseModel):
    enabled: bool = True
    auto_trigger_on_daily_limit: bool = True
    auto_trigger_on_weekly_limit: bool = True
    auto_trigger_on_max_drawdown: bool = True
    require_manual_reset: bool = True


class RiskLimitsConfig(BaseModel):
    capital: RiskCapitalRules
    per_trade: PerTradeRiskRules
    portfolio_limits: PortfolioRiskRules
    kill_switch: KillSwitchRules


class StrategyDefinition(BaseModel):
    version: str = "2.0.0"
    enabled: bool = True
    timeframe: str
    allow_short: bool = True
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


class WatchlistCoin(BaseModel):
    symbol: str
    base: str
    quote: str = "USDT"
    sector: str
    coingecko_id: str | None = None
    defillama_slug: str | None = None
    github_repo: str | None = None


class LiquidityFilterConfig(BaseModel):
    min_avg_daily_volume_usdt: float = Field(default=45_000_000.0, gt=0)
    min_24h_volume_usdt: float = Field(default=45_000_000.0, gt=0)
    avg_volume_lookback_days: int = Field(default=7, ge=1, le=30)
    max_dynamic_additions: int = Field(default=5, ge=0, le=20)


class ExclusionsConfig(BaseModel):
    excluded_bases: list[str] = Field(default_factory=list)
    excluded_prefixes: list[str] = Field(default_factory=list)


class WatchlistConfig(BaseModel):
    benchmark_symbols: dict[str, str]
    liquidity_filter: LiquidityFilterConfig = Field(default_factory=LiquidityFilterConfig)
    exclusions: ExclusionsConfig = Field(default_factory=ExclusionsConfig)
    watchlist: list[WatchlistCoin]


class ValidationGatesConfig(BaseModel):
    backtest_gates: dict[str, float | int]
    paper_trading_gates: dict[str, float | int]
    discontinue_thresholds: dict[str, float | int]


class PlatformConfig(BaseModel):
    """Aggregate validated configuration object injected throughout the system."""

    project_root: Path
    app: AppSection
    portfolio: PortfolioSettings
    market_data: MarketDataSettings
    llm: LLMSettings
    storage: StorageSettings
    risk_limits: RiskLimitsConfig
    strategies: dict[str, StrategyDefinition]
    watchlist: WatchlistConfig
    validation_gates: ValidationGatesConfig
    credentials: EnvCredentials

    def resolve_path(self, relative_or_abs: str) -> Path:
        path = Path(relative_or_abs)
        if path.is_absolute():
            return path
        return self.project_root / path

    @property
    def sqlite_path(self) -> Path:
        raw = self.credentials.sqlite_db_path or self.storage.sqlite_db_path
        return self.resolve_path(raw)

    @property
    def has_coinswitch_credentials(self) -> bool:
        return bool(self.credentials.coinswitch_api_key and self.credentials.coinswitch_secret_key)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML configuration must be a mapping: {path}")
    return loaded


def load_config(
    project_root: Path | str | None = None,
    env_file: Path | str | None = None,
) -> PlatformConfig:
    """Load and validate all YAML config files + environment credentials."""
    root = Path(project_root).resolve() if project_root else default_project_root()
    config_dir = root / "config"

    settings_data = _read_yaml(config_dir / "settings.yaml")
    risk_data = _read_yaml(config_dir / "risk_limits.yaml")
    strategies_raw = _read_yaml(config_dir / "strategies.yaml")
    watchlist_data = _read_yaml(config_dir / "watchlist.yaml")
    validation_data = _read_yaml(config_dir / "validation_gates.yaml")

    resolved_env = Path(env_file) if env_file else (root / ".env")
    credentials = EnvCredentials(
        _env_file=resolved_env if resolved_env.exists() else None,  # type: ignore[call-arg]
    )

    llm_section = LLMSettings(**settings_data["llm"])
    if credentials.llm_provider:
        llm_section.provider = credentials.llm_provider
    elif credentials.gemini_api_key:
        llm_section.provider = "gemini"
    elif credentials.openai_compat_base_url and credentials.openai_compat_api_key:
        llm_section.provider = "openai_compatible"
    if credentials.llm_model:
        llm_section.model = credentials.llm_model

    market_section = MarketDataSettings(**settings_data["market_data"])
    if credentials.coinswitch_exchange:
        market_section.primary_exchange = credentials.coinswitch_exchange

    strategies_map = {name: StrategyDefinition(**defn) for name, defn in strategies_raw.get("strategies", {}).items()}
    if len(strategies_map) < 5:
        raise ValueError(f"At least 5 strategies must be configured; found {len(strategies_map)}.")

    return PlatformConfig(
        project_root=root,
        app=AppSection(**settings_data["app"]),
        portfolio=PortfolioSettings(**settings_data["portfolio"]),
        market_data=market_section,
        llm=llm_section,
        storage=StorageSettings(**settings_data["storage"]),
        risk_limits=RiskLimitsConfig(**risk_data),
        strategies=strategies_map,
        watchlist=WatchlistConfig(**watchlist_data),
        validation_gates=ValidationGatesConfig(**validation_data),
        credentials=credentials,
    )
