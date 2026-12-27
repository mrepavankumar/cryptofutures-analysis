"""Abstract base class and typed message helpers for all 9 autonomous platform agents."""

from __future__ import annotations

import logging
import uuid
from typing import Any

from core.config_loader import PlatformConfig
from core.models import AgentDecisionRecord, AgentMessage
from database.repositories import TradingRepository


class BaseAgent:
    """Base contract shared by Agents 1 through 9."""

    agent_name: str = "BaseAgent"

    def __init__(self, config: PlatformConfig, repo: TradingRepository | None = None) -> None:
        self.config = config
        self.repo = repo
        self.logger = logging.getLogger(f"crypto_intelligence.agents.{self.agent_name}")

    def make_message(
        self,
        run_id: str,
        payload: dict[str, Any],
        confidence: float = 1.0,
        data_sources: list[str] | None = None,
        warnings: list[str] | None = None,
    ) -> AgentMessage:
        return AgentMessage(
            run_id=run_id,
            agent_name=self.agent_name,
            confidence=max(0.0, min(1.0, confidence)),
            data_sources=data_sources or [],
            warnings=warnings or [],
            payload=payload,
        )

    def record_decision(
        self,
        run_id: str,
        symbol: str,
        decision: str,
        reasoning: str,
        confidence: float = 1.0,
        disagreement_flag: bool = False,
        disagreement_details: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> AgentDecisionRecord:
        record = AgentDecisionRecord(
            decision_id=f"dec-{uuid.uuid4().hex[:14]}",
            run_id=run_id,
            symbol=symbol.upper(),
            agent_name=self.agent_name,
            decision=decision,
            confidence=max(0.0, min(1.0, confidence)),
            disagreement_flag=disagreement_flag,
            disagreement_details=disagreement_details,
            reasoning=reasoning,
            evidence=evidence or {},
        )
        if self.repo is not None:
            self.repo.save_agent_decision(record)
        return record
