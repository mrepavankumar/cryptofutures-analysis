"""Configurable LLM synthesis client with Gemini, OpenAI-compatible, and deterministic offline fallback.

SAFETY & ANTI-FABRICATION RULE:
  - LLMs NEVER invent prices, tokenomics, unlock cliffs, or news citations.
  - All quantitative indicators, risk limits, and trade sizing are computed deterministically.
  - LLMs only synthesize structured explanations from verified evidence dicts, and gracefully
    fall back to deterministic rule-based narratives whenever API keys are absent or unavailable.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from typing import Any

import httpx

from core.config_loader import PlatformConfig

logger = logging.getLogger("crypto_intelligence.llm_client")

STRICT_SYSTEM_INSTRUCTION = (
    "You are an institutional crypto futures research assistant for a PAPER-ONLY trading system. "
    "STRICT RULES: "
    "1) Rely ONLY on the verified JSON evidence provided in the prompt. "
    "2) NEVER fabricate prices, volumes, token unlock dates, news headlines, or backtest numbers. "
    "3) If a field says DATA_UNAVAILABLE or null, state clearly that the data is unavailable. "
    "4) NEVER promise profitability or guaranteed returns; prioritize risk awareness and transparency. "
    "5) Keep summaries concise, factual, and denominated strictly in USDT."
)


class BaseLLMClient(ABC):
    """Abstract interface for research/report narrative synthesis."""

    provider_name: str = "base"

    @abstractmethod
    def synthesize(self, task_prompt: str, evidence: dict[str, Any], fallback_text: str) -> str:
        """Return a grounded concise narrative, or `fallback_text` if unavailable."""


class RuleBasedOfflineLLMClient(BaseLLMClient):
    """Deterministic zero-network fallback returning verified structured prose."""

    provider_name: str = "rule_based_offline"

    def synthesize(self, task_prompt: str, evidence: dict[str, Any], fallback_text: str) -> str:
        return fallback_text


class GeminiLLMClient(BaseLLMClient):
    """Google Gemini API client using the official `google-genai` SDK with safe fallback."""

    provider_name: str = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.15,
        max_output_tokens: int = 1024,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens

    def synthesize(self, task_prompt: str, evidence: dict[str, Any], fallback_text: str) -> str:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self._api_key)
            prompt = f"{task_prompt}\n\nVERIFIED_EVIDENCE_JSON:\n{json.dumps(evidence, default=str, indent=2)[:12000]}"
            response = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=STRICT_SYSTEM_INSTRUCTION,
                    temperature=self._temperature,
                    max_output_tokens=self._max_output_tokens,
                ),
            )
            text = (response.text or "").strip()
            return text if text else fallback_text
        except Exception as exc:
            logger.warning("Gemini LLM synthesis unavailable (%s); using deterministic summary.", exc)
            return fallback_text


class OpenAICompatibleLLMClient(BaseLLMClient):
    """OpenAI-compatible Chat Completions endpoint client with safe offline fallback."""

    provider_name: str = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.15,
        max_output_tokens: int = 1024,
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._max_output_tokens = max_output_tokens
        self._timeout = timeout_seconds
        self._transport = transport

    def synthesize(self, task_prompt: str, evidence: dict[str, Any], fallback_text: str) -> str:
        try:
            prompt = f"{task_prompt}\n\nVERIFIED_EVIDENCE_JSON:\n{json.dumps(evidence, default=str, indent=2)[:12000]}"
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                resp = client.post(
                    f"{self._base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._model,
                        "temperature": self._temperature,
                        "max_tokens": self._max_output_tokens,
                        "messages": [
                            {"role": "system", "content": STRICT_SYSTEM_INSTRUCTION},
                            {"role": "user", "content": prompt},
                        ],
                    },
                )
            if resp.status_code >= 400:
                logger.warning("OpenAI-compatible LLM returned HTTP %d; using fallback.", resp.status_code)
                return fallback_text
            data = resp.json()
            choices = data.get("choices", [])
            if choices and isinstance(choices[0], dict):
                content = str(choices[0].get("message", {}).get("content") or "").strip()
                if content:
                    return content
            return fallback_text
        except Exception as exc:
            logger.warning("OpenAI-compatible LLM synthesis failed (%s); using deterministic summary.", exc)
            return fallback_text


def build_llm_client(config: PlatformConfig) -> BaseLLMClient:
    """Instantiate the configured LLM provider, gracefully defaulting to offline deterministic mode."""
    provider = config.llm.provider.lower().strip()
    if provider == "gemini" and config.credentials.gemini_api_key:
        return GeminiLLMClient(
            api_key=config.credentials.gemini_api_key,
            model=config.llm.model,
            temperature=config.llm.temperature,
            max_output_tokens=config.llm.max_output_tokens,
        )
    if (
        provider == "openai_compatible"
        and config.credentials.openai_compat_base_url
        and config.credentials.openai_compat_api_key
    ):
        return OpenAICompatibleLLMClient(
            base_url=config.credentials.openai_compat_base_url,
            api_key=config.credentials.openai_compat_api_key,
            model=config.llm.model,
            temperature=config.llm.temperature,
            max_output_tokens=config.llm.max_output_tokens,
        )
    if provider != "rule_based_offline":
        logger.info("LLM provider '%s' missing credentials; falling back to rule_based_offline.", provider)
    return RuleBasedOfflineLLMClient()
