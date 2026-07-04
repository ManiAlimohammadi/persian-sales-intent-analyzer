"""LLM engine with pluggable providers (Ollama / OpenAI-compatible).

Temperature is pinned to 0 so identical inputs give deterministic,
testable outputs. The engine validates every response against the
Pydantic schema and retries with an error-repair prompt on failure.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod

import httpx
from pydantic import ValidationError

from .normalizer import PersianNormalizer
from .prompts import build_messages
from .schema import IntentAnalysis

logger = logging.getLogger(__name__)

JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


class LLMProvider(ABC):
    """Minimal chat interface every backend must implement."""

    @abstractmethod
    def chat(self, messages: list[dict[str, str]]) -> str: ...


class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def chat(self, messages: list[dict[str, str]]) -> str:
        response = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": messages,
                "stream": False,
                "format": "json",  # Ollama-native JSON mode
                "options": {"temperature": 0, "seed": 42},
            },
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["message"]["content"]


class OpenAICompatibleProvider(LLMProvider):
    """Works with OpenAI, or any OpenAI-compatible endpoint (e.g. gateways)."""

    def __init__(self, model: str, api_key: str, base_url: str = "https://api.openai.com/v1"):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

    def chat(self, messages: list[dict[str, str]]) -> str:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": messages,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]


class IntentEngine:
    """Normalize -> prompt -> LLM -> validate, with schema-repair retry."""

    def __init__(self, provider: LLMProvider, max_retries: int = 2):
        self.provider = provider
        self.normalizer = PersianNormalizer()
        self.max_retries = max_retries

    def analyze(self, raw_text: str) -> IntentAnalysis:
        clean = self.normalizer.normalize(raw_text)
        messages = build_messages(clean)
        last_error: Exception | None = None

        for attempt in range(1 + self.max_retries):
            raw = self.provider.chat(messages)
            try:
                return self._parse(raw)
            except (ValidationError, ValueError) as exc:
                last_error = exc
                logger.warning("attempt %d: invalid output (%s), retrying", attempt + 1, exc)
                # feed the bad output + error back so the model can repair it
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {
                        "role": "user",
                        "content": (
                            "خروجی قبلی نامعتبر بود: "
                            f"{exc}\n"
                            "فقط یک JSON معتبر مطابق ساختار خواسته‌شده برگردان."
                        ),
                    },
                ]
        raise RuntimeError(f"LLM failed to produce valid output: {last_error}")

    @staticmethod
    def _parse(raw: str) -> IntentAnalysis:
        match = JSON_BLOCK_RE.search(raw)
        if not match:
            raise ValueError("no JSON object found in model output")
        return IntentAnalysis(**json.loads(match.group(0)))
