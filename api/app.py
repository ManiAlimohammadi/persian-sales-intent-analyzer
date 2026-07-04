"""FastAPI service exposing the analyzer over HTTP.

Designed to slot into automation tools (e.g. an n8n HTTP Request node):
POST /analyze with {"text": "..."} returns the structured verdict.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from sales_intent import IntentAnalysis, IntentEngine, OllamaProvider

app = FastAPI(
    title="Persian Sales Intent Analyzer",
    description="تحلیل نیت خرید مشتری از پیام فارسی با خروجی ساختاریافته",
    version="1.0.0",
)

engine = IntentEngine(
    OllamaProvider(
        model=os.environ.get("SIA_MODEL", "qwen2.5:7b"),
        base_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
    )
)


class AnalyzeRequest(BaseModel):
    text: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=IntentAnalysis)
def analyze(request: AnalyzeRequest) -> IntentAnalysis:
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    try:
        return engine.analyze(request.text)
    except Exception as exc:  # surface LLM failures as 502, not 500
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}") from exc
