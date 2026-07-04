"""Pydantic schema for the structured LLM output."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class Intent(str, Enum):
    PURCHASE = "purchase"          # آماده خرید
    PRICE_INQUIRY = "price_inquiry"  # قیمت‌گیری
    COMPARISON = "comparison"      # مقایسه با رقبا
    COMPLAINT = "complaint"        # شکایت
    SUPPORT = "support"            # پشتیبانی/سؤال فنی
    OTHER = "other"


class IntentAnalysis(BaseModel):
    """Structured verdict for a single customer message."""

    sentiment: Sentiment
    intent: Intent
    purchase_probability: float = Field(
        ge=0.0, le=1.0,
        description="Estimated conversion probability (0..1)",
    )
    urgency: int = Field(ge=1, le=5, description="How urgent the customer is (1..5)")
    reasoning: str = Field(description="Short Persian explanation of the verdict")

    @classmethod
    def json_schema_for_prompt(cls) -> str:
        """Compact schema string embedded in the prompt."""
        return (
            '{"sentiment": "positive|neutral|negative", '
            '"intent": "purchase|price_inquiry|comparison|complaint|support|other", '
            '"purchase_probability": 0.0, '
            '"urgency": 1, '
            '"reasoning": "دلیل کوتاه به فارسی"}'
        )
