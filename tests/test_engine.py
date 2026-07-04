import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sales_intent.engine import IntentEngine, LLMProvider
from sales_intent.schema import Intent, IntentAnalysis, Sentiment

VALID_JSON = (
    '{"sentiment": "positive", "intent": "purchase", '
    '"purchase_probability": 0.85, "urgency": 4, "reasoning": "آماده خرید است"}'
)


class FakeProvider(LLMProvider):
    """Deterministic provider for testing engine plumbing without a model."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages):
        self.calls.append(messages)
        return self.responses.pop(0)


def test_valid_response_parsed():
    engine = IntentEngine(FakeProvider([VALID_JSON]))
    result = engine.analyze("اين گوشی موجوده؟")
    assert result.sentiment is Sentiment.POSITIVE
    assert result.intent is Intent.PURCHASE
    assert result.purchase_probability == 0.85


def test_input_is_normalized_before_prompting():
    provider = FakeProvider([VALID_JSON])
    IntentEngine(provider).analyze("<p>اين گوشی 😡 موجوده؟</p>")
    user_message = provider.calls[0][-1]["content"]
    assert user_message == "این گوشی موجوده؟"


def test_repair_retry_on_invalid_json():
    provider = FakeProvider(["این یک متن آزاد است", VALID_JSON])
    result = IntentEngine(provider).analyze("سلام")
    assert isinstance(result, IntentAnalysis)
    assert len(provider.calls) == 2
    # repair turn contains the bad output and an error notice
    assert provider.calls[1][-2]["content"] == "این یک متن آزاد است"


def test_out_of_range_probability_rejected_then_repaired():
    bad = VALID_JSON.replace("0.85", "1.7")
    provider = FakeProvider([bad, VALID_JSON])
    result = IntentEngine(provider).analyze("سلام")
    assert result.purchase_probability == 0.85


def test_gives_up_after_max_retries():
    provider = FakeProvider(["junk", "junk", "junk"])
    with pytest.raises(RuntimeError):
        IntentEngine(provider, max_retries=2).analyze("سلام")
