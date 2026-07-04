# Persian Sales Intent Analyzer | تحلیل‌گر نیت خرید مشتریان فارسی‌زبان

Turn messy Persian customer messages into **structured, machine-readable sales intelligence** using a local LLM.

```
"سلامممم 🙏 اين گوشی موجوده؟ همين امروز ميخوامش!"
                     │
                     ▼
{
  "sentiment": "positive",
  "intent": "purchase",
  "purchase_probability": 0.9,
  "urgency": 4,
  "reasoning": "پرسش از موجودی با قید امروز، نشانه آمادگی خرید فوری است."
}
```

## Why this project?

Sales teams receive floods of Persian text messages. Deciding which one is a **hot lead** and which is a complaint is slow when done by hand. This project treats an LLM as a *reliable software component* — not a chatbot — with controlled input, controlled behavior, and controlled output:

| Layer | Module | Responsibility |
|---|---|---|
| 1. Normalization | `src/sales_intent/normalizer.py` | Persian-specific cleanup: Arabic→Persian chars, ZWNJ (نیم‌فاصله) fixes, HTML/emoji stripping, elongation collapse |
| 2. Schema | `src/sales_intent/schema.py` | Pydantic-enforced output structure with range validation |
| 3. Prompting | `src/sales_intent/prompts.py` | Guided Chain-of-Thought rubric + few-shot calibration anchors |
| 4. Engine | `src/sales_intent/engine.py` | Temperature-0 LLM calls, JSON validation, **self-repair retry loop** |
| 5. Service | `api/app.py` | FastAPI REST endpoint, ready for n8n / CRM integration |

## Quick start

```bash
# 1. Install a local model (free, private)
ollama pull qwen2.5:7b

# 2. Install the package
python -m venv .venv && source .venv/bin/activate
pip install -e ".[api,analysis,dev]"

# 3. Analyze one message
python -m sales_intent.cli "این لپ‌تاپ موجوده؟ فردا لازمش دارم"

# 4. Or run the full persona benchmark (7 customer archetypes)
python examples/run_batch.py
```

### REST API (for n8n / automation)

```bash
uvicorn api.app:app --port 8000
curl -X POST localhost:8000/analyze -H 'Content-Type: application/json' \
     -d '{"text": "قیمت این یخچال چنده؟"}'
```

A ready-made n8n workflow (`examples/n8n_workflow.json`) routes messages with `purchase_probability >= 0.7` to the sales team and everything else to the support queue — import it directly into n8n.

## Key engineering ideas

- **Provider pattern** — the engine depends on an abstract `LLMProvider`; swap Ollama for any OpenAI-compatible API with one line. Tests inject a deterministic `FakeProvider`.
- **Deterministic inference** — `temperature=0, seed=42` so identical inputs give identical outputs; the system is unit-testable.
- **Schema self-repair** — invalid model output is fed back with the validation error so the model can fix itself (the same trick libraries like Instructor use, implemented transparently here).
- **Persian-first preprocessing** — half-space (ZWNJ) repair for «می» prefixes and «ها/ترین» suffixes, Arabic character unification, and elongation collapse («سلامممم» → «سلامم»).

## Results

Seven deliberately-messy customer personas (emoji, HTML, Arabic chars, urgency):

![Purchase probability per persona](outputs/probabilities.png)

The ranking matches human intuition: ready-to-buy and technical-detail customers score highest, complainers near zero, bare price-checkers in the middle. Full run in `outputs/results.csv`.

## Tests

```bash
pytest tests/ -v
```

13 tests cover the normalizer steps and the engine's validation/repair behavior — no live model needed.

## Full report

A complete educational write-up (architecture, prompt design rationale, evaluation) in Persian: [`report/report.pdf`](report/report.pdf).

## License

MIT
