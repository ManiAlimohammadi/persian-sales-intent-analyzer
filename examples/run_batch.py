"""Batch demo: analyze a set of realistic customer personas and report results.

Outputs a pandas DataFrame (also saved to outputs/results.csv) and a
purchase-probability chart (outputs/probabilities.png).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sales_intent import IntentEngine, OllamaProvider  # noqa: E402

# (persona, raw message) — deliberately messy: Arabic chars, emoji, elongation, HTML
TEST_CASES = [
    ("مشتری آماده خرید", "سلام. اين گوشی سامسونگ A54 موجوده؟ همين امروز ميخوام بخرمش، ارسال فوری داريد؟"),
    ("مشتری عجول", "سلامممم 🙏🙏 فورییییی جواب بدید، کفش سایز ۴۳ دارید؟ تا شب لازمش دارم!!!"),
    ("مشتری قیمت‌گیر", "قیمت این یخچال چنده؟"),
    ("مشتری شکاک/مقایسه‌گر", "این مدل بهتره یا اونی که دیجی‌کالا میفروشه؟ نظرات اونجا بهتر بود، هنوز دودلم."),
    ("مشتری ناراضی", "<p>سفارش قبلی من داغون رسید 😡 پولمو پس بدید، دیگه از شما خرید نمیکنم</p>"),
    ("مشتری فنی", "باتری این لپ‌تاپ چند سلوله؟ گارانتیش چند ماهه و پورت HDMI داره؟"),
    ("مشتری سرگردان", "چیزای دیگه هم دارید؟ فقط داشتم نگاه میکردم"),
]


def main() -> None:
    engine = IntentEngine(OllamaProvider())
    rows = []
    for persona, message in TEST_CASES:
        print(f"→ {persona} ...", flush=True)
        result = engine.analyze(message)
        rows.append({
            "persona": persona,
            "message": message[:60],
            "sentiment": result.sentiment.value,
            "intent": result.intent.value,
            "purchase_probability": result.purchase_probability,
            "urgency": result.urgency,
            "reasoning": result.reasoning,
        })

    df = pd.DataFrame(rows)
    out_dir = Path(__file__).resolve().parents[1] / "outputs"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "results.csv", index=False)

    pd.set_option("display.max_colwidth", 50)
    print("\n" + df.drop(columns=["message"]).to_string(index=False))

    plot(df, out_dir)


def plot(df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # register Vazirmatn if present (variable-font file isn't auto-discovered)
    for font_path in Path.home().glob("Library/Fonts/Vazirmatn*.ttf"):
        font_manager.fontManager.addfont(str(font_path))

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    order = df.sort_values("purchase_probability")
    colors = ["#B42318" if p < 0.3 else "#B54708" if p < 0.6 else "#067647"
              for p in order["purchase_probability"]]
    ax.barh(range(len(order)), order["purchase_probability"], color=colors)
    ax.set_yticks(range(len(order)))
    # Persian text needs bidi reshaping for matplotlib; fall back to persona index
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        labels = [get_display(arabic_reshaper.reshape(p)) for p in order["persona"]]
    except ImportError:
        labels = list(order["persona"])
    ax.set_yticklabels(labels, fontfamily="Vazirmatn", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Purchase probability")
    ax.set_title("Predicted conversion probability per customer persona")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "probabilities.png")
    print(f"\nChart saved: {out_dir / 'probabilities.png'}")


if __name__ == "__main__":
    main()
