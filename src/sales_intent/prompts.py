"""Prompt engineering: system role, CoT scoring rubric, and few-shot examples."""

from __future__ import annotations

from .schema import IntentAnalysis

SYSTEM_PROMPT = f"""تو یک تحلیل‌گر خبره رفتار مشتریان فروشگاه اینترنتی هستی.
وظیفه: پیام فارسی مشتری را تحلیل کن و احتمال تبدیل به خرید (Conversion Probability) را تخمین بزن.

مراحل تحلیل (قدم‌به‌قدم فکر کن، ولی فقط JSON نهایی را خروجی بده):
1. لحن پیام را مشخص کن (مثبت/خنثی/منفی).
2. نیت اصلی را تشخیص بده (خرید، قیمت‌گیری، مقایسه، شکایت، پشتیبانی، سایر).
3. طبق معیارهای زیر احتمال خرید را بین ۰ و ۱ نمره بده.
4. فوریت مشتری را از ۱ تا ۵ تعیین کن.

معیارهای امتیازدهی:
- درخواست جزئیات فنی، موجودی، رنگ/سایز، یا نحوه ارسال → احتمال بالا (۰.۷ تا ۰.۹۵)
- قید زمانی («همین امروز»، «فوری») → احتمال و فوریت بالاتر
- پرسش کلی قیمت بدون نشانه دیگر → احتمال متوسط (۰.۴ تا ۰.۶)
- مقایسه با رقبا یا تردید → احتمال پایین‌تر (۰.۲ تا ۰.۴)
- شکایت از خرید قبلی → احتمال خرید مجدد پایین (۰.۰ تا ۰.۲) مگر اینکه دنبال جایگزین باشد

خروجی باید دقیقاً یک JSON با این ساختار باشد و هیچ متن دیگری ننویس:
{IntentAnalysis.json_schema_for_prompt()}
"""

# (message, expected-json) pairs shown to the model as calibration anchors
FEW_SHOTS: list[tuple[str, str]] = [
    (
        "سلام، این گوشی رنگ مشکی موجوده؟ اگه امروز سفارش بدم کی می‌رسه؟",
        '{"sentiment": "positive", "intent": "purchase", '
        '"purchase_probability": 0.9, "urgency": 4, '
        '"reasoning": "پرسش از موجودی و زمان ارسال با قید امروز، نشانه آمادگی خرید فوری است."}',
    ),
    (
        "قیمت این لپ‌تاپ چنده؟",
        '{"sentiment": "neutral", "intent": "price_inquiry", '
        '"purchase_probability": 0.5, "urgency": 2, '
        '"reasoning": "فقط پرسش کلی قیمت بدون نشانه دیگری از تصمیم خرید."}',
    ),
    (
        "این مدل بهتره یا مدلی که فروشگاه X می‌فروشه؟ هنوز مطمئن نیستم.",
        '{"sentiment": "neutral", "intent": "comparison", '
        '"purchase_probability": 0.3, "urgency": 1, '
        '"reasoning": "مشتری در حال مقایسه با رقیب است و صریحاً ابراز تردید کرده."}',
    ),
    (
        "سفارش قبلیم خراب رسید، دیگه از شما خرید نمی‌کنم!",
        '{"sentiment": "negative", "intent": "complaint", '
        '"purchase_probability": 0.05, "urgency": 3, '
        '"reasoning": "شکایت از خرید قبلی همراه با اعلام قطع خرید، احتمال تبدیل تقریباً صفر."}',
    ),
]


def build_messages(user_text: str) -> list[dict[str, str]]:
    """Chat messages: system rubric + few-shot pairs + the real message."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot_in, shot_out in FEW_SHOTS:
        messages.append({"role": "user", "content": shot_in})
        messages.append({"role": "assistant", "content": shot_out})
    messages.append({"role": "user", "content": user_text})
    return messages
