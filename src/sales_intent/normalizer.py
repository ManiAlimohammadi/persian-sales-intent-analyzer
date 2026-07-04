"""Persian text normalization pipeline.

Cleans raw customer messages before they reach the LLM:
Arabic->Persian character mapping, digit unification, ZWNJ (half-space)
fixes, HTML stripping, emoji removal, and elongation collapse
("سلامممم" -> "سلامم").
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

# Arabic characters that have distinct Persian forms
ARABIC_TO_PERSIAN = str.maketrans({
    "ي": "ی",
    "ك": "ک",
    "ة": "ه",
    "ؤ": "و",
    "إ": "ا",
    "أ": "ا",
    "ٱ": "ا",
})

ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹"
DIGIT_MAP = str.maketrans(ARABIC_DIGITS, PERSIAN_DIGITS)

HTML_TAG_RE = re.compile(r"<[^>]+>")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"  # symbols, emoticons, transport, supplemental
    "\U00002700-\U000027BF"  # dingbats
    "\U0001F1E6-\U0001F1FF"  # flags
    "\U00002600-\U000026FF"  # misc symbols
    "️"                 # variation selector
    "]+",
)
# 3+ repeats of the same letter collapse to 2 (keeps legit doubles like "سلامم")
ELONGATION_RE = re.compile(r"(\S)\1{2,}")
DIACRITICS_RE = re.compile(r"[ً-ْٰـ]")  # harakat + tatweel
MULTISPACE_RE = re.compile(r"[ \t]+")

# Common suffixes that should attach with ZWNJ instead of a space
ZWNJ = "‌"
SUFFIX_ZWNJ_RE = re.compile(
    r"(\S)\s+(می|نمی)\s+(?=\S)"  # "می خوام" -> "می‌خوام" handled below
)
MI_PREFIX_RE = re.compile(r"\b(ن?می)\s+(?=[؀-ۿ])")
HA_SUFFIX_RE = re.compile(r"([؀-ۿ]{2,})\s+(ها|های|هایی|تر|ترین)\b")


@dataclass
class NormalizationReport:
    """What the normalizer changed — useful for logging and the report."""

    original: str
    normalized: str
    steps: list[str] = field(default_factory=list)


class PersianNormalizer:
    """Composable, dependency-free Persian normalizer.

    Each step is a named method so the pipeline is easy to unit-test
    and to explain in the project report.
    """

    def strip_html(self, text: str) -> str:
        return HTML_TAG_RE.sub(" ", html.unescape(text))

    def remove_emoji(self, text: str) -> str:
        return EMOJI_RE.sub(" ", text)

    def unify_characters(self, text: str) -> str:
        return text.translate(ARABIC_TO_PERSIAN).translate(DIGIT_MAP)

    def remove_diacritics(self, text: str) -> str:
        return DIACRITICS_RE.sub("", text)

    def collapse_elongation(self, text: str) -> str:
        return ELONGATION_RE.sub(r"\1\1", text)

    def fix_zwnj(self, text: str) -> str:
        text = MI_PREFIX_RE.sub(lambda m: m.group(1) + ZWNJ, text)
        text = HA_SUFFIX_RE.sub(lambda m: m.group(1) + ZWNJ + m.group(2), text)
        return text

    def squeeze_whitespace(self, text: str) -> str:
        return MULTISPACE_RE.sub(" ", text).strip()

    def normalize(self, text: str) -> str:
        return self.normalize_with_report(text).normalized

    def normalize_with_report(self, text: str) -> NormalizationReport:
        report = NormalizationReport(original=text, normalized=text)
        for step in (
            self.strip_html,
            self.remove_emoji,
            self.unify_characters,
            self.remove_diacritics,
            self.collapse_elongation,
            self.fix_zwnj,
            self.squeeze_whitespace,
        ):
            before = report.normalized
            report.normalized = step(report.normalized)
            if report.normalized != before:
                report.steps.append(step.__name__)
        return report
