import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sales_intent.normalizer import PersianNormalizer

norm = PersianNormalizer()


def test_arabic_characters_mapped():
    assert norm.normalize("علي ريال كتاب") == "علی ریال کتاب"


def test_arabic_digits_unified():
    assert norm.normalize("٤٥٦") == "۴۵۶"


def test_html_stripped():
    assert norm.normalize("<p>سلام <b>دوست</b></p>") == "سلام دوست"


def test_emoji_removed():
    assert norm.normalize("سلام 😡🙏 خوبی؟") == "سلام خوبی؟"


def test_elongation_collapsed():
    assert norm.normalize("سلامممممم") == "سلامم"
    assert norm.normalize("فورییییی") == "فوریی"


def test_zwnj_mi_prefix():
    assert norm.normalize("می خوام بخرم") == "می‌خوام بخرم"
    assert norm.normalize("نمی دونم") == "نمی‌دونم"


def test_whitespace_squeezed():
    assert norm.normalize("  سلام    دنیا  ") == "سلام دنیا"


def test_report_lists_applied_steps():
    report = norm.normalize_with_report("<b>سلام</b> 😡")
    assert "strip_html" in report.steps
    assert "remove_emoji" in report.steps
