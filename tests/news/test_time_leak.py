"""測驗模式（過去的期間）不讓文章裡「之後才寫的內容」被模型看到。"""

from datetime import datetime, timezone

from news_research.evidence import EvidencePipeline
from news_research.freshness import parse_quiz_range
from news_research.models import Evidence, SourceDocument
from news_research.time_leak import page_date_is_after, trim_later_text

QUIZ = parse_quiz_range("20261020~20261030")


def test_text_is_cut_at_a_later_full_date():
    text = "台積電10月法說會營收創新高。\n2026年11月5日更新：股價一週下跌10%。"
    assert trim_later_text(text, QUIZ) == "台積電10月法說會營收創新高。"
    assert trim_later_text("Revenue rose. On Nov. 5, 2026 shares fell 10%.", QUIZ) == "Revenue rose. On"
    assert trim_later_text("Revenue rose. Shares fell on 5 November 2026.", QUIZ) == "Revenue rose. Shares fell on"


def test_text_is_cut_at_an_update_line():
    text = "Revenue grew 30% in Q3.\nUPDATED 3:45 PM: shares later fell."
    assert trim_later_text(text, QUIZ) == "Revenue grew 30% in Q3."
    assert trim_later_text("【更新】股價下跌", QUIZ) == ""


def test_dates_inside_the_period_and_normal_words_are_kept():
    text = "2026-10-28 法說會：營收成長。\n更新產品線，預計明年量產。\nUpdate on the chip roadmap."
    assert trim_later_text(text, QUIZ) == text


def test_recent_searches_are_not_changed():
    text = "2026年11月5日更新：股價下跌。"
    assert trim_later_text(text, None) == text
    assert page_date_is_after("2026-11-05", None) is False


def test_page_date_after_the_period_is_detected():
    assert page_date_is_after("2026-11-05", QUIZ) is True
    assert page_date_is_after("2026-10-30", QUIZ) is False
    assert page_date_is_after("not a date", QUIZ) is False


class _Store:
    def __init__(self, items):
        self.items = items

    def retrieve(self, _query):
        return self.items

    def add_sources(self, sources):
        return len(sources)


def test_pipeline_gives_the_model_only_text_before_the_cutoff():
    """存在硬碟的文章（平常模式抓的、內容較新）在測驗中被讀出時，也要先剪掉之後的內容。"""
    saved = [
        Evidence("NVIDIA revenue grew.\n2026-11-10 update: NVIDIA shares fell 12%.",
                 "NVIDIA revenue report", "https://a.test/1", "2026-10-25T00:00:00+00:00", 0.9),
        Evidence("NVIDIA revenue outlook raised.", "NVIDIA revenue outlook",
                 "https://b.test/2", "2026-10-26T00:00:00+00:00", 0.8),
    ]
    pipeline = EvidencePipeline(_Store(saved), lambda _q: [])
    evidence, used_web, _calls = pipeline.collect("NVDA revenue", QUIZ)
    assert used_web is False
    texts = {item.source: item.text for item in evidence}
    assert texts["https://a.test/1"] == "NVIDIA revenue grew."
    assert texts["https://b.test/2"] == "NVIDIA revenue outlook raised."
