"""Tests for time windows / quiz mode, the relaxed company rule, topic-aware
RAG use, and the automatic citation check. The planner LLM is replaced by a
fixed profile, so these tests need no network."""

from datetime import datetime, timezone

import pytest

from news_research import evidence as evidence_module
from news_research import relevance
from news_research.evidence import EvidencePipeline
from news_research.freshness import accepts, default_window, parse_quiz_range
from news_research.models import Evidence, SourceDocument
from news_research.relevance import QueryProfile
from news_research.verification import check_answer

NOW = datetime(2026, 12, 12, 8, 0, tzinfo=timezone.utc)
PROFILE = QueryProfile(
    aliases=["NVDA", "Nvidia", "輝達"],
    related_names=["黃仁勳", "Jensen Huang"],
    topic_keywords=["婚外情", "affair", "治理"],
    english_query="Nvidia Jensen Huang affair",
    chinese_query="輝達 黃仁勳 婚外情",
)


@pytest.fixture(autouse=True)
def fixed_profile(monkeypatch):
    monkeypatch.setattr(relevance, "extract_query_profile", lambda _q: PROFILE)
    monkeypatch.setattr(evidence_module, "extract_query_profile", lambda _q: PROFILE)


def doc(title, text, published, source="https://news.test/a"):
    return SourceDocument(title=title, text=text, source=source, published_at=published)


# --- quiz windows -----------------------------------------------------------

def test_quiz_range_uses_whole_taiwan_days():
    window = parse_quiz_range("20260917~20260929", now=NOW)
    assert window.mode == "quiz"
    assert window.start == datetime(2026, 9, 16, 16, 0, tzinfo=timezone.utc)
    assert window.end.isoformat().startswith("2026-09-29T15:59:59")


@pytest.mark.parametrize("bad", ["20260917", "20260930~20260901", "20270101~20270105"])
def test_quiz_range_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_quiz_range(bad, now=NOW)


def test_quiz_window_blocks_articles_after_the_end_date():
    window = parse_quiz_range("20260917~20260929", now=NOW)
    inside = doc("Nvidia 股價", "...", "2026-09-20T03:00:00+00:00")
    after = doc("Nvidia 股價", "...", "2026-09-30T01:00:00+00:00")  # 09:00 Taipei, 9/30
    undated = doc("Nvidia 股價", "...", "")
    assert accepts("q", inside, window)
    assert not accepts("q", after, window)
    assert not accepts("q", undated, window)


def test_quiz_window_disables_the_past_year_exception():
    """In recent mode a query naming 2025 may use any article mentioning
    2025. In quiz mode that would leak later articles, so it is off."""
    window = parse_quiz_range("20260917~20260929", now=NOW)
    later = doc("Nvidia 2025 回顧", "2025 年營收", "2026-11-01T00:00:00+00:00")
    assert not accepts("Nvidia 2025 營收", later, window)


def test_recent_mode_keeps_the_original_rule():
    window = default_window(now=NOW)
    assert accepts("q", doc("t", "x", "2026-12-11T00:00:00+00:00"), window)
    assert not accepts("q", doc("t", "x", "2026-12-01T00:00:00+00:00"), window)


# --- company rule ------------------------------------------------------------

def test_person_headline_passes_only_if_body_names_the_company():
    with_company = doc("黃仁勳婚外情風波延燒", "輝達執行長黃仁勳……", "2026-12-11")
    without_company = doc("黃仁勳婚外情風波延燒", "某位黃仁勳先生……", "2026-12-11")
    unrelated = doc("台股收盤", "輝達相關概念股……", "2026-12-11")
    assert relevance.is_relevant("q", with_company)
    assert not relevance.is_relevant("q", without_company)
    assert not relevance.is_relevant("q", unrelated)  # company only in body, no person in title


def test_company_in_title_still_passes():
    assert relevance.is_relevant("q", doc("Nvidia shares fall", "...", "2026-12-11"))


# --- topic-aware RAG use -------------------------------------------------------

class FakeStore:
    def __init__(self, initial):
        self.initial = initial
        self.added = []

    def retrieve(self, _query):
        return self.initial

    def add_sources(self, sources):
        self.added.extend(sources)
        return len(sources)


def rag_item(title, text, source, published=None, score=0.8):
    # 預設「現在」：寫死日期的話，過了 RAG_MAX_AGE_DAYS 天測試就會自己壞掉
    published = published or datetime.now(timezone.utc).isoformat()
    return Evidence(text, title, source, published, score)


def test_two_chunks_of_one_article_do_not_count_as_two_sources(monkeypatch):
    chunks = [
        rag_item("Nvidia 婚外情 治理", "part 1", "https://a.test/1", score=0.9),
        rag_item("Nvidia 婚外情 治理", "part 2", "https://a.test/1", score=0.7),
    ]
    web = doc("Nvidia 治理疑慮", "Nvidia ...", datetime.now(timezone.utc).isoformat(), "https://b.test/2")
    pipeline = EvidencePipeline(FakeStore(chunks), lambda _q: [web])
    evidence, used_web, _calls = pipeline.collect("q")
    assert used_web is True
    assert {item.source for item in evidence} == {"https://a.test/1", "https://b.test/2"}


def test_cached_articles_on_another_topic_trigger_a_web_search():
    now = datetime.now(timezone.utc).isoformat()
    off_topic = [
        rag_item("Nvidia 新晶片發表", "Nvidia 發表新晶片", "https://a.test/1", now),
        rag_item("Nvidia 財報", "Nvidia 營收成長", "https://a.test/2", now),
    ]
    web = doc("Nvidia 執行長婚外情", "Nvidia ...", now, "https://b.test/3")
    pipeline = EvidencePipeline(FakeStore(off_topic), lambda _q: [web])
    evidence, used_web, _calls = pipeline.collect("q")
    assert used_web is True
    assert evidence[0].source == "https://b.test/3"  # on-topic article ranked first


def test_on_topic_cache_is_used_without_web_search():
    now = datetime.now(timezone.utc).isoformat()
    on_topic = [
        rag_item("Nvidia 婚外情", "Nvidia", "https://a.test/1", now),
        rag_item("Nvidia 治理", "Nvidia", "https://a.test/2", now),
    ]

    def search(_q):
        raise AssertionError("web search must not run")

    evidence, used_web, _calls = EvidencePipeline(FakeStore(on_topic), search).collect("q")
    assert used_web is False and len(evidence) == 2


# --- citation check ------------------------------------------------------------

EVIDENCE = [
    Evidence("股價近 30 天重挫約 26％，營收 1,200 億", "A", "https://a.test", ""),
    Evidence("聽證會將於 12 月 17 日舉行", "B", "https://b.test", ""),
]


def test_citation_check_passes_numbers_found_in_cited_source():
    answer = "## 支持的證據\n- 股價重挫約26% [1]\n- 營收 1200 億 [1]"
    result = check_answer(answer, EVIDENCE)
    assert result["issues"] == []
    assert result["numbers_checked"] == 2


def test_citation_check_flags_wrong_source_unknown_index_and_missing_citation():
    answer = (
        "## 支持的證據\n- 股價重挫約26% [2]\n- 營收 999 億 [5]\n"
        "## 反對或削弱的證據\n- 本益比 45.5 倍\n"
        "## 尚未確認／資料缺口\n- 影響幅度 30.5% 未知"
    )
    issues = check_answer(answer, EVIDENCE)["issues"]
    assert any("26%" in i and "[2]" in i for i in issues)
    assert any("[5] 不存在" in i for i in issues)
    assert any("45.5" in i for i in issues)
    assert any("沒有標註來源" in i for i in issues)
    assert not any("30.5" in i for i in issues)  # gap section is not checked


# --- company registry check (no network: registry and Finnhub are faked) -------

from news_research import company_check  # noqa: E402

REGISTRY = [
    {"code": "6669", "short": "緯穎", "full": "緯穎科技服務股份有限公司", "english": "Wiwynn",
     "market": "TW", "people": ["洪麗寗", "林威遠"]},
    {"code": "2330", "short": "台積電", "full": "台灣積體電路製造股份有限公司", "english": "TSMC",
     "market": "TW", "people": ["魏哲家", "總裁: 魏哲家"]},
]


@pytest.fixture
def fake_registry(monkeypatch):
    company_check.verify_company.cache_clear()
    monkeypatch.setattr(company_check, "_registry_rows", lambda: REGISTRY)
    monkeypatch.setattr(company_check, "finnhub_api_key", lambda: "key")
    yield
    company_check.verify_company.cache_clear()


def test_registry_overrides_hallucinated_aliases(fake_registry):
    check = company_check.verify_company(
        "緯穎最近營收如何？", ("300750", "Innolux", "緯穎", "緯穎科技"), ()
    )
    assert check.status == "verified" and check.symbol == "6669.TW"
    assert "Wiwynn" in check.aliases and "緯穎科技" in check.aliases
    assert "Innolux" in check.dropped and "300750" in check.dropped
    assert "Innolux" not in check.aliases
    assert check.people == ("洪麗寗", "林威遠")


def test_finnhub_needs_ticker_and_name_to_agree(fake_registry, monkeypatch):
    results = [{"symbol": "688027.SS", "displaySymbol": "688027.SS", "description": "Quantum CTEK Co Ltd"}]
    monkeypatch.setattr(company_check, "_finnhub_search", lambda _q, _k: results)
    check = company_check.verify_company(
        "Zorbex Quantum 的股價", ("Zorbex Quantum", "Zorbex", "Quantum", "ZQM"), ()
    )
    assert check.status == "unverified"
    assert "Quantum" not in check.aliases  # generic tail fragment removed
    assert set(check.aliases) == {"Zorbex Quantum", "Zorbex"}  # only what the user typed


def test_finnhub_verifies_matching_company(fake_registry, monkeypatch):
    results = [{"symbol": "NVDA", "displaySymbol": "NVDA", "description": "NVIDIA CORP"}]
    monkeypatch.setattr(company_check, "_finnhub_search", lambda _q, _k: results)
    check = company_check.verify_company(
        "Nvidia 會跌嗎", ("NVDA", "Nvidia", "輝達"), ("Jensen Huang", "執行長")
    )
    assert check.status == "verified" and check.symbol == "NVDA"
    assert "輝達" in check.aliases
    assert check.people == ("Jensen Huang",)  # role words are not names


def test_citation_check_ignores_dates_and_years():
    answer = "## 接下來可觀察的事件\n- 財報於 2026-11-18 公布，2025年營收 1,200 億 [1]"
    result = check_answer(answer, EVIDENCE)
    assert result["issues"] == []
    assert result["numbers_checked"] == 1


def test_citation_check_handles_unicode_dashes_and_counts_single_source_claims():
    answer = "## 支持的證據\n- 股價重挫約26% [1]\n- 聽證會 [1][2]\n## 接下來可觀察的事件\n- 2026‐12‐17 聽證會 [2]"
    result = check_answer(answer, EVIDENCE)
    assert result["issues"] == []
    assert result["single_source_claims"] == 2
    assert "單一來源" in result["summary"]


# --- thinking mode: default off, per-request override -----------------------
from news_research import agent as agent_module  # noqa: E402
from news_research.agent import InvestmentAgent  # noqa: E402


def test_thinking_is_off_by_default_and_overridable(monkeypatch):
    monkeypatch.delenv("LLM_THINKING", raising=False)
    assert InvestmentAgent.thinking_used() is False
    assert InvestmentAgent.thinking_used(True) is True
    monkeypatch.setenv("LLM_THINKING", "on")
    assert InvestmentAgent.thinking_used() is True
    assert InvestmentAgent.thinking_used(False) is False


def test_override_builds_a_separate_model_and_hint_appears_only_when_off(monkeypatch):
    built = []
    monkeypatch.setattr(agent_module, "get_llm", lambda thinking=None: built.append(thinking) or f"llm-{thinking}")
    monkeypatch.delenv("LLM_THINKING", raising=False)
    agent = InvestmentAgent(pipeline=object(), llm="default-llm")
    assert agent.answer_llm() == "default-llm"
    assert agent.answer_llm(True) == "llm-True"
    assert agent.answer_llm(True) == "llm-True"
    assert built == [True]  # created once, then reused

    evidence = [Evidence("營收 1,200 億", "A", "https://a.test", "")]
    bad = "## 支持的證據\n營收 9,999 億 [1]"
    assert "hint" in InvestmentAgent.verify(bad, evidence)
    assert "hint" not in InvestmentAgent.verify(bad, evidence, thinking=True)
    assert "hint" not in InvestmentAgent.verify("## 支持的證據\n營收 1,200 億 [1]", evidence)
