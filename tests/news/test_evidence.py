import json
from dataclasses import asdict
from datetime import datetime, timezone

from news_research.evidence import EvidencePipeline
from news_research.evidence import EvidenceNotFoundError
from news_research.models import Evidence, SourceDocument
from news_research.relevance import is_relevant
from news_research.freshness import is_current_or_requested_historical
from news_research.web_search import SearchProviderError
from fastapi.testclient import TestClient

from news_research import api, evidence as evidence_module


def recent_timestamp():
    return datetime.now(timezone.utc).isoformat()


class FakeStore:
    def __init__(self, initial=None):
        self.initial = initial or []
        self.added = []

    def retrieve(self, query):
        return self.initial

    def add_sources(self, sources):
        self.added.extend(sources)
        return len(sources)

    def evidence_from_sources(self, sources):
        return [
            Evidence(
                text=item.text,
                title=item.title,
                source=item.source,
                published_at=item.published_at,
            )
            for item in sources
        ]


def single_pass(store, search=None, **kwargs):
    """These tests describe one search pass with one source being enough.

    The real pipeline (v0.2.0) wants 2 different articles and retries once with a
    broader query (min_sufficient_evidence=2, max_reflection_rounds=1); that is
    tested separately in test_quiz_and_planner.py and below.
    """
    kwargs.setdefault("min_sufficient_evidence", 1)
    kwargs.setdefault("max_reflection_rounds", 0)
    return EvidencePipeline(store, search, **kwargs)


def test_uses_rag_without_calling_web_search():
    existing = [
        Evidence(
            "Revenue grew.",
            "Filing",
            "https://example.test",
            recent_timestamp(),
            0.9,
        )
    ]
    store = FakeStore(existing)

    def search(_query):
        raise AssertionError("Web search must not run when RAG has relevant evidence.")

    evidence, used_web, tool_calls = single_pass(store, search).collect("revenue")

    assert evidence == existing
    assert used_web is False
    assert store.added == []
    assert [call["name"] for call in tool_calls] == ["rag_retrieve"]


def test_searches_and_indexes_when_rag_has_no_relevant_result():
    source = SourceDocument(
        title="Annual report",
        text="Revenue was reported in the annual report.",
        source="https://example.test/report",
        published_at=recent_timestamp(),
    )
    store = FakeStore()
    pipeline = single_pass(store, lambda _query: [source])

    evidence, used_web, tool_calls = pipeline.collect("company revenue")

    assert used_web is True
    assert store.added == [source]
    assert evidence[0].source == source.source
    assert [call["name"] for call in tool_calls] == [
        "rag_retrieve",
        "web_search_page",
        "rag_index",
    ]


def test_dynamic_company_alias_survives_search_filter_and_index():
    source = SourceDocument(
        title="Example Microsystems quarterly outlook",  # 公司要出現在標題（relevance.is_relevant 的規則）
        text="The company faces competition and regulatory uncertainty.",
        source="https://example.test/outlook",
        published_at=recent_timestamp(),
        aliases=("EXM", "Example Microsystems Inc", "Example Microsystems"),
    )
    store = FakeStore()
    query = "Analyze Example Microsystems investment risk"
    pipeline = single_pass(store, lambda _query: [source])

    evidence, used_web, _tool_calls = pipeline.collect(query)

    assert used_web is True
    assert evidence[0].aliases == source.aliases
    assert store.added[0].aliases == source.aliases


def test_pipeline_defaults_to_google_news_without_calling_legacy_sources(monkeypatch):
    source = SourceDocument(
        title="NVIDIA revenue update",
        text="NVIDIA reported revenue growth.",
        source="https://example.test/nvidia",
        published_at=recent_timestamp(),
    )
    store = FakeStore()

    def fail_if_legacy_search_is_called(*_args):
        raise AssertionError("The default pipeline must not call a legacy source.")

    # v0.2.0 起預設來源是多源搜尋（multi_news_search，內含 Google News RSS 等），不再是單一 Google News
    monkeypatch.setattr(
        evidence_module,
        "search_multi_source_news",
        lambda _query, _window=None: [source],
    )
    for module_name, provider_name in (
        ("news_research.web_search", "search_finnhub_company_news"),
        ("news_research.gdelt_search", "search_gdelt_news_page"),
    ):
        monkeypatch.setattr(
            f"{module_name}.{provider_name}",
            fail_if_legacy_search_is_called,
        )

    evidence, used_web, tool_calls = single_pass(store).collect("NVDA revenue")

    assert used_web is True
    assert evidence[0].source == source.source
    assert store.added == [source]
    assert tool_calls[1]["name"] == "multi_source_news_search"


def test_unrelated_web_results_are_not_indexed():
    unrelated = SourceDocument(
        title="Threads — Instagram",
        text="Threads is a social media platform.",
        source="https://threads.net/",
    )
    store = FakeStore()
    pipeline = single_pass(store, lambda _query: [unrelated])

    try:
        pipeline.collect("NVDA revenue")
    except EvidenceNotFoundError as error:
        assert error.tool_calls[-1]["status"] == "no_relevant_results"
    else:
        raise AssertionError("Expected irrelevant web results to be rejected.")

    assert store.added == []


def test_uses_web_when_rag_match_fails_company_relevance_check():
    irrelevant_rag = [
        Evidence("Threads is a social network.", "Threads", "https://threads.net/", "", 0.9)
    ]
    relevant_source = SourceDocument(
        title="NVIDIA quarterly revenue",
        text="NVIDIA reported revenue growth in its quarterly results.",
        source="https://investor.nvidia.com/",
        published_at=recent_timestamp(),
    )
    store = FakeStore(irrelevant_rag)
    pipeline = single_pass(store, lambda _query: [relevant_source])

    evidence, used_web, tool_calls = pipeline.collect("NVDA revenue")

    assert used_web is True
    assert evidence[0].source == relevant_source.source
    assert store.added == [relevant_source]
    assert tool_calls[0]["status"] == "no_match"


def test_stale_rag_evidence_falls_back_to_recent_web_source():
    stale_evidence = [
        Evidence(
            "NVIDIA revenue grew.",
            "NVIDIA revenue report",
            "https://investor.nvidia.com/",
            "2020-01-01",
            0.95,
        )
    ]
    current_source = SourceDocument(
        title="NVIDIA revenue update",
        text="NVIDIA revenue grew this week.",
        source="https://investor.nvidia.com/",
        published_at=recent_timestamp(),
    )
    store = FakeStore(stale_evidence)
    pipeline = single_pass(store, lambda _query: [current_source])

    evidence, used_web, tool_calls = pipeline.collect("NVDA revenue")

    assert used_web is True
    assert evidence[0].published_at == current_source.published_at
    assert store.added == [current_source]
    assert tool_calls[0]["status"] == "stale"


def test_searches_later_pages_until_recent_evidence_is_found():
    stale_source = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/old",
        published_at="2020-01-01",
    )
    recent_source = SourceDocument(
        title="NVIDIA revenue update",
        text="NVIDIA revenue grew this week.",
        source="https://investor.nvidia.com/recent",
        published_at=recent_timestamp(),
    )
    page_calls = []
    store = FakeStore()

    def search_page(_query, page):
        page_calls.append(page)
        return [stale_source] if page == 0 else [recent_source]

    pipeline = single_pass(store, search_page=search_page)
    evidence, used_web, tool_calls = pipeline.collect("NVDA revenue")

    assert page_calls == [0, 1]
    assert used_web is True
    assert evidence[0].source == recent_source.source
    assert store.added == [recent_source]
    assert "搜尋 2 頁" in tool_calls[1]["detail"]


def test_stops_after_five_search_pages_without_recent_evidence():
    page_calls = []
    store = FakeStore()

    def search_page(_query, page):
        page_calls.append(page)
        return [
            SourceDocument(
                title=f"NVIDIA revenue report {page}",
                text="NVIDIA revenue grew.",
                source=f"https://investor.nvidia.com/report/{page}",
                published_at="2020-01-01",
            )
        ]

    pipeline = single_pass(store, search_page=search_page)
    try:
        pipeline.collect("NVDA revenue")
    except EvidenceNotFoundError as error:
        assert error.tool_calls[-1]["status"] == "stale_results"
        assert "搜尋 5 頁" in error.tool_calls[-1]["detail"]
    else:
        raise AssertionError("Expected the search limit to be reached.")

    assert page_calls == [0, 1, 2, 3, 4]
    assert store.added == []


def test_stops_early_when_search_pages_repeat_the_same_results():
    duplicate = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/report",
        published_at="2020-01-01",
    )
    page_calls = []
    store = FakeStore()

    def search_page(_query, page):
        page_calls.append(page)
        return [duplicate]

    pipeline = single_pass(store, search_page=search_page)
    try:
        pipeline.collect("NVDA revenue")
    except EvidenceNotFoundError as error:
        assert "搜尋 2 頁" in error.tool_calls[-1]["detail"]
    else:
        raise AssertionError("Expected duplicate stale results to be rejected.")

    assert page_calls == [0, 1]
    assert store.added == []


def test_undated_web_results_are_not_indexed():
    undated_source = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/",
    )
    store = FakeStore()
    pipeline = single_pass(store, lambda _query: [undated_source])

    try:
        pipeline.collect("NVDA revenue")
    except EvidenceNotFoundError as error:
        assert error.tool_calls[-1]["status"] == "stale_results"
    else:
        raise AssertionError("Expected undated evidence to be rejected.")

    assert store.added == []


def test_stale_web_results_are_not_indexed():
    stale_source = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/",
        published_at="2020-01-01",
    )
    store = FakeStore()
    pipeline = single_pass(store, lambda _query: [stale_source])

    try:
        pipeline.collect("NVDA revenue")
    except EvidenceNotFoundError as error:
        assert error.tool_calls[-1]["status"] == "stale_results"
    else:
        raise AssertionError("Expected stale web evidence to be rejected.")

    assert store.added == []


def test_langchain_index_tool_rejects_stale_sources():
    store = FakeStore()
    pipeline = single_pass(store, lambda _query: [])
    stale_source = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/",
        published_at="2020-01-01",
    )

    try:
        pipeline.tools.rag_index.invoke(
            {
                "query": "NVDA revenue",
                "sources_json": json.dumps([asdict(stale_source)]),
            }
        )
    except ValueError as error:
        assert "cannot be indexed" in str(error)
    else:
        raise AssertionError("Expected the indexing tool to reject stale sources.")

    assert store.added == []


def test_historical_query_can_use_old_evidence_for_requested_year():
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)
    source = SourceDocument(
        title="NVIDIA 2022 annual report",
        text="NVIDIA revenue for fiscal year 2022.",
        source="https://investor.nvidia.com/",
        published_at="2022-02-01",
    )

    assert is_current_or_requested_historical(
        "NVDA revenue in 2022",
        source,
        max_age_days=3,
        now=now,
    )
    assert not is_current_or_requested_historical(
        "NVDA revenue in 2022",
        SourceDocument(
            title="NVIDIA 2021 annual report",
            text="NVIDIA revenue for fiscal year 2021.",
            source=source.source,
            published_at="2021-02-01",
        ),
        max_age_days=3,
        now=now,
    )


def test_historical_query_uses_matching_old_rag_evidence():
    historical_evidence = [
        Evidence(
            "NVIDIA revenue for fiscal year 2022.",
            "NVIDIA 2022 annual report",
            "https://investor.nvidia.com/",
            "2022-02-01",
            0.95,
        )
    ]
    store = FakeStore(historical_evidence)

    def search(_query):
        raise AssertionError("A matching historical RAG source should be used.")

    pipeline = single_pass(store, search)

    evidence, used_web, _tool_calls = pipeline.collect("NVDA revenue in 2022")

    assert evidence == historical_evidence
    assert used_web is False


def test_evidence_age_limit_and_unknown_date():
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    source = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/",
        published_at="2026-12-07T12:00:00Z",
    )

    assert is_current_or_requested_historical(
        "NVDA revenue", source, max_age_days=3, now=now
    )
    assert not is_current_or_requested_historical(
        "NVDA revenue",
        SourceDocument(
            title=source.title,
            text=source.text,
            source=source.source,
            published_at="2026-12-06T12:00:00Z",
        ),
        max_age_days=3,
        now=now,
    )
    assert not is_current_or_requested_historical(
        "NVDA revenue",
        SourceDocument(source.title, source.text, source.source),
        max_age_days=3,
        now=now,
    )


def test_english_search_result_date_is_parsed():
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    source = SourceDocument(
        title="NVIDIA revenue report",
        text="NVIDIA revenue grew.",
        source="https://investor.nvidia.com/",
        published_at="Dec 10, 2026",
    )

    assert is_current_or_requested_historical(
        "NVDA revenue", source, max_age_days=3, now=now
    )


def test_relative_search_result_dates_preserve_three_day_limit():
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)

    def source_with_date(published_at):
        return SourceDocument(
            title="NVIDIA revenue report",
            text="NVIDIA revenue grew.",
            source="https://investor.nvidia.com/",
            published_at=published_at,
        )

    assert is_current_or_requested_historical(
        "NVDA revenue",
        source_with_date("2 days ago"),
        max_age_days=3,
        now=now,
    )
    assert is_current_or_requested_historical(
        "NVDA revenue",
        source_with_date("3 hours ago"),
        max_age_days=3,
        now=now,
    )
    assert not is_current_or_requested_historical(
        "NVDA revenue",
        source_with_date("3 days ago"),
        max_age_days=3,
        now=now,
    )


def test_relevance_requires_company_and_requested_metric():
    source = SourceDocument(
        title="NVIDIA announces new product",
        text="NVIDIA introduced a new graphics card.",
        source="https://nvidia.com/",
    )

    assert is_relevant("NVDA revenue", source) is False


def test_relevance_supports_traditional_chinese_financial_metrics():
    source = SourceDocument(
        title="NVIDIA quarterly report",
        text="NVIDIA reported quarterly revenue growth.",
        source="https://investor.nvidia.com/",
    )

    assert is_relevant("NVDA 營收", source) is True


def test_relevance_requires_company_and_requested_risk_topic():
    relevant = SourceDocument(
        title="NVIDIA risk factors",
        text="NVIDIA faces risks related to competition and regulation.",
        source="https://investor.nvidia.com/",
    )
    unrelated = SourceDocument(
        title="NVIDIA graphics cards",
        text="NVIDIA introduced a new GPU.",
        source="https://nvidia.com/",
    )

    assert is_relevant("分析NVIDIA的投資風險", relevant) is True
    assert is_relevant("分析NVIDIA的投資風險", unrelated) is False


def test_relevance_matches_dynamic_company_aliases():
    source = SourceDocument(
        title="Example Microsystems quarterly outlook",
        text="The company faces competition and regulatory uncertainty.",
        source="https://example.test/outlook",
        aliases=("EXM", "Example Microsystems Inc", "Example Microsystems"),
    )

    assert is_relevant("Analyze Example Microsystems investment risk", source)
    assert is_relevant("Analyze EXM investment risk", source)
    assert not is_relevant("Analyze NVIDIA investment risk", source)


def test_relevance_ignores_aliases_stored_on_an_old_article():
    """v0.2.0 規則：公司名稱要出現在標題；文章上存的 aliases 不算，避免舊資料造成誤判。"""
    source = SourceDocument(
        title="Quarterly outlook",
        text="The company faces competition and regulatory uncertainty.",
        source="https://example.test/outlook",
        aliases=("EXM", "Example Microsystems Inc", "Example Microsystems"),
    )

    assert not is_relevant("Analyze Example Microsystems investment risk", source)


def test_reports_when_web_search_finds_nothing():
    store = FakeStore()
    pipeline = single_pass(store, lambda _query: [])

    try:
        pipeline.collect("unknown company")
    except RuntimeError as error:
        assert "未找到" in str(error)
        assert error.tool_calls[-1]["name"] == "web_search_page"
    else:
        raise AssertionError("Expected missing evidence to be reported.")


def test_chat_endpoint_returns_agent_result(monkeypatch):
    class FakeAgent:
        def analyze(self, message):
            return {"answer": f"Analysis: {message}", "used_web": False, "sources": []}

    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    response = TestClient(api.app).post("/api/chat", json={"message": "Check a thesis"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Analysis: Check a thesis"


def test_chat_endpoint_includes_tool_trace_when_evidence_is_missing(monkeypatch):
    class FakeAgent:
        def analyze(self, _message):
            raise EvidenceNotFoundError(
                "No evidence found.",
                [
                    {
                        "name": "web_search_page",
                        "status": "no_results",
                        "detail": "搜尋到 0 筆資料。",
                    }
                ],
            )

    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    response = TestClient(api.app).post("/api/chat", json={"message": "No sources"})

    assert response.status_code == 422
    assert response.json()["detail"]["tool_calls"][0]["name"] == "web_search_page"


def test_chat_endpoint_reports_search_provider_configuration(monkeypatch):
    class FakeAgent:
        def analyze(self, _message):
            raise SearchProviderError(
                "Finnhub search requires FINNHUB_API_KEY."
            )

    monkeypatch.setattr(api, "get_agent", lambda: FakeAgent())
    response = TestClient(api.app).post(
        "/api/chat",
        json={"message": "Analyze NVIDIA"},
    )

    assert response.status_code == 503
    assert "FINNHUB_API_KEY" in response.json()["detail"]


def test_homepage_is_served():
    response = TestClient(api.app).get("/")

    assert response.status_code == 200
    assert "投資研究 Agent" in response.text
