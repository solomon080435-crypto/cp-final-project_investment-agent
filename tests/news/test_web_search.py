import base64
import json
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

from news_research import web_search
from news_research.web_search import (
    _BingParser,
    _canonical_result_url,
    _is_http_url,
    _news_date_window,
    CompanyResolutionError,
    search_finnhub_company_news,
)
from news_research.relevance import prepare_search_query, ticker_symbols


def test_search_parser_extracts_result_title_url_and_snippet():
    parser = _BingParser()
    parser.feed(
        """
        <li class="b_algo">
          <h2><a href="https://example.test/report">Annual <strong>Report</strong></a></h2>
          <div class="b_caption">
            <p><span class="news_dt">Dec 10, 2026</span>Revenue grew <strong>10%</strong> year over year.</p>
          </div>
        </li>
        """
    )

    assert parser.results == [
        {
            "title": "Annual Report",
            "source": "https://example.test/report",
            "text": "Revenue grew 10% year over year.",
            "published_at": "Dec 10, 2026",
        }
    ]


def test_search_result_source_must_be_http_url():
    assert _is_http_url("https://example.test/report")
    assert not _is_http_url("javascript:alert(1)")
    assert not _is_http_url("/relative/path")


def test_search_result_redirect_is_resolved_to_source_url():
    source = "https://example.test/report?year=2025"
    encoded = base64.urlsafe_b64encode(source.encode()).decode().rstrip("=")

    assert (
        _canonical_result_url(f"https://www.bing.com/ck/a?u=a1{encoded}")
        == source
    )


def test_search_expands_known_ticker_and_sets_us_english_region(monkeypatch):
    request_url = ""

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return b""

    def fake_urlopen(request, timeout):
        nonlocal request_url
        request_url = request.full_url
        assert timeout == 15
        return FakeResponse()

    monkeypatch.setattr(web_search, "urlopen", fake_urlopen)
    web_search.search_web("NVDA revenue")

    params = parse_qs(urlparse(request_url).query)
    assert params["q"] == ['"NVIDIA" revenue']
    assert params["cc"] == ["US"]
    assert params["setlang"] == ["en-US"]
    assert params["first"] == ["1"]


def test_search_web_page_requests_correct_result_offset(monkeypatch):
    request_url = ""

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return b""

    def fake_urlopen(request, timeout):
        nonlocal request_url
        request_url = request.full_url
        assert timeout == 15
        return FakeResponse()

    monkeypatch.setattr(web_search, "urlopen", fake_urlopen)
    web_search.search_web_page("NVDA revenue", 2)

    params = parse_qs(urlparse(request_url).query)
    assert params["first"] == ["21"]


def test_search_query_uses_the_planners_english_query(monkeypatch):
    """中文問題翻成英文搜尋詞是規劃器（LLM）的工作；這裡只測有用到它，以及它沒給時退回原問題。"""
    from news_research import relevance
    from news_research.relevance import QueryProfile

    monkeypatch.setattr(relevance, "extract_query_profile",
                        lambda _q: QueryProfile(aliases=["NVDA"], english_query="NVIDIA investment risk"))
    assert prepare_search_query("分析NVIDIA的投資風險") == "NVIDIA investment risk"

    monkeypatch.setattr(relevance, "extract_query_profile", lambda _q: QueryProfile(english_query=""))
    assert prepare_search_query("分析NVIDIA的投資風險") == "分析NVIDIA的投資風險"


def test_finnhub_search_returns_source_dates(monkeypatch):
    request_url = ""
    response_payload = [
        {
            "headline": "NVIDIA reports revenue growth",
            "url": "https://example.test/nvidia-revenue",
            "datetime": int(
                datetime(2026, 12, 10, 13, 30, tzinfo=timezone.utc).timestamp()
            ),
            "summary": "NVIDIA reported higher revenue.",
        }
    ]

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps(self.payload).encode()

    # 內建代號表已拿掉（relevance.TICKER_COMPANIES 是空的），公司一律先用 Finnhub 的代號搜尋確認
    symbol_payload = {"result": [{"symbol": "NVDA", "displaySymbol": "NVDA",
                                  "description": "NVIDIA Corp", "type": "Common Stock"}]}

    def fake_urlopen(request, timeout):
        nonlocal request_url
        assert timeout == 15
        response = FakeResponse()
        if urlparse(request.full_url).path.endswith("/search"):
            response.payload = symbol_payload
        else:
            request_url = request.full_url
            response.payload = response_payload
        return response

    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    monkeypatch.setattr(web_search, "urlopen", fake_urlopen)

    results = search_finnhub_company_news("分析Nvidia")

    params = parse_qs(urlparse(request_url).query)
    assert params["symbol"] == ["NVDA"]
    assert params["token"] == ["test-key"]
    assert params["from"][0] <= params["to"][0]
    assert len(results) == 1
    assert results[0].published_at == "2026-12-10T13:30:00+00:00"
    assert results[0].text == "NVIDIA reported higher revenue."


def test_finnhub_search_requires_api_key(monkeypatch):
    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)

    try:
        search_finnhub_company_news("NVIDIA")
    except web_search.SearchProviderError as error:
        assert "FINNHUB_API_KEY" in str(error)
    else:
        raise AssertionError("Expected missing Finnhub key to be reported.")


def test_finnhub_date_window_keeps_historical_queries_available(monkeypatch):
    monkeypatch.setenv("RAG_MAX_AGE_DAYS", "3")
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)

    assert _news_date_window("Analyze NVDA", now) == ("2026-12-07", "2026-12-10")
    assert _news_date_window("NVDA revenue in 2022", now) == (
        "2022-01-01",
        "2023-12-31",
    )


def test_finnhub_symbol_search_resolves_company_and_keeps_aliases(monkeypatch):
    requests = []
    search_response = {
        "count": 2,
        "result": [
            {
                "symbol": "EXM",
                "displaySymbol": "EXM",
                "description": "Example Microsystems Inc",
                "type": "Common Stock",
            },
            {
                "symbol": "IMEX",
                "displaySymbol": "IMEX",
                "description": "Immediatex Systems",
                "type": "Common Stock",
            },
        ],
    }
    news_response = [
        {
            "headline": "Example Microsystems outlook",
            "summary": "Example Microsystems updated its financial outlook.",
            "url": "https://example.test/news",
            "datetime": int(
                datetime(2026, 12, 10, 13, 30, tzinfo=timezone.utc).timestamp()
            ),
        }
    ]

    class FakeResponse:
        status = 200

        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps(self.payload).encode()

    def fake_urlopen(request, timeout):
        requests.append(request.full_url)
        assert timeout == 15
        payload = (
            search_response
            if urlparse(request.full_url).path.endswith("/search")
            else news_response
        )
        return FakeResponse(payload)

    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    monkeypatch.setattr(web_search, "urlopen", fake_urlopen)

    results = search_finnhub_company_news(
        "Analyze Example Microsystems investment risk"
    )

    assert len(requests) == 2
    symbol_params = parse_qs(urlparse(requests[0]).query)
    news_params = parse_qs(urlparse(requests[1]).query)
    assert symbol_params["q"] == ["Example Microsystems"]
    assert news_params["symbol"] == ["EXM"]
    assert results[0].aliases == (
        "EXM",
        "Example Microsystems Inc",
        "Example Microsystems",
    )


def test_finnhub_symbol_search_reports_ambiguous_names(monkeypatch):
    search_response = {
        "result": [
            {
                "symbol": "EXA",
                "displaySymbol": "EXA",
                "description": "Example Analytics",
                "type": "Common Stock",
            },
            {
                "symbol": "EXB",
                "displaySymbol": "EXB",
                "description": "Example Bancorp",
                "type": "Common Stock",
            },
        ]
    }

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps(search_response).encode()

    monkeypatch.setenv("FINNHUB_API_KEY", "test-key")
    monkeypatch.setattr(web_search, "urlopen", lambda *_args, **_kwargs: FakeResponse())

    try:
        search_finnhub_company_news("Example investment risk")
    except CompanyResolutionError as error:
        assert "EXA" in str(error)
        assert "EXB" in str(error)
        assert "disambiguate" in str(error)
    else:
        raise AssertionError("Expected ambiguous company matches to be rejected.")


def test_ticker_symbols_come_from_the_planner_and_exchange_suffixes(monkeypatch):
    """舊版有內建代號表（TSMC→TSM）；v0.2.0 改成規劃器給代號、再到證交所／Finnhub 核對。"""
    from news_research import relevance
    from news_research.relevance import QueryProfile

    assert web_search._static_tickers("分析TSMC的投資風險") == []  # 內建表已停用
    assert ticker_symbols("9988.HK investment risk") == ["9988.HK"]

    monkeypatch.setattr(relevance, "extract_query_profile",
                        lambda _q: QueryProfile(aliases=["DE", "Deere & Company", "迪爾", "AI"]))
    assert ticker_symbols("DE investment risk") == ["DE"]  # 「AI」不是代號
