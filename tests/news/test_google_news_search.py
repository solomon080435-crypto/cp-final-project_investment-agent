from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

from news_research import google_news_search
from news_research.google_news_search import search_google_news_page


def test_google_news_rss_parses_article_snippet_date_and_source(monkeypatch):
    request_url = ""
    response_xml = b"""
    <rss><channel>
      <item>
        <title>NVIDIA reports revenue growth</title>
        <link>https://news.google.com/rss/articles/example</link>
        <description><![CDATA[&lt;p&gt;NVIDIA revenue grew this week.&lt;/p&gt;]]></description>
        <pubDate>Thu, 10 Dec 2026 13:30:00 GMT</pubDate>
        <source url="https://example.test">Example News</source>
      </item>
      <item>
        <title>Duplicate item</title>
        <link>https://news.google.com/rss/articles/example</link>
        <pubDate>Thu, 10 Dec 2026 13:30:00 GMT</pubDate>
      </item>
    </channel></rss>
    """

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return response_xml

    def fake_urlopen(request, timeout):
        nonlocal request_url
        request_url = request.full_url
        assert timeout == 20
        return FakeResponse()

    monkeypatch.setattr(
        google_news_search,
        "_date_query",
        lambda _query, _page, _now: '"NVIDIA" revenue after:2026-12-10 before:2026-12-11',
    )
    monkeypatch.setattr(google_news_search, "urlopen", fake_urlopen)

    results = search_google_news_page("NVDA revenue", page=0)

    params = parse_qs(urlparse(request_url).query)
    assert params["q"] == ['"NVIDIA" revenue after:2026-12-10 before:2026-12-11']
    assert params["hl"] == ["zh-TW"]
    assert params["gl"] == ["TW"]
    assert params["ceid"] == ["TW:zh-Hant"]
    assert len(results) == 1
    assert results[0].text == "NVIDIA revenue grew this week."
    assert results[0].published_at == "2026-12-10T13:30:00+00:00"


def test_google_news_pages_cover_each_recent_day_and_historical_range(monkeypatch):
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    monkeypatch.setenv("RAG_MAX_AGE_DAYS", "3")

    assert google_news_search._date_query("NVDA revenue", 0, now) == (
        '"NVIDIA" revenue after:2026-12-10 before:2026-12-11'
    )
    assert google_news_search._date_query("NVDA revenue", 1, now) == (
        '"NVIDIA" revenue after:2026-12-09 before:2026-12-10'
    )
    assert google_news_search._date_query("NVDA revenue", 4, now) is None
    assert google_news_search._date_query(
        "NVDA revenue in 2022",
        0,
        now,
    ) == '"NVIDIA" revenue after:2022-01-01 before:2023-01-01'  # 年份由 after/before 表達，搜尋詞是規劃器給的
    assert google_news_search._date_query("NVDA revenue in 2022", 1, now) is None


def test_google_news_rejects_empty_queries_and_negative_pages():
    try:
        search_google_news_page(" ", page=0)
    except ValueError as error:
        assert "cannot be empty" in str(error)
    else:
        raise AssertionError("Expected empty query to be rejected.")

    try:
        search_google_news_page("NVIDIA revenue", page=-1)
    except ValueError as error:
        assert "cannot be negative" in str(error)
    else:
        raise AssertionError("Expected negative page to be rejected.")
