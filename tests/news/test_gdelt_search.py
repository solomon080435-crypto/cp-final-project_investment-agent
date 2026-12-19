import json
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

from news_research import gdelt_search
from news_research.gdelt_search import search_gdelt_news_page


def test_gdelt_search_parses_articles_and_requests_recent_page(monkeypatch):
    request_url = ""
    response_payload = {
        "articles": [
            {
                "title": "NVIDIA revenue outlook improves",
                "url": "https://example.test/nvidia-outlook",
                "seendate": "20261210T133000Z",
                "snippet": "NVIDIA revenue outlook improved this week.",
            },
            {
                "title": "Invalid source",
                "url": "file:///etc/passwd",
                "seendate": "20261210T133000Z",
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
            return json.dumps(response_payload).encode()

    def fake_urlopen(request, timeout):
        nonlocal request_url
        request_url = request.full_url
        assert timeout == 20
        return FakeResponse()

    monkeypatch.setenv("RAG_MAX_AGE_DAYS", "3")
    monkeypatch.setattr(gdelt_search, "_respect_rate_limit", lambda: None)
    monkeypatch.setattr(gdelt_search, "urlopen", fake_urlopen)

    results = search_gdelt_news_page("NVDA revenue", page=2)

    params = parse_qs(urlparse(request_url).query)
    assert params["query"] == ['"NVIDIA" revenue']
    assert params["timespan"] == ["3d"]
    assert params["startrecord"] == ["101"]
    assert params["maxrecords"] == ["50"]
    assert len(results) == 1
    assert results[0].published_at == "2026-12-10T13:30:00+00:00"
    assert results[0].text == "NVIDIA revenue outlook improved this week."


def test_gdelt_uses_requested_historical_year():
    now = datetime(2026, 12, 10, tzinfo=timezone.utc)

    params = gdelt_search._date_params("NVDA revenue in 2022", now)

    assert params == {
        "startdatetime": "20220101000000",
        "enddatetime": "20231231235959",
    }


def test_gdelt_uses_title_when_response_has_no_snippet(monkeypatch):
    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return json.dumps(
                {
                    "articles": [
                        {
                            "title": "Company reports quarterly results",
                            "url": "https://example.test/results",
                            "seendate": "20261210T133000Z",
                        }
                    ]
                }
            ).encode()

    monkeypatch.setattr(
        gdelt_search,
        "urlopen",
        lambda *_args, **_kwargs: FakeResponse(),
    )
    monkeypatch.setattr(gdelt_search, "_respect_rate_limit", lambda: None)

    results = search_gdelt_news_page("company quarterly results", page=0)

    assert results[0].text == results[0].title


def test_gdelt_throttles_requests_to_one_per_five_seconds(monkeypatch):
    now = [0.0]
    waits = []

    def fake_sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(gdelt_search, "_LAST_REQUEST_AT", None)
    monkeypatch.setattr(gdelt_search, "monotonic", lambda: now[0])
    monkeypatch.setattr(gdelt_search, "sleep", fake_sleep)

    gdelt_search._respect_rate_limit()
    now[0] = 1.0
    gdelt_search._respect_rate_limit()

    assert waits == [4.0]


def test_gdelt_rejects_empty_queries_and_negative_pages():
    try:
        search_gdelt_news_page(" ", page=0)
    except ValueError as error:
        assert "cannot be empty" in str(error)
    else:
        raise AssertionError("Expected empty query to be rejected.")

    try:
        search_gdelt_news_page("NVIDIA revenue", page=-1)
    except ValueError as error:
        assert "cannot be negative" in str(error)
    else:
        raise AssertionError("Expected negative page to be rejected.")
