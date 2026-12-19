import json
import re
from datetime import datetime, timezone
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from news_research.config import max_evidence_age_days
from news_research.models import SourceDocument
from news_research.relevance import prepare_search_query
from news_research.web_search import SearchProviderError

GDELT_DOC_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
MAX_RECORDS_PER_PAGE = 50
MAX_RESPONSE_BYTES = 2_000_000
MIN_REQUEST_INTERVAL_SECONDS = 5.0
USER_AGENT = "news-research/0.1"
_REQUEST_LOCK = Lock()
_LAST_REQUEST_AT: float | None = None


def _date_params(query: str, now: datetime) -> dict[str, str]:
    years = sorted(
        {
            int(year)
            for year in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", query)
            if int(year) < now.year
        }
    )
    if years:
        first_year = years[0]
        last_year = min(years[-1] + 1, now.year)
        return {
            "startdatetime": f"{first_year}0101000000",
            "enddatetime": f"{last_year}1231235959",
        }
    return {"timespan": f"{max_evidence_age_days()}d"}


def _parse_seen_date(value: object) -> str:
    if not isinstance(value, str):
        return ""
    try:
        parsed = datetime.strptime(value, "%Y%m%dT%H%M%SZ")
    except ValueError:
        return ""
    return parsed.replace(tzinfo=timezone.utc).isoformat()


def _respect_rate_limit() -> None:
    global _LAST_REQUEST_AT
    with _REQUEST_LOCK:
        now = monotonic()
        if _LAST_REQUEST_AT is not None:
            wait_seconds = MIN_REQUEST_INTERVAL_SECONDS - (now - _LAST_REQUEST_AT)
            if wait_seconds > 0:
                sleep(wait_seconds)
        _LAST_REQUEST_AT = monotonic()


def _request_gdelt(params: dict[str, str]) -> object:
    _respect_rate_limit()
    request = Request(
        f"{GDELT_DOC_API_URL}?{urlencode(params)}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urlopen(request, timeout=20) as response:
            if not 200 <= response.status < 300:
                raise SearchProviderError(
                    f"GDELT returned HTTP {response.status}."
                )
            response_text = response.read(MAX_RESPONSE_BYTES).decode(
                "utf-8",
                errors="replace",
            )
    except HTTPError as error:
        raise SearchProviderError(f"GDELT returned HTTP {error.code}.") from error
    except URLError as error:
        raise SearchProviderError(f"Could not reach GDELT: {error.reason}") from error
    except TimeoutError as error:
        raise SearchProviderError("GDELT request timed out.") from error

    try:
        return json.loads(response_text)
    except json.JSONDecodeError as error:
        if "limit requests to one every 5 seconds" in response_text.casefold():
            raise SearchProviderError(
                "GDELT rate limit reached. Wait at least 5 seconds and retry."
            ) from error
        raise SearchProviderError("GDELT returned an invalid JSON response.") from error


def search_gdelt_news_page(query: str, page: int) -> list[SourceDocument]:
    """Search one page of GDELT article metadata without requiring an API key."""
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty.")
    if page < 0:
        raise ValueError("Search page cannot be negative.")

    params = {
        "query": prepare_search_query(query),
        "mode": "ArtList",
        "format": "json",
        "sort": "HybridRel",
        "maxrecords": str(MAX_RECORDS_PER_PAGE),
        "startrecord": str(page * MAX_RECORDS_PER_PAGE + 1),
        **_date_params(query, datetime.now(timezone.utc)),
    }
    payload = _request_gdelt(params)
    if not isinstance(payload, dict) or not isinstance(payload.get("articles"), list):
        raise SearchProviderError("GDELT returned an invalid article-list response.")

    documents = []
    for article in payload["articles"]:
        if not isinstance(article, dict):
            continue
        title = article.get("title")
        source = article.get("url")
        if not isinstance(title, str) or not isinstance(source, str):
            continue
        parsed_source = urlparse(source)
        if (
            not title.strip()
            or parsed_source.scheme not in {"http", "https"}
            or not parsed_source.netloc
        ):
            continue

        snippet = article.get("snippet")
        text = snippet.strip() if isinstance(snippet, str) and snippet.strip() else title.strip()
        documents.append(
            SourceDocument(
                title=" ".join(title.split()),
                text=" ".join(text.split()),
                source=source,
                published_at=_parse_seen_date(article.get("seendate")),
            )
        )
    return documents
