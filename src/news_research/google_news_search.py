import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

from news_research.config import max_evidence_age_days
from news_research.models import SourceDocument
from news_research.relevance import prepare_search_query
from news_research.web_search import SearchProviderError

GOOGLE_NEWS_RSS_URL = "https://news.google.com/rss/search"
MAX_RESPONSE_BYTES = 2_000_000
USER_AGENT = "Mozilla/5.0 (compatible; news-research/0.1)"


class _HTMLTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(element: ET.Element, name: str) -> str:
    for child in element:
        if _local_name(child.tag) == name:
            return (child.text or "").strip()
    return ""


def _plain_text(value: str) -> str:
    parser = _HTMLTextParser()
    parser.feed(unescape(value))
    return " ".join(" ".join(parser.parts).split())


def _parse_published(value: str) -> str:
    if not value:
        return ""
    try:
        published = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return ""
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    return published.astimezone(timezone.utc).isoformat()


def _historical_years(query: str, now: datetime) -> list[int]:
    return sorted(
        {
            int(year)
            for year in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", query)
            if int(year) < now.year
        }
    )


def _date_query(
    query: str,
    page: int,
    now: datetime,
) -> str | None:
    years = _historical_years(query, now)
    if years:
        if page > 0:
            return None
        start = datetime(years[0], 1, 1, tzinfo=timezone.utc).date()
        end = datetime(min(years[-1] + 1, now.year), 1, 1, tzinfo=timezone.utc).date()
    else:
        if page > max_evidence_age_days():
            return None
        start = now.date() - timedelta(days=page)
        end = start + timedelta(days=1)

    prepared = prepare_search_query(query)
    return (
        f"{prepared} after:{start.isoformat()} "
        f"before:{end.isoformat()}"
    )


def search_google_news_page(query: str, page: int) -> list[SourceDocument]:
    """Fetch one date-bounded page of Google News RSS results."""
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty.")
    if page < 0:
        raise ValueError("Search page cannot be negative.")

    dated_query = _date_query(query, page, datetime.now(timezone.utc))
    if dated_query is None:
        return []

    params = {
        "q": dated_query,
        "hl": "zh-TW",
        "gl": "TW",
        "ceid": "TW:zh-Hant",
    }
    request = Request(
        f"{GOOGLE_NEWS_RSS_URL}?{urlencode(params)}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urlopen(request, timeout=20) as response:
            if not 200 <= response.status < 300:
                raise SearchProviderError(
                    f"Google News RSS returned HTTP {response.status}."
                )
            response_body = response.read(MAX_RESPONSE_BYTES)
    except HTTPError as error:
        raise SearchProviderError(
            f"Google News RSS returned HTTP {error.code}."
        ) from error
    except URLError as error:
        raise SearchProviderError(
            f"Could not reach Google News RSS: {error.reason}"
        ) from error
    except TimeoutError as error:
        raise SearchProviderError("Google News RSS request timed out.") from error

    try:
        root = ET.fromstring(response_body)
    except ET.ParseError as error:
        raise SearchProviderError(
            "Google News RSS returned invalid XML."
        ) from error

    documents = []
    seen_links = set()
    for item in root.iter():
        if _local_name(item.tag) != "item":
            continue
        title = _child_text(item, "title")
        link = _child_text(item, "link")
        if not title or not link or link in seen_links:
            continue
        parsed_link = urlparse(link)
        if parsed_link.scheme not in {"http", "https"} or not parsed_link.netloc:
            continue
        seen_links.add(link)

        description = _plain_text(_child_text(item, "description"))
        documents.append(
            SourceDocument(
                title=title,
                text=description or title,
                source=link,
                published_at=_parse_published(_child_text(item, "pubDate")),
            )
        )
    return documents
