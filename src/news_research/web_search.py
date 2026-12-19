import base64
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

from news_research.config import finnhub_api_key, max_evidence_age_days
from news_research.models import SourceDocument
from news_research.relevance import (
    TICKER_COMPANIES,
    prepare_search_query,
    ticker_symbols,
)

SEARCH_URL = "https://www.bing.com/search"
FINNHUB_API_URL = "https://finnhub.io/api/v1"
FINNHUB_COMPANY_NEWS_PATH = "/company-news"
FINNHUB_SYMBOL_SEARCH_PATH = "/search"
MAX_RESULTS = 10
FINNHUB_MAX_RESULTS_PER_TICKER = 50
MAX_RESPONSE_BYTES = 2_000_000
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
)


class SearchProviderError(RuntimeError):
    """Raised when the configured search provider cannot return usable data."""


class CompanyResolutionError(ValueError):
    """Raised when a company name cannot be resolved unambiguously."""


@dataclass(frozen=True)
class ResolvedTicker:
    symbol: str
    description: str
    aliases: tuple[str, ...]


class _BingParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._active_result: dict[str, str] | None = None
        self._in_title = False
        self._in_snippet = False
        self._in_date = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "li" and "b_algo" in classes:
            self._active_result = {
                "title": "",
                "source": "",
                "text": "",
                "published_at": "",
            }
        elif self._active_result is not None:
            if tag == "h2":
                self._in_title = True
            elif tag == "a" and self._in_title:
                self._active_result["source"] = attributes.get("href") or ""
            elif tag == "p":
                self._in_snippet = True
            elif tag == "span" and "news_dt" in classes:
                self._in_date = True

    def handle_data(self, data: str) -> None:
        if self._active_result is None:
            return
        if self._in_title:
            self._active_result["title"] += data
        elif self._in_date:
            self._active_result["published_at"] += data
        elif self._in_snippet:
            self._active_result["text"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2":
            self._in_title = False
        elif tag == "p":
            self._in_snippet = False
        elif tag == "span":
            self._in_date = False
        elif tag == "li" and self._active_result is not None:
            if self._active_result["title"] and self._active_result["source"]:
                self.results.append(self._active_result)
            self._active_result = None


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _canonical_result_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.hostname == "www.bing.com" and parsed.path == "/ck/a":
        encoded = parse_qs(parsed.query).get("u", [""])[0]
        if encoded.startswith("a1"):
            try:
                return base64.urlsafe_b64decode(encoded[2:] + "===").decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                return ""
    return value


def search_web_page(query: str, page: int) -> list[SourceDocument]:
    """Fetch one page of Bing results, using zero-based page numbering."""
    if page < 0:
        raise ValueError("Search page cannot be negative.")
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty.")

    params = {
        "q": prepare_search_query(query),
        "cc": "US",
        "setlang": "en-US",
        "first": str(page * MAX_RESULTS + 1),
    }
    request = Request(
        f"{SEARCH_URL}?{urlencode(params)}",
        headers={"User-Agent": USER_AGENT},
    )
    with urlopen(request, timeout=15) as response:
        if not 200 <= response.status < 300:
            raise RuntimeError(f"Web search returned HTTP {response.status}.")
        html = response.read(MAX_RESPONSE_BYTES).decode("utf-8", errors="replace")

    parser = _BingParser()
    parser.feed(html)
    documents = []
    for result in parser.results:
        title = " ".join(result["title"].split())
        text = " ".join(result["text"].split())
        source = _canonical_result_url(result["source"])
        if title and text and _is_http_url(source):
            documents.append(
                SourceDocument(
                    title=title,
                    text=text,
                    source=source,
                    published_at=result["published_at"].strip(),
                )
            )
        if len(documents) == MAX_RESULTS:
            break
    return documents


def search_web(query: str) -> list[SourceDocument]:
    """Search the first Bing results page.

    Keep this adapter's return type stable when replacing the provider.
    """
    return search_web_page(query, 0)


_COMPANY_QUERY_STOPWORDS = {
    "about",
    "analysis",
    "analyze",
    "annual",
    "buy",
    "company",
    "compare",
    "current",
    "earnings",
    "financial",
    "for",
    "growth",
    "how",
    "invest",
    "investment",
    "investing",
    "is",
    "latest",
    "market",
    "markets",
    "of",
    "performance",
    "please",
    "potential",
    "price",
    "profit",
    "quarter",
    "quarterly",
    "recent",
    "report",
    "results",
    "revenue",
    "risk",
    "risks",
    "sell",
    "share",
    "shares",
    "stock",
    "stocks",
    "the",
    "valuation",
    "versus",
    "vs",
    "what",
    "with",
}


def _contains_name(query: str, name: str) -> bool:
    return re.search(
        rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])",
        query,
        re.IGNORECASE,
    ) is not None


def _static_tickers(query: str) -> list[ResolvedTicker]:
    matches = []
    for symbol, company_aliases in TICKER_COMPANIES.items():
        if _contains_name(query, symbol) or any(
            _contains_name(query, alias) for alias in company_aliases
        ):
            aliases = tuple(
                dict.fromkeys((symbol, *company_aliases))
            )
            matches.append(
                ResolvedTicker(
                    symbol=symbol,
                    description=company_aliases[0],
                    aliases=aliases,
                )
            )
    return matches


def _company_search_phrase(query: str) -> str:
    prepared = prepare_search_query(query)
    tokens = re.findall(
        r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*|[\u3400-\u9fff]+",
        prepared,
    )
    company_tokens = [
        token
        for token in tokens
        if token.casefold() not in _COMPANY_QUERY_STOPWORDS
        and not token.isdigit()
    ]
    return " ".join(company_tokens)


def _normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _finnhub_get(path: str, params: dict[str, str], api_key: str) -> object:
    request_params = {**params, "token": api_key}
    request = Request(
        f"{FINNHUB_API_URL}{path}?{urlencode(request_params)}",
        headers={"User-Agent": USER_AGENT},
    )
    try:
        with urlopen(request, timeout=15) as response:
            if not 200 <= response.status < 300:
                raise SearchProviderError(f"Finnhub returned HTTP {response.status}.")
            response_text = response.read(MAX_RESPONSE_BYTES).decode(
                "utf-8",
                errors="replace",
            )
    except HTTPError as error:
        raise SearchProviderError(f"Finnhub returned HTTP {error.code}.") from error
    except URLError as error:
        raise SearchProviderError(f"Could not reach Finnhub: {error.reason}") from error
    except TimeoutError as error:
        raise SearchProviderError("Finnhub request timed out.") from error

    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as error:
        raise SearchProviderError("Finnhub returned an invalid JSON response.") from error
    if isinstance(payload, dict) and "error" in payload:
        raise SearchProviderError(f"Finnhub API error: {payload['error']}")
    return payload


def _resolve_tickers(query: str, api_key: str) -> list[ResolvedTicker]:
    static_matches = _static_tickers(query)
    if static_matches:
        return static_matches

    company_query = _company_search_phrase(query)
    if not company_query:
        raise CompanyResolutionError(
            "Could not identify a company name or ticker in the request."
        )

    payload = _finnhub_get(
        FINNHUB_SYMBOL_SEARCH_PATH,
        {"q": company_query},
        api_key,
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("result"), list):
        raise SearchProviderError("Finnhub returned an invalid symbol-search response.")

    candidates_by_symbol = {}
    for item in payload["result"]:
        if not isinstance(item, dict):
            continue
        symbol = item.get("symbol")
        display_symbol = item.get("displaySymbol", symbol)
        description = item.get("description")
        security_type = str(item.get("type", "")).casefold()
        if not all(
            isinstance(value, str) and value.strip()
            for value in (symbol, display_symbol, description)
        ):
            continue
        if security_type and not (
            "stock" in security_type or "adr" in security_type
        ):
            continue
        candidates_by_symbol.setdefault(
            symbol.strip(),
            (symbol.strip(), display_symbol.strip(), description.strip()),
        )
    candidates = list(candidates_by_symbol.values())

    normalized_query = _normalized_name(company_query)
    exact_matches = [
        candidate
        for candidate in candidates
        if normalized_query
        in {
            _normalized_name(candidate[0]),
            _normalized_name(candidate[1]),
            _normalized_name(candidate[2]),
        }
    ]
    prefix_matches = [
        candidate
        for candidate in candidates
        if _normalized_name(candidate[2]).startswith(normalized_query)
    ]
    selected = exact_matches if exact_matches else prefix_matches
    if len(selected) != 1:
        options = ", ".join(
            f"{symbol} — {description}"
            for symbol, _display_symbol, description in candidates[:5]
        )
        if not candidates:
            raise CompanyResolutionError(
                f"Finnhub found no stock symbol matching '{company_query}'. "
                "Try entering its ticker."
            )
        raise CompanyResolutionError(
            f"Could not resolve '{company_query}' to one stock. "
            f"Candidates: {options}. Please enter the ticker to disambiguate."
        )

    symbol, display_symbol, description = selected[0]
    aliases = tuple(
        dict.fromkeys(
            (
                symbol,
                display_symbol,
                description,
                company_query,
            )
        )
    )
    return [
        ResolvedTicker(
            symbol=symbol,
            description=description,
            aliases=aliases,
        )
    ]


def _news_date_window(query: str, now: datetime) -> tuple[str, str]:
    historical_years = sorted(
        {
            int(year)
            for year in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", query)
            if int(year) < now.year
        }
    )
    if historical_years:
        first_year = historical_years[0]
        last_year = min(historical_years[-1] + 1, now.year)
        return f"{first_year}-01-01", f"{last_year}-12-31"

    start_date = (now - timedelta(days=max_evidence_age_days())).date()
    return start_date.isoformat(), now.date().isoformat()


def search_finnhub_company_news(query: str) -> list[SourceDocument]:
    """Search Finnhub company news and use its Unix publication timestamps."""
    query = query.strip()
    if not query:
        raise ValueError("Search query cannot be empty.")

    api_key = finnhub_api_key()
    if not api_key:
        raise SearchProviderError("Finnhub search requires FINNHUB_API_KEY in the project .env file.")

    tickers = _resolve_tickers(query, api_key)

    now = datetime.now(timezone.utc)
    date_from, date_to = _news_date_window(query, now)
    documents = []
    for ticker in tickers:
        params = {
            "symbol": ticker.symbol,
            "from": date_from,
            "to": date_to,
        }
        payload = _finnhub_get(
            FINNHUB_COMPANY_NEWS_PATH,
            params,
            api_key,
        )
        if not isinstance(payload, list):
            raise SearchProviderError(
                "Finnhub returned an unexpected company-news response."
            )
        for item in payload[:FINNHUB_MAX_RESULTS_PER_TICKER]:
            if not isinstance(item, dict):
                raise SearchProviderError("Finnhub returned a malformed news item.")
            title = item.get("headline")
            summary = item.get("summary")
            source = item.get("url")
            published_timestamp = item.get("datetime")
            if (
                not isinstance(title, str)
                or not isinstance(summary, str)
                or not isinstance(source, str)
                or not isinstance(published_timestamp, int)
                or isinstance(published_timestamp, bool)
            ):
                continue
            if not title.strip() or not summary.strip() or not _is_http_url(source):
                continue
            try:
                published_at = datetime.fromtimestamp(
                    published_timestamp,
                    tz=timezone.utc,
                ).isoformat()
            except (OverflowError, OSError, ValueError) as error:
                raise SearchProviderError(
                    "Finnhub returned an invalid publication timestamp."
                ) from error
            documents.append(
                SourceDocument(
                    title=title.strip(),
                    text=summary.strip(),
                    source=source,
                    published_at=published_at,
                    aliases=ticker.aliases,
                )
            )
    return documents
