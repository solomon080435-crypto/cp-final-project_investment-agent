from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import re
from urllib.parse import urlparse

import feedparser
from googlenewsdecoder import gnewsdecoder
from rapidfuzz import fuzz
import requests
import trafilatura

from news_research.freshness import TimeWindow, default_window
from news_research.models import SourceDocument
from news_research.relevance import extract_query_profile
from news_research.time_leak import page_date_is_after

# 建議可移至 config.py 管理
FUZZY_THRESHOLD = 80
MAX_ARTICLES_TO_FETCH = 10
PER_DAY_GOOGLE_MAX_DAYS = 7  # longer windows use one request for the whole period
MIN_CONTENT_LENGTH = 200
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"


def _normalize_title(title: str) -> str:
    # 移除媒體後綴（如 " - 經濟日報"）並正規化空白與標點以利去重
    cleaned = re.split(r"\s+[-|｜]\s+", title)[0]
    return re.sub(r"[\W_]+", "", cleaned.casefold())


def _to_utc_iso(dt: datetime | None) -> str:
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_rss_date(entry: dict) -> datetime | None:
    published = entry.get("published") or entry.get("updated") or ""
    if not published:
        return None
    try:
        dt = parsedate_to_datetime(published)
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


_GOOGLE_EDITIONS = {
    "zh": "hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
    "en": "hl=en-US&gl=US&ceid=US:en",
}


def _edition_for(text: str) -> str:
    return "zh" if re.search(r"[\u3400-\u9fff]", text) else "en"


def _fetch_google_news(terms: str, day_start: datetime, day_end: datetime, edition: str) -> list[dict]:
    """Google News RSS for [day_start, day_end) using after:/before: operators."""
    q = f'{terms} after:{day_start.strftime("%Y-%m-%d")} before:{day_end.strftime("%Y-%m-%d")}'
    url = f"https://news.google.com/rss/search?q={requests.utils.quote(q)}&{_GOOGLE_EDITIONS[edition]}"
    feed = feedparser.parse(url)
    items = []
    for entry in feed.entries:
        dt = _parse_rss_date(entry)
        items.append({
            "title": entry.get("title", "").strip(),
            "link": entry.get("link", "").strip(),
            "published_dt": dt,
            "source_type": "google",
        })
    return items


def _fetch_bing_and_yahoo(alias: str) -> list[dict]:
    items = []
    urls = [
        ("bing", f"https://www.bing.com/news/search?q={requests.utils.quote(alias)}&format=rss"),
        ("yahoo", f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={requests.utils.quote(alias)}&region=US&lang=en-US"),
    ]
    for source_type, url in urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries:
                dt = _parse_rss_date(entry)
                items.append({
                    "title": entry.get("title", "").strip(),
                    "link": entry.get("link", "").strip(),
                    "published_dt": dt,
                    "source_type": source_type,
                })
        except Exception:
            continue
    return items


def _fetch_gdelt(alias: str, window: TimeWindow) -> list[dict]:
    # GDELT needs multi-word phrases quoted; explicit start/end make it
    # respect quiz / requested windows instead of "the last N days".
    phrase = f'"{alias}"' if " " in alias else alias
    url = (
        f"https://api.gdeltproject.org/api/v2/doc/doc?"
        f"query={requests.utils.quote(phrase)}&mode=ArtList&format=json&maxrecords=100"
        f"&startdatetime={window.start:%Y%m%d%H%M%S}&enddatetime={window.end:%Y%m%d%H%M%S}"
    )
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=15)
        data = resp.json()
        items = []
        for art in data.get("articles", []):
            seen = art.get("seendate", "")
            dt = None
            if seen:
                try:
                    dt = datetime.strptime(seen, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
                except ValueError:
                    pass
            items.append({
                "title": art.get("title", "").strip(),
                "link": art.get("url", "").strip(),
                "published_dt": dt,
                "source_type": "gdelt",
            })
        return items
    except Exception:
        return []


def _resolve_and_extract(
    item: dict, aliases: tuple[str, ...], window: TimeWindow | None = None
) -> SourceDocument | None:
    url = item["link"]
    if not url:
        return None

    # 1. Google News 跳轉連結解碼
    if item["source_type"] == "google" and "news.google.com" in url:
        try:
            decoded = gnewsdecoder(url, interval=0.5)
            if decoded.get("success") and decoded.get("decoded_url"):
                url = decoded["decoded_url"]
            else:
                return None
        except Exception:
            return None

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None

    # 2. 擷取正文並過濾過短內容
    try:
        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            return None
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=True)
        if not text or len(text.strip()) < MIN_CONTENT_LENGTH:
            return None
        # Past period (quiz mode): drop the page if its own date is after the period (wrong search date or rewritten later)
        if window is not None and window.mode != "recent":
            metadata = trafilatura.extract_metadata(downloaded)
            if page_date_is_after(getattr(metadata, "date", None), window):
                return None
    except Exception:
        return None

    return SourceDocument(
        title=item["title"],
        text=text.strip(),
        source=url,
        published_at=_to_utc_iso(item["published_dt"]),
        aliases=aliases,
    )


def search_multi_source_news(
    query: str,
    window: TimeWindow | None = None,
) -> list[SourceDocument]:
    """多源並行搜尋指定時間窗內的新聞，經模糊比對與去重後擷取完整正文。

    Two kinds of searches run in parallel:
    - company searches ("Nvidia", "輝達"): background coverage, as before;
    - topic searches (planner's chinese_query / english_query, e.g.
      「輝達 黃仁勳 醜聞」): what the user actually asked about.
    """
    window = window or default_window()
    profile = extract_query_profile(query)
    aliases = tuple(profile.aliases) or (query.strip(),)
    aliases = aliases[:3]
    title_names = (*aliases, *profile.related_names)
    topic_queries = [
        q for q in dict.fromkeys((profile.chinese_query, profile.english_query))
        if q and q not in aliases
    ]
    topic_terms = [k.casefold() for k in profile.topic_keywords]
    start, end = window.start, window.end

    # 第一階段：多執行緒並行抓取各來源 Metadata
    raw_items: list[dict] = []
    with ThreadPoolExecutor(max_workers=12) as executor:
        futures = []
        for alias in aliases:
            edition = _edition_for(alias)
            if window.days <= PER_DAY_GOOGLE_MAX_DAYS:
                for d in range(window.days):
                    day_start = (end - timedelta(days=d)).replace(hour=0, minute=0, second=0, microsecond=0)
                    futures.append(executor.submit(
                        _fetch_google_news, f'"{alias}"', day_start, day_start + timedelta(days=1), edition))
            else:
                futures.append(executor.submit(
                    _fetch_google_news, f'"{alias}"', start, end + timedelta(days=1), edition))
            if window.mode == "recent":
                # Bing / Yahoo RSS cannot filter by date: only useful for recent news
                futures.append(executor.submit(_fetch_bing_and_yahoo, alias))
            futures.append(executor.submit(_fetch_gdelt, alias, window))
        for topic_query in topic_queries:
            futures.append(executor.submit(
                _fetch_google_news, topic_query, start, end + timedelta(days=1), _edition_for(topic_query)))
            if _edition_for(topic_query) == "en":
                futures.append(executor.submit(_fetch_gdelt, topic_query, window))

        for future in as_completed(futures):
            try:
                raw_items.extend(future.result())
            except Exception:
                continue

    # 第二階段：時間過濾 + rapidfuzz 模糊比對（公司名或相關人名）+ 標題去重
    scored_unique: dict[str, tuple[float, dict]] = {}
    for item in raw_items:
        dt = item.get("published_dt")
        if dt is None or not window.contains(dt):
            continue
        title = item.get("title", "")
        if not title:
            continue

        best_score = max(
            fuzz.partial_ratio(name.casefold(), title.casefold())
            for name in title_names
        )
        if best_score < FUZZY_THRESHOLD:
            continue
        # 主題詞出現在標題者優先擷取正文
        best_score += 10 * sum(term in title.casefold() for term in topic_terms)

        norm_key = _normalize_title(title)
        if not norm_key:
            continue
        if norm_key not in scored_unique or best_score > scored_unique[norm_key][0]:
            scored_unique[norm_key] = (best_score, item)

    # 依相似度/主題分數與時間排序，取前 MAX_ARTICLES_TO_FETCH 筆進入正文擷取
    ranked_items = [
        pair[1]
        for pair in sorted(
            scored_unique.values(),
            key=lambda x: (x[0], x[1]["published_dt"]),
            reverse=True,
        )[:MAX_ARTICLES_TO_FETCH]
    ]

    # 第三階段：並行解碼網址與擷取正文
    documents: list[SourceDocument] = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(_resolve_and_extract, item, aliases, window)
            for item in ranked_items
        ]
        for future in as_completed(futures):
            doc = future.result()
            if doc is not None:
                documents.append(doc)

    return documents
