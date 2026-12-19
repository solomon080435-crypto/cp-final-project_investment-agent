import re
from functools import lru_cache

from pydantic import BaseModel, Field

from news_research.llm import get_fast_llm
from news_research.models import Evidence, SourceDocument

import json

_TICKER_PATTERN = re.compile(r"(?<![A-Za-z0-9])\$?([A-Z]{2,5})(?![A-Za-z0-9])")
_EXCHANGE_TICKER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9]{1,6}\.[A-Za-z]{1,3})(?![A-Za-z0-9])"
)
_NON_TICKERS = {
    "AI", "CAGR", "CEO", "DCF", "EBITDA", "EPS", "ETF", "FCF", "FY",
    "GAAP", "IPO", "QOQ", "QTR", "ROA", "ROE", "ROI", "SALES", "SEC",
    "STOCK", "USD", "YOY",
}
TICKER_COMPANIES: dict[str, tuple[str, ...]] = {}

_METRIC_GROUPS = {
    "revenue": ("revenue", "revenues", "sales", "net sales", "turnover", "營收", "收入", "銷售額"),
    "earnings": ("earnings", "eps", "net income", "每股盈餘", "盈餘"),
    "profit": ("profit", "profits", "profitability", "利潤", "淨利"),
    "growth": ("growth", "grew", "increase", "increased", "decline", "declined", "成長", "增長", "同比", "年增", "季增", "下滑"),
    "stock": ("stock", "share price", "stock price", "shares", "market cap", "股價", "股票", "市值"),
    "risk": ("risk", "risks", "threat", "threats", "challenge", "challenges", "competition", "competitive", "regulatory", "風險", "挑戰", "競爭", "法規", "監管"),
}

_ENTITY_STOPWORDS = {
    "about", "analysis", "analyze", "annual", "buy", "company", "compare",
    "current", "earnings", "financial", "for", "growth", "how", "invest",
    "investment", "investing", "is", "latest", "market", "markets", "of",
    "performance", "please", "potential", "price", "profit", "quarter",
    "quarterly", "recent", "report", "results", "revenue", "risk", "risks",
    "sell", "share", "shares", "stock", "stocks", "the", "valuation",
    "versus", "vs", "what", "with", "分析", "公司", "如何", "投資", "投资",
    "收入", "營收", "营收", "財務", "财务", "風險", "风险", "股票", "最近", "的",
}


class QueryProfile(BaseModel):
    """What the planner LLM understood from the WHOLE user question."""

    aliases: list[str] = Field(
        default_factory=list,
        description="目標公司的別名：股票代號、英文簡稱/全名、繁中簡稱/全名。無特定公司則為空。",
    )
    related_names: list[str] = Field(
        default_factory=list,
        description="問題直接涉及、與公司綁定的人名（如執行長），中英文。只用於找標題沒寫公司名的新聞，內文仍須出現公司名。",
    )
    topic_keywords: list[str] = Field(
        default_factory=list,
        description="使用者真正關心的主題詞（中英文，例如 婚外情、affair、治理），用來搜尋與排序。",
    )
    english_query: str = Field(default="", description="英文主題搜尋詞（公司+主題）")
    chinese_query: str = Field(default="", description="繁中主題搜尋詞（公司+主題）")
    start_date: str = Field(default="", description="問題明確指定的過去期間起日 YYYY-MM-DD，否則空字串")
    end_date: str = Field(default="", description="問題明確指定的過去期間迄日 YYYY-MM-DD，否則空字串")
    company_check: dict = Field(default_factory=dict, description="公司身分驗證結果")


def _clean_list(value: object, *, min_len: int = 2, limit: int = 8) -> list[str]:
    if not isinstance(value, list):
        return []
    cleaned = []
    for item in value:
        text = str(item).strip()
        if len(text) >= min_len and text.casefold() not in {c.casefold() for c in cleaned}:
            cleaned.append(text)
    return cleaned[:limit]


def _valid_date(value: object) -> str:
    text = str(value or "").strip()
    return text if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) else ""


@lru_cache(maxsize=256)
def extract_query_profile(query: str) -> QueryProfile:
    """One fast LLM call (thinking off) that reads the whole question:
    company aliases, related people, topic, bilingual search phrases and an
    optional explicit past period. The company is then checked on Finnhub."""
    from news_research.company_check import verify_company
    from news_research.freshness import local_today

    prompt = f"""\
You plan news searches for an investment research assistant. Read the user's WHOLE question and return ONLY a valid JSON object (no markdown, no explanation).

Today's date: {local_today().isoformat()}
Question: "{query}"

Required JSON format:
{{
  "aliases": ["TICKER", "Short English Name", "Full English Name", "中文簡稱", "中文全名"],
  "related_names": ["people the question is about who are tied to the company, e.g. its CEO, in English and Chinese"],
  "topic_keywords": ["3-8 words for what the user actually cares about, in Traditional Chinese AND English"],
  "english_query": "company + topic, 2-5 English words",
  "chinese_query": "公司 + 主題 的繁體中文搜尋詞",
  "start_date": "YYYY-MM-DD or empty",
  "end_date": "YYYY-MM-DD or empty"
}}

Rules:
- aliases: only the target company. Empty list if the question names no company. Never invent a ticker you are not sure about; leave it out instead.
- related_names: only people explicitly mentioned or clearly implied (e.g. "執行長" of a named company). Empty list if none.
- start_date/end_date: fill ONLY when the question explicitly asks about a specific past period (e.g. "2024年第三季", "上個月"). Otherwise both empty strings.

Example for "我認為輝達執行長黃仁勳的醜聞會讓股價下跌":
{{
  "aliases": ["NVDA", "Nvidia", "NVIDIA Corporation", "輝達"],
  "related_names": ["Jensen Huang", "黃仁勳"],
  "topic_keywords": ["醜聞", "股價", "公司治理", "scandal", "governance", "stock"],
  "english_query": "Nvidia Jensen Huang scandal",
  "chinese_query": "輝達 黃仁勳 醜聞",
  "start_date": "",
  "end_date": ""
}}
"""
    profile: QueryProfile | None = None
    try:
        res = get_fast_llm().invoke(prompt)
        raw = str(res.content or "").strip()
        # 剝除推理標籤或 Markdown 區塊，精準擷取第一個 JSON 物件 {...}
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            cleaned_aliases = _clean_list(data.get("aliases"), min_len=1)
            if cleaned_aliases:
                profile = QueryProfile(
                    aliases=cleaned_aliases,
                    related_names=[
                        name
                        for name in _clean_list(data.get("related_names"))
                        if name.casefold() not in {a.casefold() for a in cleaned_aliases}
                        and (re.search(r"[\u3400-\u9fff]", name) or len(name) >= 4)
                    ],
                    topic_keywords=_clean_list(data.get("topic_keywords")),
                    english_query=str(data.get("english_query") or "").strip() or cleaned_aliases[0],
                    chinese_query=str(data.get("chinese_query") or "").strip() or cleaned_aliases[0],
                    start_date=_valid_date(data.get("start_date")),
                    end_date=_valid_date(data.get("end_date")),
                )
    except Exception:
        profile = None

    if profile is None:
        # 強健保底：若 LLM 異常，優先抽取括號內的英文/代號（如 Broadcom 或 6669），或取前幾個字
        fallback_aliases = _fallback_extract_aliases(query)
        primary = fallback_aliases[0] if fallback_aliases else query
        profile = QueryProfile(
            aliases=fallback_aliases,
            english_query=primary,
            chinese_query=primary,
        )

    # Ground the LLM's guess in a registry (TWSE/TPEx, then Finnhub); aliases
    # that contradict the registry are dropped — see company_check.py.
    check = verify_company(query, tuple(profile.aliases), tuple(profile.related_names))
    return profile.model_copy(
        update={
            "aliases": list(check.aliases) or profile.aliases,
            "related_names": list(check.people),
            "company_check": {
                "status": check.status,
                "source": check.source,
                "symbol": check.symbol,
                "name": check.name,
                "dropped": list(check.dropped),
                "note": check.note(),
            },
        }
    )


def _fallback_extract_aliases(query: str) -> list[str]:
    """當 LLM 異常時的最後防線：精準抽取英文字詞、股票代號或中文開頭公司名。"""
    found: list[str] = []
    # 1. 抽取英文公司名或美股代號（排除 AI、EPS 等非公司詞）
    for token in re.findall(r"[A-Za-z]{2,20}", query):
        if token.upper() not in _NON_TICKERS and token.casefold() not in _ENTITY_STOPWORDS:
            found.append(token)
    # 2. 抽取台股/港股數字代號（如 6669、2330）
    for num in re.findall(r"(?<!\d)\d{4,6}(?!\d)", query):
        found.append(num)
    # 3. 抽取開頭的中文公司名稱（遇到「最新、最近、的、如何」即截斷）
    zh_match = re.match(r"^([\u3400-\u9fff]{2,6}?)(?:公司|集團|科技|半導體)?(?:最近|最新|的|如何|營收|財報|股價)", query.strip())
    if zh_match:
        found.append(zh_match.group(1))
    return list(dict.fromkeys(found))

def _fallback_extract_entity(query: str) -> str:
    """當 LLM 異常時的最後防線：剔除常見財經指標字眼，保留剩下的公司主詞。"""
    cleaned = query
    for stop in sorted(_ENTITY_STOPWORDS, key=len, reverse=True):
        if re.search(r"[\u3400-\u9fff]", stop):
            cleaned = cleaned.replace(stop, " ")
        else:
            cleaned = re.sub(
                rf"(?<![A-Za-z0-9]){re.escape(stop)}(?![A-Za-z0-9])",
                " ",
                cleaned,
                flags=re.IGNORECASE,
            )
    return " ".join(cleaned.split()).strip("？?！!，,。.")


def ticker_symbols(query: str) -> list[str]:
    profile = extract_query_profile(query)
    symbols = {
        alias.upper()
        for alias in profile.aliases
        if re.fullmatch(r"[A-Z0-9]{1,6}(?:\.[A-Z]{1,3})?", alias.upper())
        and alias.upper() not in _NON_TICKERS
    }
    exchange_symbols = {
        symbol.upper()
        for symbol in _EXCHANGE_TICKER_PATTERN.findall(query)
    }
    return sorted(symbols | exchange_symbols)


_CHINESE_FALSE_POSITIVES: dict[str, tuple[str, ...]] = {
    "高通": ("高通膨", "高通貨膨脹", "最高通膨"),
    "蘋果": ("蘋果日報", "紅蘋果", "青蘋果", "吃蘋果"),
}


def _contains_phrase(text: str, phrase: str) -> bool:
    cf_phrase = phrase.casefold()
    # 排除中文常見複合詞誤判（例如「高通」誤中「高通膨」）
    blocked_words = _CHINESE_FALSE_POSITIVES.get(cf_phrase, ())
    cleaned_text = text
    for blocked in blocked_words:
        cleaned_text = cleaned_text.replace(blocked.casefold(), " ")

    return (
        re.search(
            rf"(?<![a-z0-9]){re.escape(cf_phrase)}(?![a-z0-9])",
            cleaned_text,
        )
        is not None
    )


def prepare_search_query(query: str) -> str:
    """優先使用 LLM 推測並改寫的英文搜尋關鍵字。"""
    profile = extract_query_profile(query)
    return profile.english_query or query


def _entity_groups(query: str) -> list[tuple[str, ...]]:
    profile = extract_query_profile(query)
    if profile.aliases:
        return [tuple(alias.casefold() for alias in profile.aliases)]
    return []


def _metric_groups(query: str) -> list[tuple[str, ...]]:
    return [
        terms
        for terms in _METRIC_GROUPS.values()
        if any(_contains_phrase(query.casefold(), term) for term in terms)
    ]


def is_relevant(query: str, item: Evidence | SourceDocument) -> bool:
    """Company-identity check (the classmate's strict rule, kept) plus the
    metric check.

    The company must be named in the TITLE, or a related person named in the
    title AND the company named in the body. A headline like
    「黃仁勳婚外情風波」 therefore passes only if the article text also says
    輝達/Nvidia — so the article is provably about the right company, but
    person-centred headlines are no longer thrown away.
    """
    body_content = f"{item.text}\n{item.source}".casefold()
    full_content = f"{item.title}\n{body_content}"
    # 注意：僅用新聞「標題」比對主角，避免舊文章的 metadata aliases 造成誤判
    title_content = item.title.casefold()

    entity_groups = _entity_groups(query)
    related = [name.casefold() for name in extract_query_profile(query).related_names]
    for entity_group in entity_groups:
        in_title = any(_contains_phrase(title_content, alias) for alias in entity_group)
        via_person = any(
            _contains_phrase(title_content, name) for name in related
        ) and any(_contains_phrase(body_content, alias) for alias in entity_group)
        if not (in_title or via_person):
            return False

    metric_groups = _metric_groups(query)
    for metric_group in metric_groups:
        if not any(_contains_phrase(full_content, term) for term in metric_group):
            return False

    if entity_groups or metric_groups:
        return True

    keywords = [
        token.casefold()
        for token in re.findall(r"[A-Za-z0-9]+|[\u3400-\u9fff]{2,}", query)
        if token.upper() not in _NON_TICKERS
    ]
    return any(_contains_phrase(full_content, keyword) for keyword in keywords)


def topic_score(query: str, item: Evidence | SourceDocument) -> int:
    """How many of the user's topic keywords the item mentions (title counts
    double). Used to rank evidence and to decide whether cached RAG evidence
    is about the user's actual topic, not just the same company."""
    keywords = extract_query_profile(query).topic_keywords
    title = item.title.casefold()
    text = item.text.casefold()
    score = 0
    for keyword in keywords:
        k = keyword.casefold()
        if k in title:
            score += 2
        elif k in text:
            score += 1
    return score


def get_query_aliases(query: str) -> tuple[str, ...]:
    profile = extract_query_profile(query)
    return tuple(profile.aliases)