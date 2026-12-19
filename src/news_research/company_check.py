"""Ground the planner LLM's company guess in an authoritative registry.

Why: the planner LLM proposes aliases (ticker, names), and it can be wrong
in a confident way — e.g. 「緯穎」 → "Innolux / 300750" (a different company).
Searching with a wrong alias brings back articles about the wrong company
that pass every later check, because they really do mention that alias.

Order of checks:
1. Taiwan registry (TWSE listed + TPEx OTC open data): match the names or
   codes the USER TYPED. If found, the registry's code / Chinese name /
   English short name become the aliases, its chairman / general manager
   become related people, and LLM aliases that contradict it are dropped.
2. Finnhub symbol search (global, needs FINNHUB_API_KEY): a result counts
   only if ticker AND company name agree with the LLM's aliases.
3. Neither confirms: keep only aliases the user literally typed (plus the
   LLM's list if the user typed none), and say so in the trace / prompt.

The check never blocks a question by itself (private companies such as
OpenAI are legitimate subjects); real articles naming the company are still
required before anything reaches the model.
"""

import json
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from news_research.config import DATA_DIR, finnhub_api_key

FINNHUB_SEARCH_URL = "https://finnhub.io/api/v1/search"
TWSE_URL = "https://openapi.twse.com.tw/v1/opendata/t187ap03_L"
TPEX_URL = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"
REGISTRY_CACHE = DATA_DIR / "registry" / "tw_companies.json"
REGISTRY_MAX_AGE_SECONDS = 7 * 24 * 3600
USER_AGENT = "Mozilla/5.0 (compatible; news-research/0.2)"

_ROLE_WORDS = (
    "officer", "ceo", "cfo", "president", "chairman", "director", "manager",
    "執行長", "總裁", "董事長", "總經理", "財務長", "發言人", "創辦人",
)
_GENERIC_NAME_WORDS = {
    "inc", "corp", "corporation", "co", "company", "ltd", "limited", "group",
    "holdings", "holding", "technology", "technologies", "the", "plc", "sa", "ag",
}


@dataclass(frozen=True)
class CompanyCheck:
    status: str  # verified | unverified | not_found | skipped | no_company
    source: str = ""
    symbol: str = ""
    name: str = ""
    detail: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)
    people: tuple[str, ...] = field(default_factory=tuple)
    dropped: tuple[str, ...] = field(default_factory=tuple)

    def note(self) -> str:
        """One line for the analysis prompt and the tool trace."""
        dropped = f"；已剔除與登記資料不符的別名：{', '.join(self.dropped)}" if self.dropped else ""
        if self.status == "verified":
            return f"已透過 {self.source} 確認公司身分：{self.name}（{self.symbol}）{dropped}。"
        if self.status == "not_found":
            return "查無此公司的上市登記或代碼（可能是未上市公司、名稱有誤或不存在），只使用使用者輸入的名稱搜尋。"
        if self.status == "unverified":
            return f"無法確認公司身分（{self.detail}），只使用使用者輸入的名稱搜尋{dropped}。"
        if self.status == "skipped":
            return "未設定 FINNHUB_API_KEY 且非台灣上市櫃公司，無法驗證公司身分。"
        return "問題中沒有明確的目標公司。"


# --- helpers -----------------------------------------------------------------

def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9㐀-鿿]", "", value.casefold())


def _is_latin(value: str) -> bool:
    return re.fullmatch(r"[A-Za-z0-9 .&\-']{1,60}", value) is not None


def _first_word(value: str) -> str:
    for word in re.findall(r"[a-z0-9]+", value.casefold()):
        if word not in _GENERIC_NAME_WORDS:
            return word
    return ""


def _sanitize_aliases(aliases: tuple[str, ...]) -> list[str]:
    """Drop generic fragments: an alias that is a NON-leading word of
    another alias ("Quantum" inside "Zorbex Quantum") would match unrelated
    headlines and unrelated tickers."""
    cleaned = [a.strip() for a in aliases if a and a.strip()]
    kept = []
    for alias in cleaned:
        a = alias.casefold()
        is_tail_fragment = any(
            other.casefold() != a
            and a in other.casefold().split()[1:]
            for other in cleaned
        )
        if not is_tail_fragment and alias not in kept:
            kept.append(alias)
    return kept


def _in_question(alias: str, question: str) -> bool:
    if _is_latin(alias):
        return re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", question, re.I) is not None
    return alias in question


def _person_names(value: str) -> list[str]:
    """'總裁: 魏哲家' / '黃琮芸/陳保全' / 'Mark England' → plain names."""
    names = []
    for part in re.split(r"[/、,，;；:：]", value or ""):
        part = part.strip()
        if not part or any(role in part.casefold() for role in _ROLE_WORDS):
            continue
        if re.fullmatch(r"[㐀-鿿]{2,4}", part) or re.fullmatch(r"[A-Za-z][A-Za-z .'-]{3,40}", part):
            names.append(part)
    return names


def _clean_people(people: tuple[str, ...]) -> list[str]:
    return [p for p in people if p and not any(role in p.casefold() for role in _ROLE_WORDS)]


# --- Taiwan registry ------------------------------------------------------------

def _download(url: str) -> list[dict]:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=20) as response:
        data = json.loads(response.read(20_000_000).decode("utf-8", "replace"))
    return [row for row in data if isinstance(row, dict)]


def _registry_rows() -> list[dict]:
    """Unified rows: code, short, full, english, market, people. Cached on
    disk for a week; a stale cache is used if the download fails."""
    cached: list[dict] = []
    if REGISTRY_CACHE.exists():
        try:
            cached = json.loads(REGISTRY_CACHE.read_text(encoding="utf-8"))
            if time.time() - REGISTRY_CACHE.stat().st_mtime < REGISTRY_MAX_AGE_SECONDS:
                return cached
        except (OSError, ValueError):
            cached = []
    try:
        rows = []
        for row in _download(TWSE_URL):
            rows.append({
                "code": row.get("公司代號", "").strip(),
                "short": row.get("公司簡稱", "").strip(),
                "full": row.get("公司名稱", "").strip(),
                "english": row.get("英文簡稱", "").strip(),
                "market": "TW",
                "people": [row.get("董事長", ""), row.get("總經理", "")],
            })
        for row in _download(TPEX_URL):
            rows.append({
                "code": row.get("SecuritiesCompanyCode", "").strip(),
                "short": row.get("CompanyAbbreviation", "").strip(),
                "full": row.get("CompanyName", "").strip(),
                "english": row.get("Symbol", "").strip(),
                "market": "TWO",
                "people": [row.get("Chairman", ""), row.get("GeneralManager", "")],
            })
        rows = [r for r in rows if r["code"] and r["short"]]
        REGISTRY_CACHE.parent.mkdir(parents=True, exist_ok=True)
        REGISTRY_CACHE.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return rows
    except (HTTPError, URLError, TimeoutError, ValueError, OSError):
        return cached


def _match_taiwan(question: str, llm_aliases: list[str]) -> dict | None:
    llm_norms = {_norm(a) for a in llm_aliases}
    candidates = []
    for row in _registry_rows():
        names = [row["short"], row["full"], row["code"]]
        if row["english"] and len(row["english"]) >= 3:
            names.append(row["english"])
        hits = [n for n in names if n and (len(n) >= 2) and _in_question(n, question)]
        if not hits:
            continue
        agrees_with_llm = any(_norm(n) in llm_norms for n in names if n)
        candidates.append((agrees_with_llm, max(len(h) for h in hits), row))
    if not candidates:
        return None
    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    return candidates[0][2]


# --- Finnhub -------------------------------------------------------------------

def _finnhub_search(query: str, api_key: str) -> list[dict]:
    request = Request(
        f"{FINNHUB_SEARCH_URL}?{urlencode({'q': query, 'token': api_key})}",
        headers={"User-Agent": USER_AGENT},
    )
    with urlopen(request, timeout=10) as response:
        payload = json.loads(response.read(2_000_000).decode("utf-8", "replace"))
    result = payload.get("result") if isinstance(payload, dict) else None
    return [item for item in result or [] if isinstance(item, dict)]


def _finnhub_consistent(item: dict, latin: list[str]) -> bool:
    """Ticker AND name must agree: a hallucinated ticker that happens to
    exist (300750 → CATL) is rejected because the names differ."""
    symbol = str(item.get("symbol") or "").upper()
    display = str(item.get("displaySymbol") or symbol).upper()
    desc_first = _first_word(str(item.get("description") or ""))
    tickers = {a.upper() for a in latin if re.fullmatch(r"[A-Z0-9.\-]{1,10}", a)}
    names = [a for a in latin if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", a)]
    name_ok = bool(desc_first) and any(_first_word(n) == desc_first for n in names)
    ticker_ok = symbol in tickers or display in tickers
    return name_ok and (ticker_ok or not tickers)


# --- main entry ----------------------------------------------------------------

@lru_cache(maxsize=256)
def verify_company(
    question: str,
    aliases: tuple[str, ...],
    people: tuple[str, ...] = (),
) -> CompanyCheck:
    llm_aliases = _sanitize_aliases(aliases)
    llm_people = _clean_people(people)
    if not llm_aliases:
        return CompanyCheck("no_company", people=tuple(llm_people))

    # 1. Taiwan registry
    row = _match_taiwan(question, llm_aliases)
    if row is not None:
        official = [row["code"], f"{row['code']}.{row['market']}", row["short"], row["full"]]
        stripped = re.sub(r"(股份)?有限公司$", "", row["full"])
        if stripped != row["full"]:
            official.append(stripped)
        if row["english"] and len(row["english"]) >= 3:
            official.append(row["english"])
        official_norms = {_norm(a) for a in official}
        english_first = _first_word(row["english"])
        kept, dropped = [], []
        for alias in llm_aliases:
            alias_core = _norm(re.sub(r"(股份)?(有限)?公司$", "", alias))
            consistent = (
                _norm(alias) in official_norms
                or bool(english_first and _first_word(alias) == english_first)
                # 「緯穎科技」 is a prefix of the official 「緯穎科技服務」
                or (not _is_latin(alias) and len(alias_core) >= 2
                    and _norm(stripped).startswith(alias_core))
            )
            (kept if consistent else dropped).append(alias)
        registry_people = [n for p in row["people"] for n in _person_names(p)]
        return CompanyCheck(
            "verified",
            source="TWSE" if row["market"] == "TW" else "TPEx",
            symbol=f"{row['code']}.{row['market']}",
            name=row["full"],
            aliases=tuple(dict.fromkeys([*official, *kept])),
            people=tuple(dict.fromkeys([*registry_people, *[p for p in llm_people if _in_question(p, question)]])),
            dropped=tuple(dropped),
        )

    anchors = [a for a in llm_aliases if _in_question(a, question)] or llm_aliases

    # 2. Finnhub (Latin names / tickers only)
    latin = [a for a in llm_aliases if _is_latin(a) and not a.isdigit()]
    api_key = finnhub_api_key()
    if not latin:
        return CompanyCheck("unverified", detail="沒有可查詢的英文名稱或代碼",
                            aliases=tuple(anchors), people=tuple(llm_people))
    if not api_key:
        return CompanyCheck("skipped", aliases=tuple(llm_aliases), people=tuple(llm_people))

    saw_results = False
    try:
        for query in latin[:3]:
            results = _finnhub_search(query, api_key)
            saw_results = saw_results or bool(results)
            for item in results:
                if not _finnhub_consistent(item, latin):
                    continue
                name = str(item.get("description") or "").strip()
                symbol = str(item.get("displaySymbol") or item.get("symbol"))
                first = _first_word(name)
                kept, dropped = [], []
                for alias in llm_aliases:
                    ok = (not _is_latin(alias)) or alias.upper() in {symbol.upper(), symbol.upper().split(".")[0]} \
                        or _first_word(alias) == first
                    (kept if ok else dropped).append(alias)
                return CompanyCheck(
                    "verified", source="Finnhub", symbol=symbol, name=name,
                    aliases=tuple(dict.fromkeys([*kept, name])),
                    people=tuple(llm_people), dropped=tuple(dropped),
                )
    except (HTTPError, URLError, TimeoutError, ValueError, OSError) as error:
        return CompanyCheck("unverified", detail=f"Finnhub 查詢失敗：{error}",
                            aliases=tuple(anchors), people=tuple(llm_people))

    status = "unverified" if saw_results else "not_found"
    return CompanyCheck(
        status,
        detail="有搜尋結果但名稱與代碼都對不上" if saw_results else "",
        aliases=tuple(anchors),
        people=tuple(llm_people),
        dropped=tuple(a for a in llm_aliases if a not in anchors),
    )
