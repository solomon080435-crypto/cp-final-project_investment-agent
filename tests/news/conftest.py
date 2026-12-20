"""新聞套件測試的共用設定：讓測試完全離線、結果固定。

v0.2.0 起，新聞套件用「一次 LLM 呼叫」（relevance.extract_query_profile）判斷問題在問哪家公司、
要搜什麼字，再到證交所／Finnhub 核對公司（company_check.verify_company）。
舊測試寫在這之前，沒有替換這一步，所以跑測試時會真的去叫模型和網路：沒有 API key 就全部失敗，
有 key 時結果也每次不同。

這裡用一張小表模擬規劃器的輸出（NVIDIA、台積電、聯發科、測試用的 Example Microsystems），
每個測試自動套用。測試檔自己再 monkeypatch extract_query_profile 時（例如 test_quiz_and_planner.py），
以測試檔的為準。
"""

import re

import pytest

from news_research import evidence, multi_news_search, relevance
from news_research.relevance import QueryProfile

# 公司 → 別名（第一個是代號，第二個是英文搜尋用的名稱）
COMPANIES: dict[str, tuple[str, ...]] = {
    "NVDA": ("NVDA", "NVIDIA", "Nvidia", "NVIDIA Corporation", "輝達"),
    "TSM": ("TSM", "TSMC", "Taiwan Semiconductor", "台積電"),
    "2454": ("2454", "MediaTek", "聯發科"),
    "EXM": ("EXM", "Example Microsystems", "Example Microsystems Inc"),
}
PEOPLE = {"NVDA": ("Jensen Huang", "黃仁勳")}
TOPICS = {
    "營收": "revenue", "revenue": "revenue", "風險": "investment risk", "risk": "investment risk",
    "earnings": "earnings", "財報": "earnings",
}
DATE_RANGE = re.compile(r"\bin (20\d\d)\b")


def _mentions(query: str, alias: str) -> bool:
    if re.search(r"[\u3400-\u9fff]", alias):
        return alias in query
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", query, re.IGNORECASE) is not None


def fake_profile(query: str) -> QueryProfile:
    """規劃器的離線替身：照表找公司與主題，不叫模型、不連網路。"""
    symbol = next((s for s, names in COMPANIES.items() if any(_mentions(query, n) for n in names)), None)
    topics = list(dict.fromkeys(en for zh, en in TOPICS.items() if _mentions(query, zh)))
    year = DATE_RANGE.search(query)
    if symbol is None:
        return QueryProfile(aliases=[], english_query=query, chinese_query=query, topic_keywords=topics)
    aliases = list(COMPANIES[symbol])
    english = " ".join([f'"{aliases[1]}"', *topics])
    return QueryProfile(
        aliases=aliases,
        related_names=list(PEOPLE.get(symbol, ())),
        topic_keywords=topics,
        english_query=english,
        chinese_query=" ".join([aliases[-1], *topics]),
        start_date=f"{year.group(1)}-01-01" if year else "",
        end_date=f"{year.group(1)}-12-31" if year else "",
    )


@pytest.fixture(autouse=True)
def offline_query_planner(monkeypatch):
    for module in (relevance, evidence, multi_news_search):
        monkeypatch.setattr(module, "extract_query_profile", fake_profile)
