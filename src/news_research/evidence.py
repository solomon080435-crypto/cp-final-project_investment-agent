import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace

from news_research.freshness import TimeWindow, default_window
from news_research.models import Evidence, SourceDocument
from news_research.multi_news_search import search_multi_source_news
from news_research.rag import RAGStore
from news_research.relevance import extract_query_profile, get_query_aliases, topic_score
from news_research.time_leak import is_past_window, trim_later_text
from news_research.tool import (
    create_evidence_tools,
    rag_result_from_tool,
    search_page_result_from_tool,
)

MAX_SEARCH_ATTEMPTS = 5
MIN_SUFFICIENT_EVIDENCE = 2
MAX_REFLECTION_ROUNDS = 1
MAX_EVIDENCE_FOR_LLM = 8


def _dedupe_by_article(items: list[Evidence]) -> list[Evidence]:
    """RAG stores several chunks per article; count each article once
    (keep its best-scoring chunk), so "2 pieces of evidence" really means
    2 different articles."""
    best: dict[str, Evidence] = {}
    for item in items:
        key = item.source or item.title
        current = best.get(key)
        if current is None or (item.relevance or 0) > (current.relevance or 0):
            best[key] = item
    return list(best.values())


class EvidenceNotFoundError(RuntimeError):
    """Raised when neither RAG nor the configured web search provides evidence."""

    def __init__(self, message: str, tool_calls: list[dict[str, str]]) -> None:
        super().__init__(message)
        self.tool_calls = tool_calls


class EvidencePipeline:
    def __init__(
        self,
        store: RAGStore,
        search: Callable[[str], Sequence[SourceDocument]] | None = None,
        *,
        search_page: Callable[[str, int], Sequence[SourceDocument]] | None = None,
        max_search_attempts: int = MAX_SEARCH_ATTEMPTS,
        min_sufficient_evidence: int = MIN_SUFFICIENT_EVIDENCE,
        max_reflection_rounds: int = MAX_REFLECTION_ROUNDS,
        llm=None,
    ) -> None:
        self.store = store
        if search is None and search_page is None:
            self.search = search_multi_source_news
            self.search_page = None
            search_tool_name = "multi_source_news_search"
        else:
            self.search = search
            self.search_page = search_page
            search_tool_name = "web_search_page"
        if max_search_attempts < 1:
            raise ValueError("max_search_attempts must be at least 1.")
        self.max_search_attempts = max_search_attempts
        self.min_sufficient_evidence = min_sufficient_evidence
        self.max_reflection_rounds = max_reflection_rounds
        self.llm = llm
        self._uses_default_provider = search is None and search_page is None
        self.tools = create_evidence_tools(
            store,
            self._page_search,
            search_tool_name=search_tool_name,
        )

    def _page_search(
        self,
        query: str,
        page: int,
        window: TimeWindow,
    ) -> Sequence[SourceDocument]:
        """Adapter: the default provider understands time windows; custom
        providers keep their old (query) / (query, page) signatures and their
        results are still date-filtered by the tools."""
        if self.search_page is not None:
            return self.search_page(query, page)
        if page > 0:
            return []
        if self.search is None:
            raise RuntimeError("A search provider is not configured.")
        if self._uses_default_provider:
            return search_multi_source_news(query, window)
        return self.search(query)

    def _rag_is_enough(self, query: str, existing: list[Evidence]) -> bool:
        if len(existing) < self.min_sufficient_evidence:
            return False
        # Cached articles about the same company but a different story must
        # not stop us from searching the user's actual topic.
        if extract_query_profile(query).topic_keywords:
            return any(topic_score(query, item) > 0 for item in existing)
        return True

    def _reflect_and_rewrite_query(
        self,
        original_query: str,
        tried_queries: list[str],
        aliases: tuple[str, ...],
        raw_found_count: int,
        relevant_count: int,
        fresh_count: int,
    ) -> tuple[str, str]:
        """評估檢索不足的原因，並自動放寬為高命中率的公司核心搜尋詞。"""
        # 挑選最短、最核心的公司名稱（例如 '緯穎' 或 'Wiwynn'），避免長全名或冷門指標導致 0 命中
        core_alias = (
            min(aliases, key=lambda x: (len(x) < 2, len(x)))
            if aliases
            else original_query
        )

        if raw_found_count == 0:
            diagnosis = (
                f"搜尋引擎回傳 0 筆結果（原查詢包含過於冷門的財務指標詞彙），"
                f"必須捨棄冷門指標限制，改以核心公司名稱『{core_alias}』廣域抓取近期新聞。"
            )
            return core_alias, diagnosis

        diagnosis = (
            f"找到 {raw_found_count} 筆新聞，但通過雙重驗證的僅 {fresh_count} 筆（不足 {self.min_sufficient_evidence} 筆），"
            f"改以『{core_alias} 營運』放寬檢索範圍。"
        )
        fallback = f"{core_alias} 營運" if core_alias not in tried_queries else core_alias
        return fallback, diagnosis

    def collect(
        self, query: str, window: TimeWindow | None = None
    ) -> tuple[list[Evidence], bool, list[dict[str, str]]]:
        window = window or default_window()
        window_args = window.to_args()
        rag_result = rag_result_from_tool(
            self.tools.rag_retrieve.invoke({"query": query, **window_args})
        )
        existing = _dedupe_by_article(rag_result.evidence)
        rag_enough = self._rag_is_enough(query, existing)
        tool_calls = [
            {
                "name": self.tools.rag_retrieve.name,
                "status": (
                    "used"
                    if rag_enough
                    else "partial"
                    if existing
                    else "stale"
                    if rag_result.relevant_count
                    else "no_match"
                ),
                "detail": (
                    f"[{window.label()}] 向量檢索 {rag_result.retrieved_count} 筆，相關性合格 "
                    f"{rag_result.relevant_count} 筆，日期合格 "
                    f"{rag_result.fresh_count} 筆（{len(existing)} 篇不同文章）"
                    + ("。" if rag_enough or not existing else "，但不足或與問題主題不符，改為聯網搜尋。")
                ),
            }
        ]
        # 若本地 RAG 已有足夠且切題的證據，直接回傳不聯網
        if rag_enough:
            return self._rank(query, self._without_later_text(existing, window)), False, tool_calls

        # 先將本地已有的少量合格證據納入候選池（後續可與聯網結果合併補強）
        collected_docs_by_identity: dict[str, SourceDocument] = {}
        aliases = get_query_aliases(query)
        tried_queries: list[str] = []
        current_search_query = query

        for round_idx in range(self.max_reflection_rounds + 1):
            tried_queries.append(current_search_query)
            source_statuses: dict[str, dict[str, bool | str]] = {}
            round_sources: dict[str, SourceDocument] = {}

            search_attempts = (
                self.max_search_attempts if self.search_page is not None else 1
            )
            attempts_made = 0
            for page in range(search_attempts):
                # 注意：驗證時仍以原始 query 的實體與指標為準，或放寬指標僅驗證公司主角
                validation_query = query if round_idx == 0 else current_search_query
                page_result = search_page_result_from_tool(
                    self.tools.web_search_page.invoke(
                        {"query": validation_query, "page": page, **window_args}
                    )
                )
                attempts_made += 1
                new_results = 0
                for status in page_result.source_statuses:
                    identity = str(status["key"])
                    if identity not in source_statuses:
                        source_statuses[identity] = status
                        new_results += 1
                for item in page_result.sources:
                    identity = (
                        f"{item.source}\n{item.published_at}"
                        if item.source
                        else f"{item.title}\n{item.text}\n{item.published_at}"
                    )
                    round_sources.setdefault(identity, item)
                    collected_docs_by_identity.setdefault(identity, item)
                if len(collected_docs_by_identity) >= self.min_sufficient_evidence:
                    break
                if page > 0 and new_results == 0:
                    break

            relevant_count = sum(
                status["relevant"] is True for status in source_statuses.values()
            )
            round_online = list(round_sources.values())
            round_label = "初次搜尋" if round_idx == 0 else f"反思重試 #{round_idx}"
            tool_calls.append(
                {
                    "name": self.tools.web_search_page.name,
                    "status": (
                        "success"
                        if round_online
                        else "no_results"
                        if not source_statuses
                        else "stale_results"
                        if relevant_count
                        else "no_relevant_results"
                    ),
                    "detail": (
                        f"[{round_label}｜{window.label()}｜詞彙：{current_search_query}] "
                        f"搜尋 {attempts_made} 頁，找到 {len(source_statuses)} 筆來源，"
                        f"相關性合格 {relevant_count} 筆，日期合格 {len(round_online)} 筆。"
                    ),
                }
            )

            # 結果評估（Evaluator）：總證據數是否已達標？
            total_valid = len(existing) + len(collected_docs_by_identity)
            if total_valid >= self.min_sufficient_evidence:
                break

            # 若未達標且還有反思額度，觸發自我修正（Self-Correction）
            if round_idx < self.max_reflection_rounds:
                next_query, reflection_reason = self._reflect_and_rewrite_query(
                    original_query=query,
                    tried_queries=tried_queries,
                    aliases=aliases,
                    raw_found_count=len(source_statuses),
                    relevant_count=relevant_count,
                    fresh_count=len(round_online),
                )
                tool_calls.append(
                    {
                        "name": "evidence.self_reflection",
                        "status": "retrying",
                        "detail": f"證據不足（目前 {total_valid}/{self.min_sufficient_evidence} 筆）：{reflection_reason} → 改用「{next_query}」重試。",
                    }
                )
                current_search_query = next_query

        current_online = list(collected_docs_by_identity.values())
        if not current_online and not existing:
            raise EvidenceNotFoundError(
                "經過多輪檢索與自我修正重試後，仍未找到符合主角相關性與時效限制的有效證據。",
                tool_calls,
            )

        if current_online:
            # 寫入向量資料庫時，使用最後一輪（較寬鬆通過驗證）的 query 通過 rag_index 防呆檢查
            index_query = current_search_query if len(tried_queries) > 1 else query
            index_result = json.loads(
                self.tools.rag_index.invoke(
                    {
                        "query": index_query,
                        "sources_json": json.dumps(
                            [asdict(item) for item in current_online],
                            ensure_ascii=False,
                        ),
                        **window_args,
                    }
                )
            )
            indexed_count = int(index_result["indexed_chunks"])
            tool_calls.append(
                {
                    "name": self.tools.rag_index.name,
                    "status": "success",
                    "detail": f"將搜尋結果切分並存入向量資料庫（{indexed_count} 個文字區塊）。",
                }
            )

        # 合併「本地既有合格證據」與「新抓取並驗證通過的證據」（依 URL 去重）
        merged_evidence: list[Evidence] = []
        seen_urls: set[str] = set()
        for item in existing:
            if item.source not in seen_urls:
                seen_urls.add(item.source)
                merged_evidence.append(item)

        for item in current_online:
            if item.text.strip() and item.source not in seen_urls:
                seen_urls.add(item.source)
                merged_evidence.append(
                    Evidence(
                        text=item.text[:6000],
                        title=item.title,
                        source=item.source,
                        published_at=item.published_at,
                        aliases=item.aliases,
                    )
                )

        merged_evidence = self._without_later_text(merged_evidence, window)
        if not merged_evidence:
            raise EvidenceNotFoundError(
                "The web search returned no usable source text.",
                tool_calls,
            )
        return self._rank(query, merged_evidence), bool(current_online), tool_calls

    @staticmethod
    def _without_later_text(evidence: list[Evidence], window: TimeWindow) -> list[Evidence]:
        """Past period (quiz mode): cut each article before any update or date after the period (time_leak.py).
        Only what the model reads is cut; the saved copy keeps the full text for normal searches."""
        if not is_past_window(window):
            return evidence
        trimmed = [replace(item, text=trim_later_text(item.text, window)) for item in evidence]
        return [item for item in trimmed if item.text.strip()]

    @staticmethod
    def _rank(query: str, evidence: list[Evidence]) -> list[Evidence]:
        """Most on-topic first, then newest; cap what the LLM has to read."""
        ranked = sorted(
            evidence,
            key=lambda item: (topic_score(query, item), item.published_at or ""),
            reverse=True,
        )
        return ranked[:MAX_EVIDENCE_FOR_LLM]