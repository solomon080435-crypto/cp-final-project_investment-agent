import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from langchain_core.tools import BaseTool, tool

from news_research.freshness import TimeWindow, accepts, window_from_args
from news_research.models import Evidence, SourceDocument
from news_research.rag import RAGStore
from news_research.relevance import is_relevant

if TYPE_CHECKING:
    from news_research.evidence import EvidencePipeline


@dataclass(frozen=True)
class EvidenceTools:
    rag_retrieve: BaseTool
    web_search_page: BaseTool
    rag_index: BaseTool

    @property
    def all(self) -> list[BaseTool]:
        return [self.rag_retrieve, self.web_search_page, self.rag_index]


@dataclass(frozen=True)
class RAGRetrieveResult:
    retrieved_count: int
    relevant_count: int
    fresh_count: int
    evidence: list[Evidence]


@dataclass(frozen=True)
class SearchPageResult:
    found_count: int
    relevant_count: int
    fresh_count: int
    source_statuses: list[dict[str, bool | str]]
    sources: list[SourceDocument]


def create_evidence_tools(
    store: RAGStore,
    search_page: Callable[[str, int, TimeWindow], Sequence[SourceDocument]],
    *,
    search_tool_name: str = "web_search_page",
) -> EvidenceTools:
    @tool("rag_retrieve")
    def rag_retrieve(query: str, start: str = "", end: str = "", mode: str = "") -> str:
        """Retrieve relevant RAG evidence published inside the time window
        (ISO start/end + mode recent|requested|quiz; empty = recent default)."""
        window = window_from_args(start, end, mode)
        retrieved = store.retrieve(query)
        relevant = [item for item in retrieved if is_relevant(query, item)]
        current = [item for item in relevant if accepts(query, item, window)]
        return json.dumps(
            {
                "retrieved_count": len(retrieved),
                "relevant_count": len(relevant),
                "fresh_count": len(current),
                "evidence": [asdict(item) for item in current],
            },
            ensure_ascii=False,
        )

    @tool(search_tool_name)
    def search_page_tool(
        query: str, page: int, start: str = "", end: str = "", mode: str = ""
    ) -> str:
        """Search one page inside the time window and return only relevant,
        in-window, source-backed documents."""
        window = window_from_args(start, end, mode)
        results = list(search_page(query, page, window))
        relevant = [item for item in results if is_relevant(query, item)]
        relevance_by_identity = {
            (
                f"{item.source}\n{item.published_at}"
                if item.source
                else f"{item.title}\n{item.text}\n{item.published_at}"
            ): item
            for item in relevant
        }
        current_by_identity = {
            identity: item
            for identity, item in relevance_by_identity.items()
            if accepts(query, item, window)
        }
        source_keys = [
            f"{item.source}\n{item.published_at}"
            if item.source
            else f"{item.title}\n{item.text}\n{item.published_at}"
            for item in results
        ]
        return json.dumps(
            {
                "found_count": len(results),
                "relevant_count": len(relevance_by_identity),
                "fresh_count": len(current_by_identity),
                "source_statuses": [
                    {
                        "key": key,
                        "relevant": key in relevance_by_identity,
                        "fresh": key in current_by_identity,
                    }
                    for key in dict.fromkeys(source_keys)
                ],
                "sources": [
                    asdict(item) for item in current_by_identity.values()
                ],
            },
            ensure_ascii=False,
        )

    @tool("rag_index")
    def rag_index(
        query: str, sources_json: str, start: str = "", end: str = "", mode: str = ""
    ) -> str:
        """Index only relevant, in-window source documents in Chroma."""
        window = window_from_args(start, end, mode)
        try:
            records = json.loads(sources_json)
        except json.JSONDecodeError as error:
            raise ValueError("sources_json must be valid JSON.") from error
        if not isinstance(records, list) or not records:
            raise ValueError("At least one source document is required.")

        sources = []
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Every source must be a JSON object.")
            if not all(
                isinstance(record.get(field), str)
                for field in ("title", "text", "source")
            ):
                raise ValueError("Every source needs string title, text, and source fields.")
            published_at = record.get("published_at", "")
            if not isinstance(published_at, str):
                raise ValueError("Source published_at must be a string.")
            aliases = record.get("aliases", [])
            if not isinstance(aliases, list) or not all(
                isinstance(alias, str) for alias in aliases
            ):
                raise ValueError("Source aliases must be a list of strings.")
            sources.append(
                SourceDocument(
                    title=record["title"],
                    text=record["text"],
                    source=record["source"],
                    published_at=published_at,
                    aliases=tuple(aliases),
                )
            )

        invalid_sources = [
            item
            for item in sources
            if not is_relevant(query, item) or not accepts(query, item, window)
        ]
        if invalid_sources:
            raise ValueError(
                "Stale, undated, or irrelevant source documents cannot be indexed."
            )

        indexed_count = store.add_sources(sources)
        return json.dumps(
            {
                "indexed_sources": len(sources),
                "indexed_chunks": indexed_count,
            },
            ensure_ascii=False,
        )

    return EvidenceTools(
        rag_retrieve=rag_retrieve,
        web_search_page=search_page_tool,
        rag_index=rag_index,
    )


def create_news_research_tool(pipeline: "EvidencePipeline") -> BaseTool:
    """將完整的新聞情報檢索、驗證與自我修正管線打包成高階 Agent Tool。"""

    @tool("research_company_news")
    def research_company_news(
        query: str, start: str = "", end: str = "", mode: str = ""
    ) -> str:
        """檢索目標公司在指定時間窗內的財經新聞、市場動態、營收與產業事件（內建本地 RAG 優先、多源爬蟲、主角相關性驗證與自動反思重試）。start/end 為 ISO 時間，mode 為 recent|requested|quiz；留空代表近期預設。"""
        window = window_from_args(start, end, mode)
        evidence, used_web, tool_calls = pipeline.collect(query, window)
        return json.dumps(
            {
                "used_web": used_web,
                "tool_calls": tool_calls,
                "evidence": [asdict(item) for item in evidence],
            },
            ensure_ascii=False,
        )

    return research_company_news


def rag_result_from_tool(payload: str) -> RAGRetrieveResult:
    result = json.loads(payload)
    if not isinstance(result, dict) or not isinstance(result.get("evidence"), list):
        raise ValueError("RAG tool returned an invalid evidence payload.")
    evidence = []
    for record in result["evidence"]:
        if not isinstance(record, dict):
            raise ValueError("RAG tool returned an invalid evidence record.")
        aliases = record.get("aliases", [])
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) for alias in aliases
        ):
            raise ValueError("RAG evidence aliases must be a list of strings.")
        evidence.append(Evidence(**{**record, "aliases": tuple(aliases)}))
    return RAGRetrieveResult(
        retrieved_count=int(result["retrieved_count"]),
        relevant_count=int(result["relevant_count"]),
        fresh_count=int(result["fresh_count"]),
        evidence=evidence,
    )


def search_page_result_from_tool(payload: str) -> SearchPageResult:
    result = json.loads(payload)
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("source_statuses"), list)
        or not isinstance(result.get("sources"), list)
    ):
        raise ValueError("Web search tool returned an invalid source payload.")
    sources = []
    for record in result["sources"]:
        if not isinstance(record, dict):
            raise ValueError("Web source aliases must be a list of strings.")
        aliases = record.get("aliases", [])
        if not isinstance(aliases, list) or not all(
            isinstance(alias, str) for alias in aliases
        ):
            raise ValueError("Web source aliases must be a list of strings.")
        sources.append(SourceDocument(**{**record, "aliases": tuple(aliases)}))
    return SearchPageResult(
        found_count=int(result["found_count"]),
        relevant_count=int(result["relevant_count"]),
        fresh_count=int(result["fresh_count"]),
        source_statuses=result["source_statuses"],
        sources=sources,
    )