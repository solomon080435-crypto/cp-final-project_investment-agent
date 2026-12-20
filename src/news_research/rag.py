import hashlib
import json
from collections.abc import Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from news_research.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    minimum_relevance,
)
from news_research.embeddings import chroma_dir_for
from news_research.llm import get_embedder
from news_research.models import Evidence, SourceDocument


def _aliases_from_metadata(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, str):
        raise ValueError("Stored source aliases must be a JSON string.")
    try:
        aliases = json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError("Stored source aliases are not valid JSON.") from error
    if not isinstance(aliases, list) or not all(
        isinstance(alias, str) for alias in aliases
    ):
        raise ValueError("Stored source aliases must be a list of strings.")
    return tuple(aliases)


class RAGStore:
    def __init__(self) -> None:
        self._store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=get_embedder(),
            persist_directory=str(chroma_dir_for(CHROMA_DIR)),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=1200,
            chunk_overlap=150,
        )

    def retrieve(
        self,
        query: str,
        *,
        k: int = 16,
        min_relevance: float | None = None,
    ) -> list[Evidence]:
        threshold = minimum_relevance() if min_relevance is None else min_relevance
        if not 0 <= threshold <= 1:
            raise ValueError("min_relevance must be between 0 and 1.")

        matches = self._store.similarity_search_with_relevance_scores(query, k=k)
        evidence = []
        for document, score in matches:
            if score < threshold:
                continue
            metadata = document.metadata
            evidence.append(
                Evidence(
                    text=document.page_content,
                    title=str(metadata.get("title", "Untitled source")),
                    source=str(metadata.get("source", "Unknown source")),
                    published_at=str(metadata.get("published_at", "")),
                    relevance=float(score),
                    aliases=_aliases_from_metadata(metadata.get("aliases")),
                )
            )
        return evidence

    def add_sources(self, sources: Sequence[SourceDocument]) -> int:
        documents: list[Document] = []
        ids: list[str] = []
        ids_by_source: dict[str, set[str]] = {}
        existing_ids_by_source: dict[str, set[str]] = {}

        for source in sources:
            if not source.text.strip():
                continue
            if not source.title.strip() or not source.source.strip():
                raise ValueError("Every indexed source must have a title and source URL/path.")
            if source.source not in existing_ids_by_source:
                existing = self._store.get(where={"source": source.source})
                existing_ids_by_source[source.source] = set(existing["ids"])
            chunks = self._splitter.split_text(source.text)
            for index, chunk in enumerate(chunks):
                metadata = {
                    "title": source.title,
                    "source": source.source,
                    "published_at": source.published_at,
                    "chunk": index,
                    "aliases": json.dumps(source.aliases, ensure_ascii=False),
                }
                documents.append(Document(page_content=chunk, metadata=metadata))
                identity = (
                    f"{source.source}\n{source.title}\n{source.published_at}\n{index}\n{chunk}"
                )
                document_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
                ids.append(document_id)
                ids_by_source.setdefault(source.source, set()).add(document_id)

        if not documents:
            return 0
        self._store.add_documents(documents, ids=ids)

        for source, existing_ids in existing_ids_by_source.items():
            stale_ids = existing_ids - ids_by_source.get(source, set())
            if stale_ids:
                self._store.delete(ids=sorted(stale_ids))
        return len(documents)

    def evidence_from_sources(
        self,
        sources: Sequence[SourceDocument],
    ) -> list[Evidence]:
        evidence: list[Evidence] = []
        for source in sources:
            if source.text.strip():
                evidence.append(
                    Evidence(
                        text=source.text[:6000],
                        title=source.title,
                        source=source.source,
                        published_at=source.published_at,
                        aliases=source.aliases,
                    )
                )
        return evidence
