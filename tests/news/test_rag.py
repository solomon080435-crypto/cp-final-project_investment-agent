from langchain_core.embeddings import Embeddings

from news_research import rag
from news_research.models import SourceDocument


class KeywordEmbeddings(Embeddings):
    vocabulary = {"revenue": 0, "grew": 1, "debt": 2, "increased": 3, "company": 4}

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * len(self.vocabulary)
        for token in text.lower().split():
            if token in self.vocabulary:
                vector[self.vocabulary[token]] = 1.0
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_rag_indexes_retrieves_and_replaces_outdated_source(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "get_embedder", KeywordEmbeddings)
    monkeypatch.setattr(rag, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(rag, "COLLECTION_NAME", "test-investment-sources")
    store = rag.RAGStore()
    source_url = "https://example.test/quarterly-report"

    first_count = store.add_sources(
        [
            SourceDocument(
                title="Quarterly report",
                text="Company revenue grew",
                source=source_url,
                aliases=("2454.TW", "MediaTek Inc", "MediaTek"),
            )
        ]
    )
    initial_results = store.retrieve("revenue", min_relevance=0.5)

    store.add_sources(
        [
            SourceDocument(
                title="Quarterly report",
                text="Company debt increased",
                source=source_url,
            )
        ]
    )
    updated_results = store.retrieve("revenue", min_relevance=0.5)

    assert first_count == 1
    assert initial_results
    assert "revenue" in initial_results[0].text.lower()
    assert initial_results[0].aliases == (
        "2454.TW",
        "MediaTek Inc",
        "MediaTek",
    )
    assert updated_results == []
