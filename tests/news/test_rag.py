import json
import math

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from news_research import embeddings, rag
from news_research.models import SourceDocument
from technical_analysis import rag as ta_rag
from technical_analysis import tools_knowledge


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


class CharBagEmbeddings(Embeddings):
    """Deterministic offline embedder that works for Chinese/English strings."""

    chars = "頭肩頂底頸線突破缺口量價型態偏空多頭均線支撐壓力"

    def _embed(self, text: str) -> list[float]:
        vec = [float(text.count(ch)) for ch in self.chars]
        vec.append(1.0)
        norm = math.sqrt(sum(x * x for x in vec))
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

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


def test_chroma_dir_isolates_by_provider_and_model(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
    nvidia_dir = embeddings.chroma_dir_for(tmp_path / "chroma")

    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_EMBED_MODEL", "BAAI/bge-m3")
    local_dir = embeddings.chroma_dir_for(tmp_path / "chroma")

    monkeypatch.setenv("EMBED_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("GEMINI_EMBED_DIM", "768")
    gemini_dir = embeddings.chroma_dir_for(tmp_path / "chroma")

    assert nvidia_dir.name == "nvidia__nvidia--nemotron-3.5-embed-1b"
    assert local_dir.name == "local__BAAI--bge-m3"
    assert gemini_dir.name == "gemini__gemini-embedding-001__d768"
    assert len({nvidia_dir, local_dir, gemini_dir}) == 3


def test_get_embedder_routes_providers_and_sets_nvidia_truncate(monkeypatch):
    captured = {}

    class FakeNVIDIA:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(embeddings, "NVIDIAEmbeddings", FakeNVIDIA)
    monkeypatch.setenv("EMBED_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
    embeddings.get_embedder()
    assert captured == {"model": "nvidia/nemotron-3.5-embed-1b", "truncate": "END"}

    monkeypatch.setenv("EMBED_PROVIDER", "unknown-provider")
    with pytest.raises(ValueError, match="EMBED_PROVIDER"):
        embeddings.get_embedder()


def test_gemini_embeddings_query_batch_normalize_and_retry(monkeypatch):
    calls = []

    class FakeResp:
        def __init__(self, status_code, body=None, text="", headers=None):
            self.status_code = status_code
            self._body = body or {}
            self.text = text
            self.headers = headers or {}
            self.ok = 200 <= status_code < 300

        def json(self):
            return self._body

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json))
        if url.endswith(":embedContent"):
            return FakeResp(200, {"embedding": {"values": [3.0, 4.0]}})
        if len(calls) == 2:
            return FakeResp(429, text="rate limited", headers={"Retry-After": "0"})
        return FakeResp(
            200,
            {"embeddings": [{"values": [0.0, 5.0]}, {"values": [6.0, 8.0]}]},
        )

    monkeypatch.setattr(embeddings.requests, "post", fake_post)
    monkeypatch.setattr(embeddings.time, "sleep", lambda _s: None)
    monkeypatch.delenv("GEMINI_EMBED_DIM", raising=False)

    client = embeddings.GeminiEmbeddings(api_key="test-gemini-key", output_dimensionality=768)
    q_vec = client.embed_query("台積電營收")
    d_vecs = client.embed_documents(["文件一", "文件二"])

    assert q_vec == pytest.approx([0.6, 0.8])
    assert d_vecs[0] == pytest.approx([0.0, 1.0])
    assert d_vecs[1] == pytest.approx([0.6, 0.8])
    assert calls[0][1]["x-goog-api-key"] == "test-gemini-key"
    assert calls[0][2]["taskType"] == "RETRIEVAL_QUERY"
    assert calls[0][2]["outputDimensionality"] == 768
    assert calls[-1][2]["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"


def test_gemini_embeddings_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        embeddings.GeminiEmbeddings()


def test_local_embeddings_supports_query_prompt_when_available(monkeypatch):
    calls = []

    class FakeST:
        prompts = {"query": "Instruct: ..."}

        def encode(self, data, **kwargs):
            calls.append((data, kwargs))
            if isinstance(data, list):
                return [[1.0, 0.0] for _ in data]
            return [0.0, 1.0]

    monkeypatch.setattr(embeddings, "_load_sentence_transformer", lambda _m, _d: FakeST())
    local_emb = embeddings.LocalSentenceTransformerEmbeddings(model="Qwen/Qwen3-Embedding-0.6B", device="cpu")

    assert local_emb.embed_documents(["a", "b"]) == [[1.0, 0.0], [1.0, 0.0]]
    assert local_emb.embed_query("q") == [0.0, 1.0]
    assert calls[1][1]["prompt_name"] == "query"


def test_technical_rag_auto_builds_and_falls_back_when_rerank_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBED_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_EMBED_MODEL", "BAAI/bge-m3")
    monkeypatch.setenv("RERANK_ENABLED", "on")
    monkeypatch.setattr(ta_rag, "DB_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(ta_rag, "get_embedder", CharBagEmbeddings)

    def broken_rerank(_query, _docs, top_n=3):
        raise RuntimeError("[400] Bad Request: DEGRADED function cannot be invoked")

    monkeypatch.setattr(ta_rag, "rerank", broken_rerank)

    raw = tools_knowledge.explain_concept.invoke({"question": "頭肩頂為什麼跌破頸線代表偏空"})
    payload = json.loads(raw)

    assert payload["tool"] == "explain_concept"
    assert payload["rerank_used"] is False
    assert len(payload["results"]) == 3
    assert any("頭肩頂" in item["title"] for item in payload["results"])
    assert (tmp_path / "chroma" / "local__BAAI--bge-m3").exists()


def _fake_gemini(monkeypatch, text):
    from technical_analysis import rag as ta_rag

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    monkeypatch.setenv("RERANK_ENABLED", "on")
    monkeypatch.setenv("RERANK_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(ta_rag.requests, "post", lambda *_args, **_kwargs: Response())
    return ta_rag


def test_gemini_rerank_reorders_and_ignores_bad_indexes(monkeypatch):
    ta_rag = _fake_gemini(monkeypatch, "[2, 99, 2, -1]")
    docs = [Document(page_content=str(i)) for i in range(4)]
    best, used = ta_rag.rerank_or_fallback("q", docs, top_n=3)
    assert used is True
    assert [d.page_content for d in best] == ["2", "0", "1"]


def test_gemini_rerank_falls_back_on_unusable_reply(monkeypatch):
    docs = [Document(page_content=str(i)) for i in range(4)]
    for reply in ("not json", "[]", "[99]"):
        ta_rag = _fake_gemini(monkeypatch, reply)
        best, used = ta_rag.rerank_or_fallback("q", docs, top_n=3)
        assert used is False
        assert [d.page_content for d in best] == ["0", "1", "2"]
