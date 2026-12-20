import json
import os
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIARerank

from news_research.embeddings import chroma_dir_for, get_embedder as _get_embedder
from technical_analysis.llm import RERANK_MODEL

ROOT = Path(__file__).resolve().parent.parent.parent
KB = ROOT / "data" / "knowledge.json"
DB_DIR = str(ROOT / "data" / "chroma")
COLLECTION = "knowledge"


def load_knowledge() -> list[dict]:
    with open(KB, encoding="utf-8") as f:
        return json.load(f)


def get_embedder() -> Embeddings:
    return _get_embedder()


def get_db_dir() -> str:
    """Return the per-(provider, model) Chroma directory under DB_DIR."""
    return str(chroma_dir_for(DB_DIR))


def rerank_enabled() -> bool:
    value = os.getenv("RERANK_ENABLED", "on").strip().casefold() or "on"
    if value not in {"on", "off"}:
        raise ValueError("RERANK_ENABLED must be 'on' or 'off'.")
    return value == "on"


def _open_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=get_embedder(),
        persist_directory=get_db_dir(),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index() -> Chroma:
    kb = load_knowledge()
    docs = [
        Document(
            page_content=f"{x['title']}（{x['category']}）\n{x['text']}",
            metadata={"id": x["id"], "title": x["title"], "category": x["category"]},
        )
        for x in kb
    ]
    db = _open_store()
    db.reset_collection()
    db.add_documents(docs, ids=[x["id"] for x in kb])
    return db


def retrieve(query: str, k: int = 8, *, auto_build: bool = True) -> list[Document]:
    db = _open_store()
    if auto_build and db._collection.count() == 0:
        db = build_index()
    matches = db.similarity_search_with_relevance_scores(query, k=k)
    docs: list[Document] = []
    for doc, score in matches:
        doc.metadata = {**doc.metadata, "relevance_score": float(score)}
        docs.append(doc)
    return docs


def rerank(query: str, docs: list[Document], top_n: int = 3) -> list[Document]:
    if not docs:
        return []
    if not rerank_enabled():
        return docs[:top_n]
    return list(NVIDIARerank(model=RERANK_MODEL, top_n=top_n).compress_documents(docs, query))


def rerank_or_fallback(query: str, docs: list[Document], top_n: int = 3) -> tuple[list[Document], bool]:
    """Rerank retrieved passages; fall back to embedding top_n when disabled or unavailable."""
    if not docs:
        return [], False
    if not rerank_enabled():
        return docs[:top_n], False
    try:
        best = rerank(query, docs, top_n=top_n)
        return (best, True) if best else (docs[:top_n], False)
    except Exception:
        return docs[:top_n], False
