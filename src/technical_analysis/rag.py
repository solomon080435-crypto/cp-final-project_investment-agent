import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, NVIDIARerank

from technical_analysis.llm import EMBED_MODEL, RERANK_MODEL

ROOT = Path(__file__).resolve().parent.parent.parent
KB = ROOT / "data" / "knowledge.json"
DB_DIR = str(ROOT / "data" / "chroma")
COLLECTION = "knowledge"


def load_knowledge() -> list[dict]:
    with open(KB, encoding="utf-8") as f:
        return json.load(f)


def get_embedder() -> NVIDIAEmbeddings:
    return NVIDIAEmbeddings(model=EMBED_MODEL)


def build_index() -> Chroma:
    kb = load_knowledge()
    docs = [Document(page_content=f"{x['title']}（{x['category']}）\n{x['text']}",
                     metadata={"id": x["id"], "title": x["title"], "category": x["category"]}) for x in kb]
    db = Chroma(collection_name=COLLECTION, embedding_function=get_embedder(), persist_directory=DB_DIR)
    db.reset_collection()
    db.add_documents(docs, ids=[x["id"] for x in kb])
    return db


def retrieve(query: str, k: int = 8) -> list[Document]:
    db = Chroma(collection_name=COLLECTION, embedding_function=get_embedder(), persist_directory=DB_DIR)
    return db.similarity_search(query, k=k)


def rerank(query: str, docs: list[Document], top_n: int = 3) -> list[Document]:
    return NVIDIARerank(model=RERANK_MODEL, top_n=top_n).compress_documents(docs, query)
