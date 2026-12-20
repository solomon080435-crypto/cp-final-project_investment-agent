import time

from dotenv import load_dotenv

load_dotenv()

from news_research.embeddings import embed_model_name, embed_provider
from technical_analysis.rag import build_index, get_db_dir, load_knowledge, retrieve


def main():
    n = len(load_knowledge())
    prov = embed_provider()
    model = embed_model_name(prov)
    db_dir = get_db_dir()
    print(f"使用 Embedding：{prov} / {model}")
    print(f"正在把 {n} 則知識做 embedding，存進 {db_dir} ……")
    t = time.time()
    db = build_index()
    print(f"完成，共 {db._collection.count()} 則，花了 {time.time() - t:.1f} 秒。")
    q = "頭肩頂為什麼代表會跌"
    print(f"\n測試搜尋：「{q}」")
    for i, d in enumerate(retrieve(q, k=3, auto_build=False), 1):
        score = d.metadata.get("relevance_score")
        score_str = f"（相似度 {score:.3f}）" if isinstance(score, (int, float)) else ""
        print(f"  {i}. {d.metadata['title']}{score_str}")


if __name__ == "__main__":
    main()
