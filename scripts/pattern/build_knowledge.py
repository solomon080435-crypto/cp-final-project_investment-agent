import time

from dotenv import load_dotenv

load_dotenv()

from technical_analysis.rag import DB_DIR, build_index, load_knowledge, retrieve


def main():
    n = len(load_knowledge())
    print(f"正在把 {n} 則知識做 embedding，存進 {DB_DIR} ……")
    t = time.time()
    db = build_index()
    print(f"完成，共 {db._collection.count()} 則，花了 {time.time() - t:.1f} 秒。")
    q = "頭肩頂為什麼代表會跌"
    print(f"\n測試搜尋：「{q}」")
    for i, d in enumerate(retrieve(q, k=3), 1):
        print(f"  {i}. {d.metadata['title']}")


if __name__ == "__main__":
    main()
