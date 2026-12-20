import json

from langchain_core.tools import tool

from technical_analysis.rag import rerank_or_fallback, retrieve


@tool(parse_docstring=True)
def explain_concept(question: str) -> str:
    """Look up the technical-analysis knowledge base: what a chart pattern, indicator or term means, and the
    market psychology behind it (why it is read as bullish or bearish, what makes it fail). Use it whenever the
    user asks what something means or why a pattern suggests a rise or a fall, and when explaining a result of
    detect_pattern. Answer from the returned passages. It does not know news or events about specific companies.

    Args:
        question: The user's question in their own words, such as "頭肩頂為什麼代表會跌" or "什麼是頸線".
    """
    try:
        docs = retrieve(question, k=8)
        if not docs:
            return json.dumps({"error": "知識庫是空的，請先執行 uv run python scripts/pattern/build_knowledge.py。"}, ensure_ascii=False)
        best, used_rerank = rerank_or_fallback(question, docs, top_n=3)
    except Exception as e:
        return json.dumps({"error": f"查詢知識庫失敗：{e}"}, ensure_ascii=False)
    res = [{"title": d.metadata["title"], "category": d.metadata["category"],
            "score": round(float(d.metadata.get("relevance_score", 0)), 2), "text": d.page_content} for d in best]
    note = "以上是知識庫中最相關的段落，請根據這些內容回答，不要加入段落裡沒有的說法。"
    if not used_rerank:
        note += "（本次直接採用 Embedding 相似度 Top-3，未經 Rerank 重排。）"
    return json.dumps({"tool": "explain_concept", "rerank_used": used_rerank, "results": res, "note": note},
                      ensure_ascii=False)
