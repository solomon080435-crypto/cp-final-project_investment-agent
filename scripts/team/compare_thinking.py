"""整合 Agent：思考模式開／關，各問同一組問題，比較選對工具沒、花多久、有沒有回答。

    uv run python scripts/team/compare_thinking.py            （每題各問一次，結果寫到 docs/team_thinking_check.md）

不會呼叫 show_chart（會在電腦上開視窗）。每個問題用新的對話，互不影響。
"""

import asyncio
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from technical_analysis.chat import ask, text_of  # noqa: E402
from stock_advisor.agent import build_agent  # noqa: E402

QUESTIONS = [
    ("台股 RSI 低於 30 的有哪些？", "screen_stock"),
    ("美股最近一個月漲最多的 5 檔", "screen_stock"),
    ("台積電現在有什麼技術型態？", "detect_pattern"),
    ("頭肩頂為什麼代表會跌？", "explain_concept"),
    ("台積電最近為什麼跌？", "research_news"),
]


async def run(thinking: bool) -> list[dict]:
    agent = await build_agent(thinking)
    rows = []
    for n, (question, expected) in enumerate(QUESTIONS):
        cfg = {"configurable": {"thread_id": f"check-{thinking}-{n}"}}
        start = time.time()
        try:
            result = await ask(agent, question, cfg)
            msgs = result["messages"]
            calls = [c["name"] for m in msgs for c in (getattr(m, "tool_calls", None) or [])]
            answer = text_of(msgs[-1]).strip()
            error = ""
        except Exception as e:  # noqa: BLE001
            calls, answer, error = [], "", f"{type(e).__name__}: {e}"[:200]
        rows.append({"thinking": "on" if thinking else "off", "question": question, "expected": expected,
                     "calls": calls, "ok": expected in calls, "seconds": round(time.time() - start),
                     "answered": bool(answer), "answer": answer, "error": error})
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "answer"}, ensure_ascii=False), flush=True)
    return rows


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    rows = asyncio.run(run(False)) + asyncio.run(run(True))
    lines = ["# 整合 Agent：思考模式開／關的工具選擇比較", "",
             "| 思考 | 問題 | 應該用 | 實際呼叫 | 選對 | 秒 | 有回答 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['thinking']} | {r['question']} | {r['expected']} | {', '.join(r['calls']) or r['error'] or '（無）'} "
                     f"| {'✓' if r['ok'] else '✗'} | {r['seconds']} | {'✓' if r['answered'] else '✗'} |")
    lines.append("\n## 回答全文\n")
    for r in rows:
        lines.append(f"### 思考 {r['thinking']}｜{r['question']}\n\n{r['answer'] or r['error'] or '（沒有回答）'}\n")
    out = Path(__file__).resolve().parents[2] / "docs" / "team_thinking_check.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"寫入 {out}")


if __name__ == "__main__":
    main()
