"""整合 Agent 的測驗模式：uv run stock-advisor --quiz 20260917~20260929 "問題"   （由 stock_advisor/chat.py 轉過來）"""

import asyncio
import json

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from news_research.config import knowledge_cutoff
from quiz_mode.answer_key import actual_moves, codes_from_tool_calls, describe
from quiz_mode.session import QUIZ_EXCLUDED_TOOLS, activate, cutoff_day, parse_range

QUIZ_RULES = """
測驗模式（回測）規則（優先於上面所有規則）：
- 假設今天是 {end}。工具只會給你 {start} 到 {end} 的新聞，以及 {end}（含）以前的股價。
- 只能根據工具結果回答，不要使用你自己知道的、{end} 之後發生的任何事。
- show_chart 在測驗模式中只會繪製 {end}（含）以前的歷史股價。
- 回答最後一定要加一段「## 預測（測驗模式）」，三行：
  方向：偏多／偏空／無法判斷
  信心：低／中／高
  依據：引用工具結果裡的日期與數字（新聞、型態、回測、選股都可以）
- 仍然不能說「建議買入／賣出」，也不能保證會漲或會跌。
"""


async def _run(range_text: str, question: str, thinking: bool | None) -> None:
    from technical_analysis.chat import ask, text_of
    from stock_advisor.agent import PERSONA, get_team_llm, load_tools, thinking_enabled

    window = parse_range(range_text)
    end = cutoff_day(window)
    start = window.label().split(" ", 1)[1].split("~")[0].strip()
    print(f"測驗模式：只使用 {start} ~ {end}（台灣時間）的新聞，以及 {end} 以前的股價。")
    print(f"思考模式：{'開啟' if thinking_enabled(thinking) else '關閉'}")
    if window.end.date() < knowledge_cutoff():
        print(f"⚠ 結束日早於模型知識截止參考日 {knowledge_cutoff()}，模型可能已經從訓練資料知道結果，測驗會失真。")

    cfg = {"configurable": {"thread_id": "quiz"}}
    with activate(window):
        tools = [t for t in await load_tools() if t.name not in QUIZ_EXCLUDED_TOOLS]
        agent = create_agent(model=get_team_llm(thinking), tools=tools,
                             system_prompt=PERSONA + QUIZ_RULES.format(start=start, end=end),
                             checkpointer=InMemorySaver())
        result = await ask(agent, question, cfg)
        if not text_of(result["messages"][-1]).strip():
            result = await ask(agent, "你剛剛沒有產生回答。請回答我上一個問題，最後加上預測段落。", cfg)

    calls = [c for m in result["messages"] for c in (getattr(m, "tool_calls", None) or [])]
    for c in calls:
        print(f"  → 呼叫 {c['name']}({json.dumps(c['args'], ensure_ascii=False)})")
    print("\nStockAgent：" + (text_of(result["messages"][-1]).strip() or "（沒有產生回答）"))

    # 對答案（已經離開測驗模式，可以看截止日之後的資料）
    codes = codes_from_tool_calls(calls)
    print("\n對答案（截止日之後的實際股價）：")
    if not codes:
        print("  這次沒有呼叫到特定股票，請自行查詢。")
    for code in codes:
        try:
            print(describe(actual_moves(code, end)))
        except Exception as error:  # noqa: BLE001
            print(f"  {code}：查不到（{error}）")


def run(range_text: str, question: str, thinking: bool | None = None) -> None:
    asyncio.run(_run(range_text, question, thinking))
