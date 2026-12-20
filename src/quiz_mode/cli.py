"""整合 Agent 的測驗模式（由 stock_advisor/chat.py 轉過來）：

    uv run stock-advisor --quiz 20261020~20261030 --stock 2330        # 指定股票：題目、股票、日期都由程式決定（建議）
    uv run stock-advisor --quiz 20261020~20261030 "台積電會漲嗎？"      # 自由提問：股票由 Agent 自己判斷

實際流程在 runner.py（終端機、run_quiz 工具、批次測驗共用）；這裡只負責印出來。
"""

import asyncio
import json

from quiz_mode.answer_key import describe
from quiz_mode.runner import QUIZ_RULES, run_quiz_once, window_text

__all__ = ["QUIZ_RULES", "print_result", "run"]


def print_result(result: dict) -> None:
    for call in result["tool_calls"]:
        print(f"  → 呼叫 {call['name']}({json.dumps(call['args'], ensure_ascii=False)})")
    print("\nStockAgent：" + (result["answer"] or "（沒有產生回答）"))

    prediction = result["prediction"]
    print("\n程式讀到的預測：", end="")
    if prediction:
        print(f"{prediction['stock'] or '（沒寫股票）'}　方向 {prediction['direction']}　信心 {prediction['confidence']}")
    else:
        print("讀不到（格式錯誤：" + "；".join(result["format_errors"][-1:]) + "）")
    if result["format_errors"] and prediction:
        print(f"  （格式錯了 {len(result['format_errors'])} 次，請 Agent 重寫後讀到）")

    print("\n對答案（截止日之後的實際股價）：")
    if not result["answer_key"]:
        print("  這次沒有呼叫到特定股票，請自行查詢。")
    for move in result["answer_key"]:
        print(describe(move))
    scored = result["score"]
    if scored:
        marks = {True: "✓ 對", False: "✗ 錯", None: "— 不計分"}
        parts = [f"{r['days']} 日後 {marks[r['correct']]}" for r in scored["results"]]
        print(f"\n計分（{scored['code']}，方向 {scored['direction']}）：" + ("、".join(parts) or "之後還沒有股價資料"))


async def _run(range_text: str, question: str, thinking: bool | None, stock: str | None) -> None:
    from stock_advisor.agent import thinking_enabled

    code = None
    if stock:  # 指定股票：檢查股票與日期，問題沒給就用標準問題
        from quiz_mode.assigned import question_for, validate

        start_text, _, end_text = range_text.partition("~")
        checked = validate(stock, start_text, end_text)
        code, range_text = checked["code"], checked["range"]
        question = question_for(checked, question)
        print(f"指定股票：{checked['name']}（{code}）　問題：{question}")
    _window, start, end = window_text(range_text)
    print(f"測驗模式：只使用 {start} ~ {end}（台灣時間）的新聞，以及 {end} 以前的股價。")
    print(f"思考模式：{'開啟' if thinking_enabled(thinking) else '關閉'}")
    result = await run_quiz_once(range_text, question, thinking, stock=code)
    for warning in result["warnings"]:
        print(f"⚠ {warning}")
    print_result(result)


def run(range_text: str, question: str = "", thinking: bool | None = None, stock: str | None = None) -> None:
    asyncio.run(_run(range_text, question or "", thinking, stock))
