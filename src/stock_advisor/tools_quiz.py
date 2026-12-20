"""run_quiz 工具：在聊天中讓 Agent「考自己」— 回到過去某一天預測，程式對答案。

分工：
- LLM 只負責「填空」：股票、開始日、結束日、問題。填錯（日期格式、結束日太新、股票不存在）會收到說明，照著改再呼叫一次。
- 程式負責其他全部：另開一個程式、全新的 Agent、打開測驗模式（quiz_mode）、讀預測段落（格式錯就請它重寫）、用之後真正的股價計分。
- 股票與日期的檢查、問題的產生都在 quiz_mode/assigned.py，和終端機、批次測驗、網頁按鈕共用。
- 這個工具適合「展示一題」；要算準確率（很多題、題目事先決定）請用批次程式，不要讓 LLM 自己挑題目。
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from langchain_core.tools import tool

from quiz_mode.assigned import question_for, validate
from quiz_mode.json_cli import MARKER

ROOT = Path(__file__).resolve().parents[2]
QUIZ_TIMEOUT_SECONDS = 900
ANSWER_EXCERPT_CHARS = 1500


def _error(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


def _summarize(result: dict, checked: dict) -> dict:
    prediction = result.get("prediction")
    return {
        "tool": "run_quiz",
        "stock": {"code": checked["code"], "name": checked["name"]},
        "period": result.get("period"),
        "prediction": prediction,
        "prediction_format_errors": result.get("format_errors", []),
        "score": result.get("score"),
        "answer_key": result.get("answer_key", []),
        "quiz_tools_used": [c["name"] for c in result.get("tool_calls", [])],
        "quiz_answer_excerpt": (result.get("answer") or "")[-ANSWER_EXCERPT_CHARS:],
        "notes": checked["notes"] + result.get("warnings", []),
        "how_to_read": "score.results 的 correct：true＝方向對、false＝方向錯、null＝無法判斷或沒有資料（不計分）。一題的對錯不代表準確率。",
    }


@tool(parse_docstring=True)
def run_quiz(stock: str, start: str, end: str, question: str = "") -> str:
    """Quiz the agent on the past: a fresh agent only sees news from start to end and prices up to end,
    predicts the stock's direction, then code checks the prediction against the real prices 1, 5 and 20
    trading days after end. Use it when the user asks to test / 考考 / 回測 the agent on a past date.
    It takes about 1-5 minutes; tell the user to wait. If the result has "error", fix the argument it
    names and call again.

    Args:
        stock: One stock code or name, e.g. "2330", "台積電", or "NVDA".
        start: First day of the news period, YYYYMMDD, e.g. "20261020".
        end: Last day (the cutoff), YYYYMMDD, e.g. "20261030". Must be before today.
        question: Optional question for the quiz agent; default asks whether the stock will rise or fall over the next month.
    """
    try:
        checked = validate(stock, start, end)
    except ValueError as error:
        return _error(str(error))
    quiz_question = question_for(checked, question)

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    command = [sys.executable, "-m", "quiz_mode.json_cli", checked["range"], quiz_question, "--stock", checked["code"]]
    try:
        completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=QUIZ_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        return _error(f"測驗超過 {QUIZ_TIMEOUT_SECONDS // 60} 分鐘沒有完成（NVIDIA 伺服器可能很慢），請稍後再試。")
    lines = [line for line in completed.stdout.splitlines() if line.startswith(MARKER)]
    if not lines:
        tail = (completed.stderr or completed.stdout).strip()[-400:]
        return _error(f"測驗程式沒有回傳結果：{tail}")
    result = json.loads(lines[-1][len(MARKER):])
    if "error" in result:
        return _error(f"測驗途中出錯：{result['error']}")
    return json.dumps(_summarize(result, checked), ensure_ascii=False)
