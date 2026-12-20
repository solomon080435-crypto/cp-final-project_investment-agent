"""跑一題測驗：開測驗模式 → 全新的 Agent 回答 → 程式讀預測（格式錯就請它重寫）→ 對答案。

終端機（cli.py）、run_quiz 工具（stock_advisor/tools_quiz.py 透過 json_cli.py）、之後的批次測驗都用這裡。
"""

import os

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from news_research.config import knowledge_cutoff
from quiz_mode.answer_key import actual_moves, codes_from_tool_calls
from quiz_mode.prediction import PredictionFormatError, fix_request, parse_prediction, score
from quiz_mode.session import QUIZ_EXCLUDED_TOOLS, activate, cutoff_day, parse_range

QUIZ_RULES = """
測驗模式（回測）規則（優先於上面所有規則）：
- 假設今天是 {end}。工具只會給你 {start} 到 {end} 的新聞，以及 {end}（含）以前的股價。
- 只能根據工具結果回答，不要使用你自己知道的、{end} 之後發生的任何事。
- show_chart 在測驗模式中只會繪製 {end}（含）以前的歷史股價。
- 測驗模式不會寫入長期記憶（update_user_memory 不能用）；get_user_memory 只看得到 {end}（含）以前的資料。
- 回答最後一定要加這一段，格式完全照下面（每行一個欄位，程式會自動讀取；格式不對會請你重寫）：
  ## 預測（測驗模式）
  股票：代號（例如 2330）
  方向：偏多／偏空／無法判斷（選一個）
  信心：低／中／高（選一個）
  依據：引用工具結果裡的日期與數字（新聞、型態、回測、選股都可以），用中文寫，不要寫程式欄位名（例如 price_move、20d_pct）
- 仍然不能說「建議買入／賣出」，也不能保證會漲或會跌。
"""

MAX_FORMAT_RETRIES = 2
EMPTY_RETRY = "你剛剛沒有產生回答。請回答我上一個問題，最後加上預測段落。"


def window_text(range_text: str) -> tuple:
    """回傳 (window, start, end)，start/end 是台灣日期字串。"""
    window = parse_range(range_text)
    end = cutoff_day(window)
    start = window.label().split(" ", 1)[1].split("~")[0].strip()
    return window, start, end


def quiz_tool_names() -> set[str] | None:
    """消融實驗用：.env 或環境變數 QUIZ_TOOLS（逗號分隔）只留下這些工具；沒設定就是全部工具（預設）。

    例如 QUIZ_TOOLS=research_news 是「只有新聞」版本（2026-12-20，劉碩文）。
    """
    names = {n.strip() for n in os.getenv("QUIZ_TOOLS", "").split(",") if n.strip()}
    return names or None


LIMITED_TOOLS_RULE = """
- 這次測驗只提供這些工具：{names}。上面提到的其他工具（技術型態、回測、選股、畫圖等）這次都不能用，
  請只根據這些工具的結果判斷，不要呼叫其他工具。
"""


async def _default_agent(start: str, end: str, thinking: bool | None):
    from stock_advisor.agent import PERSONA, get_team_llm, load_tools

    tools = [t for t in await load_tools() if t.name not in QUIZ_EXCLUDED_TOOLS]
    rules = QUIZ_RULES.format(start=start, end=end)
    keep = quiz_tool_names()
    if keep:
        tools = [t for t in tools if t.name in keep]
        if not tools:
            raise ValueError(f"QUIZ_TOOLS={sorted(keep)} 裡沒有可用的工具名稱。")
        rules += LIMITED_TOOLS_RULE.format(names="、".join(t.name for t in tools))
    return create_agent(model=get_team_llm(thinking), tools=tools,
                        system_prompt=PERSONA + rules,
                        checkpointer=InMemorySaver())


NEWS_CRASH = "查詢新聞失敗"  # tools_news.py 在新聞工具出錯（伺服器額度、網路）時回傳的訊息開頭


def news_failures(messages: list) -> list[str]:
    """新聞工具「出錯」的訊息（不是「找不到新聞」）。出錯時 Agent 會改成只看技術面回答，要記下來，不能當成正常的題目。"""
    import json

    found = []
    for m in messages:
        if getattr(m, "type", "") != "tool" or getattr(m, "name", "") != "research_news":
            continue
        try:
            data = json.loads(m.content) if isinstance(m.content, str) else {}
        except ValueError:
            continue
        error = str(data.get("error", "")) if isinstance(data, dict) else ""
        if error.startswith(NEWS_CRASH):
            found.append(error[:200])
    return found


def _check_assigned_stock(prediction: dict, stock: str | None) -> dict:
    """有指定股票時（run_quiz、批次測驗），預測段落只能是那一檔；沒寫就補上。日期一律由程式決定，Agent 改不了。"""
    if not stock:
        return prediction
    if not prediction["stock"]:
        return {**prediction, "stock": stock}
    written = codes_from_tool_calls([{"args": {"stock": prediction["stock"]}}])
    if written != [stock]:
        raise PredictionFormatError(f"這題指定的股票是 {stock}，「股票：」只能填 {stock}（現在是「{prediction['stock']}」）")
    return {**prediction, "stock": stock}


async def run_quiz_once(range_text: str, question: str, thinking: bool | None = None,
                        stock: str | None = None, make_agent=None) -> dict:
    """跑一題，回傳結果 dict（方便印出、轉成 JSON、或批次統計）。

    make_agent(start, end, thinking) 可以換掉（測試用）；預設是整合 Agent 的全部工具扣掉 QUIZ_EXCLUDED_TOOLS。
    """
    from technical_analysis.chat import ask, text_of

    window, start, end = window_text(range_text)
    warnings = []
    if window.end.date() < knowledge_cutoff():
        warnings.append(f"結束日早於模型知識截止參考日 {knowledge_cutoff()}，模型可能已經從訓練資料知道結果，測驗會失真。")

    cfg = {"configurable": {"thread_id": "quiz"}}
    format_errors: list[str] = []
    prediction = None
    with activate(window):  # 一定是全新的 Agent：沒有之前對話的內容，不會帶到「現在」的資料
        agent = await (make_agent or _default_agent)(start, end, thinking)
        result = await ask(agent, question, cfg)
        if not text_of(result["messages"][-1]).strip():
            result = await ask(agent, EMPTY_RETRY, cfg)
        answer = text_of(result["messages"][-1]).strip()
        for attempt in range(MAX_FORMAT_RETRIES + 1):
            try:
                prediction = _check_assigned_stock(parse_prediction(answer), stock)
                break
            except PredictionFormatError as error:
                format_errors.append(str(error))
                if attempt == MAX_FORMAT_RETRIES:
                    break
                result = await ask(agent, fix_request(error), cfg)
                answer = answer + "\n\n" + text_of(result["messages"][-1]).strip()
        calls = [{"name": c["name"], "args": c.get("args", {})}
                 for m in result["messages"] for c in (getattr(m, "tool_calls", None) or [])]
        # 數字核查（李硯諶的 verify.py）：回答裡的數字有沒有出現在工具回傳裡。要在測驗模式裡做，記憶只看得到截止日以前
        from stock_advisor.memory import format_context_summary, get_store
        from stock_advisor.verify import extract_turn_artifacts, verify_turn_numbers

        artifacts = extract_turn_artifacts(result["messages"])
        number_check = verify_turn_numbers(answer, question, artifacts["tool_texts"],
                                           format_context_summary(get_store()))

    # 對答案（已經離開測驗模式，可以看截止日之後的資料）
    # 計分用的股票和日期都來自程式（指定的 stock、期間的最後一天），不看 Agent 寫什麼
    codes = codes_from_tool_calls(calls)
    if stock:
        codes = [stock] + [c for c in codes if c != stock]
    elif prediction and prediction["stock"]:
        named = codes_from_tool_calls([{"args": {"stock": prediction["stock"]}}])
        codes = named + [c for c in codes if c not in named]
    answer_key = []
    for code in codes:
        try:
            answer_key.append(actual_moves(code, end))
        except Exception as error:  # noqa: BLE001
            answer_key.append({"code": code, "error": str(error)})

    scored = None
    if prediction and answer_key and "error" not in answer_key[0]:
        target = answer_key[0]
        scored = {
            "code": target["code"],
            "direction": prediction["direction"],
            "results": [{"days": m["days"], "change_pct": m["change_pct"],
                         "correct": score(prediction["direction"], m["change_pct"])} for m in target["moves"]],
        }
    return {
        "period": {"start": start, "end": end},
        "question": question,
        "answer": answer,
        "tool_calls": calls,
        "prediction": prediction,
        "format_errors": format_errors,
        "answer_key": answer_key,
        "score": scored,
        "warnings": warnings,
        "number_check": number_check,
        "news_errors": news_failures(result["messages"]),
        "evidence_strength": artifacts["evidence_strength"],
    }
