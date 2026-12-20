"""整合版 StockAgent 網頁介面（FastAPI）。

啟動指令（在 stock_advisor 資料夾執行）：
    uv run uvicorn stock_advisor.web:app --reload
接著用瀏覽器打開 http://127.0.0.1:8000/
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

load_dotenv()

from news_research.freshness import window_from_dates  # noqa: E402
from quiz_mode.assigned import question_for, validate  # noqa: E402
from quiz_mode.cli import QUIZ_RULES  # noqa: E402
from quiz_mode.runner import run_quiz_once  # noqa: E402
from quiz_mode.session import QUIZ_EXCLUDED_TOOLS, activate, cutoff_day  # noqa: E402
from technical_analysis.chat import ask, text_of  # noqa: E402
from stock_advisor.agent import PERSONA, build_agent, get_team_llm, load_tools, thinking_enabled  # noqa: E402
from stock_advisor.memory import clear_all, format_context_summary, get_store, load_profile, search_decisions  # noqa: E402
from stock_advisor.verify import _parse_tool_payloads, extract_turn_artifacts, verify_turn_numbers  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PLOTS_DIR = ROOT / "data" / "plots"
PAGE = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="Team StockAgent Web", version="1.0.0")

_AGENTS: dict[bool, object] = {}
_SEEN: dict[tuple[bool, str], int] = {}
_LOCK = asyncio.Lock()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=5000)
    thread_id: str = Field(default="web-default", min_length=1, max_length=80)
    thinking: bool | None = None
    quiz_start: str | None = None
    quiz_end: str | None = None


def _memory_payload() -> dict:
    store = get_store()
    profile = load_profile(store)
    return {
        **profile,
        "recent_decisions": search_decisions(store, limit=5),
    }


async def _get_agent(use_thinking: bool):
    if use_thinking not in _AGENTS:
        _AGENTS[use_thinking] = await build_agent(thinking=use_thinking)
    return _AGENTS[use_thinking]


class QuizRequest(BaseModel):
    """「開始測驗」按鈕：股票與日期直接由表單送到程式，不經過聊天的 LLM。"""

    stock: str = Field(min_length=1, max_length=40)
    start: str = Field(min_length=8, max_length=10)
    end: str = Field(min_length=8, max_length=10)
    thinking: bool | None = None


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(PAGE)


@app.get("/api/memory")
def api_memory() -> dict:
    return _memory_payload()


@app.delete("/api/memory")
def api_clear_memory() -> dict:
    removed = clear_all(get_store())
    return {"removed_count": removed, "memory": _memory_payload()}


@app.get("/api/plots/{filename}")
def api_plot(filename: str) -> FileResponse:
    if not re.fullmatch(r"[A-Za-z0-9._-]+\.png", filename):
        raise HTTPException(status_code=400, detail="Invalid plot filename.")
    path = (PLOTS_DIR / filename).resolve()
    if path.parent != PLOTS_DIR.resolve() or not path.exists():
        raise HTTPException(status_code=404, detail="Chart not found.")
    return FileResponse(path, media_type="image/png")


@app.post("/api/quiz")
async def api_quiz(req: QuizRequest) -> dict:
    """跑一題指定股票與期間的測驗，回傳程式讀到的預測與計分（約 1～5 分鐘）。"""
    try:
        checked = validate(req.stock, req.start, req.end)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    async with _LOCK:  # 測驗截止日是整個程式共用的設定，一次只跑一個請求
        try:
            result = await run_quiz_once(checked["range"], question_for(checked), thinking_enabled(req.thinking),
                                         stock=checked["code"])
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}") from error
    return {"stock": {"code": checked["code"], "name": checked["name"]},
            **result, "warnings": checked["notes"] + result["warnings"]}


@app.post("/api/chat")
async def api_chat(req: ChatRequest) -> dict:
    use_thinking = thinking_enabled(req.thinking)
    is_quiz = bool(req.quiz_start and req.quiz_end)
    if bool(req.quiz_start) != bool(req.quiz_end):
        raise HTTPException(status_code=422, detail="測驗模式需要同時填寫開始與結束日期。")

    async with _LOCK:
        memory_before = format_context_summary(get_store())
        try:
            if is_quiz:
                window = window_from_dates(req.quiz_start or "", req.quiz_end or "", "quiz")
                end = cutoff_day(window)
                start = window.label().split(" ", 1)[1].split("~")[0].strip()
                with activate(window):
                    tools = [t for t in await load_tools() if t.name not in QUIZ_EXCLUDED_TOOLS]
                    agent = create_agent(
                        model=get_team_llm(use_thinking),
                        tools=tools,
                        system_prompt=PERSONA + QUIZ_RULES.format(start=start, end=end),
                        checkpointer=InMemorySaver(),
                    )
                    cfg = {"configurable": {"thread_id": f"quiz-{req.thread_id}"}}
                    result = await ask(agent, req.message, cfg)
                    turn_msgs = result["messages"]
            else:
                agent = await _get_agent(use_thinking)
                key = (use_thinking, req.thread_id)
                seen = _SEEN.get(key, 0)
                cfg = {"configurable": {"thread_id": req.thread_id}}
                result = await ask(agent, req.message, cfg)
                msgs = result["messages"]
                if not text_of(msgs[-1]).strip():
                    result = await ask(agent, "你剛剛沒有產生回答。請用繁體中文回答我上一個問題，需要資料就呼叫工具。", cfg)
                    msgs = result["messages"]
                turn_msgs = msgs[seen:]
                _SEEN[key] = len(msgs)
        except Exception as error:
            raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}") from error

    answer = text_of(turn_msgs[-1]).strip() or "（模型沒有產生回答，請換個說法再試一次）"
    artifacts = extract_turn_artifacts(turn_msgs)
    verification = verify_turn_numbers(answer, req.message, artifacts["tool_texts"], memory_before)
    return {
        "answer": answer,
        "thinking": use_thinking,
        "quiz_mode": is_quiz,
        "tool_calls": artifacts["tool_calls"],
        "charts": [f"/api/plots/{name}" for name in artifacts["charts"]],
        "evidence_strength": artifacts["evidence_strength"],
        "verification": verification,
        "memory": _memory_payload(),
    }


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _summarize_tool_result(tool_name: str, content) -> tuple[str, list[dict]]:
    """從工具回傳擷取精簡進度文字與內部子工具（供即時可視化步驟使用）。"""
    _, payloads = _parse_tool_payloads(content)
    sub_tools: list[dict] = []
    detail = ""
    for data in payloads:
        if isinstance(data.get("sub_tools"), list):
            sub_tools = [
                {
                    "name": str(s.get("name", "")),
                    "status": str(s.get("status", "")),
                    "detail": str(s.get("detail", "")),
                }
                for s in data["sub_tools"]
                if isinstance(s, dict) and s.get("name")
            ]
        if data.get("tool") == "research_news":
            if data.get("used_web") is False:
                detail = "命中本地 Chroma RAG，未觸發上網搜尋"
            elif data.get("used_web") is True:
                detail = "已完成上網檢索並寫回本地 RAG"
        elif data.get("tool") == "audit_investment_risk" and isinstance(data.get("risk_summary"), dict):
            rs = data["risk_summary"]
            detail = f"總風險指數 {rs.get('risk_index')}（{rs.get('risk_level')}）"
        elif data.get("image"):
            detail = f"已產生 K 線圖 {Path(str(data['image']).replace('\\\\', '/')).name}"
        elif data.get("error"):
            detail = f"回報錯誤：{str(data['error'])[:80]}"
    return detail, sub_tools


async def _stream_agent_turn(agent, message: str, cfg: dict, started: float):
    """串流執行一輪 Agent，即時回報模型呼叫工具與工具完成的每個步驟。"""
    turn_msgs: list = []

    async def _run_once(user_text: str):
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": user_text}]},
            cfg,
            stream_mode="updates",
        ):
            for node, update in chunk.items():
                msgs = update.get("messages", []) if isinstance(update, dict) else []
                for m in msgs:
                    turn_msgs.append(m)
                    elapsed = round(time.perf_counter() - started, 1)
                    calls = getattr(m, "tool_calls", None) or []
                    if calls:
                        yield {
                            "type": "step",
                            "elapsed": elapsed,
                            "kind": "tool_call",
                            "tools": [c["name"] for c in calls],
                            "text": "模型決定呼叫工具",
                        }
                    elif getattr(m, "type", "") == "tool":
                        tname = getattr(m, "name", "") or "tool"
                        detail, sub_tools = _summarize_tool_result(tname, m.content)
                        yield {
                            "type": "step",
                            "elapsed": elapsed,
                            "kind": "tool_done",
                            "tool": tname,
                            "detail": detail,
                            "sub_tools": sub_tools,
                        }
                    elif node == "model" and text_of(m).strip():
                        yield {
                            "type": "step",
                            "elapsed": elapsed,
                            "kind": "model_done",
                            "text": "模型已生成回答，準備進行確定性數字核查",
                        }

    async for ev in _run_once(message):
        yield ev

    if not turn_msgs or not text_of(turn_msgs[-1]).strip():
        yield {
            "type": "step",
            "elapsed": round(time.perf_counter() - started, 1),
            "kind": "info",
            "text": "模型未產生文字回覆，自動重試一次…",
        }
        async for ev in _run_once("你剛剛沒有產生回答。請用繁體中文回答我上一個問題，需要資料就呼叫工具。"):
            yield ev

    yield {"type": "_msgs", "messages": turn_msgs}


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE 串流對話端點：即時回報耗時秒數與每一步工具／RAG／核查執行狀態。"""
    use_thinking = thinking_enabled(req.thinking)
    is_quiz = bool(req.quiz_start and req.quiz_end)
    if bool(req.quiz_start) != bool(req.quiz_end):
        raise HTTPException(status_code=422, detail="測驗模式需要同時填寫開始與結束日期。")

    async def event_gen():
        started = time.perf_counter()
        mode_label = "開啟思考模式" if use_thinking else "關閉思考模式"
        yield _sse("step", {
            "elapsed": 0.0,
            "kind": "info",
            "text": f"已接收提問（{mode_label}{'｜測驗模式' if is_quiz else ''}），讀取長期記憶並啟動推理…",
        })

        async with _LOCK:
            memory_before = format_context_summary(get_store())
            turn_msgs: list = []
            try:
                if is_quiz:
                    window = window_from_dates(req.quiz_start or "", req.quiz_end or "", "quiz")
                    end = cutoff_day(window)
                    start = window.label().split(" ", 1)[1].split("~")[0].strip()
                    yield _sse("step", {
                        "elapsed": round(time.perf_counter() - started, 1),
                        "kind": "info",
                        "text": f"測驗模式鎖定資料視窗：{start} ～ {end}",
                    })
                    with activate(window):
                        tools = [t for t in await load_tools() if t.name not in QUIZ_EXCLUDED_TOOLS]
                        agent = create_agent(
                            model=get_team_llm(use_thinking),
                            tools=tools,
                            system_prompt=PERSONA + QUIZ_RULES.format(start=start, end=end),
                            checkpointer=InMemorySaver(),
                        )
                        cfg = {"configurable": {"thread_id": f"quiz-{req.thread_id}"}}
                        async for ev in _stream_agent_turn(agent, req.message, cfg, started):
                            if ev["type"] == "_msgs":
                                turn_msgs = ev["messages"]
                            else:
                                yield _sse("step", ev)
                else:
                    agent = await _get_agent(use_thinking)
                    cfg = {"configurable": {"thread_id": req.thread_id}}
                    async for ev in _stream_agent_turn(agent, req.message, cfg, started):
                        if ev["type"] == "_msgs":
                            turn_msgs = ev["messages"]
                        else:
                            yield _sse("step", ev)
            except Exception as error:
                yield _sse("error", {
                    "elapsed": round(time.perf_counter() - started, 1),
                    "detail": f"{type(error).__name__}: {error}",
                })
                return

        answer = text_of(turn_msgs[-1]).strip() if turn_msgs else ""
        answer = answer or "（模型沒有產生回答，請換個說法再試一次）"
        artifacts = extract_turn_artifacts(turn_msgs)
        verification = verify_turn_numbers(answer, req.message, artifacts["tool_texts"], memory_before)
        total_sec = round(time.perf_counter() - started, 1)
        yield _sse("step", {
            "elapsed": total_sec,
            "kind": "info",
            "text": f"完成確定性數字核查（{verification['summary']}）",
        })
        yield _sse("done", {
            "answer": answer,
            "thinking": use_thinking,
            "quiz_mode": is_quiz,
            "elapsed_sec": total_sec,
            "tool_calls": artifacts["tool_calls"],
            "charts": [f"/api/plots/{name}" for name in artifacts["charts"]],
            "evidence_strength": artifacts["evidence_strength"],
            "verification": verification,
            "memory": _memory_payload(),
        })

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )