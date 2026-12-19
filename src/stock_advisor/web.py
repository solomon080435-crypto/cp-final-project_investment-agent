"""整合版 StockAgent 網頁介面（FastAPI）。

啟動指令（在 stock_advisor 資料夾執行）：
    uv run uvicorn stock_advisor.web:app --reload
接著用瀏覽器打開 http://127.0.0.1:8000/
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

load_dotenv()

from news_research.freshness import window_from_dates  # noqa: E402
from quiz_mode.cli import QUIZ_RULES  # noqa: E402
from quiz_mode.session import QUIZ_EXCLUDED_TOOLS, activate, cutoff_day  # noqa: E402
from technical_analysis.chat import ask, text_of  # noqa: E402
from stock_advisor.agent import PERSONA, build_agent, get_team_llm, load_tools, thinking_enabled  # noqa: E402
from stock_advisor.memory import clear_all, format_context_summary, get_store, load_profile, search_decisions  # noqa: E402
from stock_advisor.verify import extract_turn_artifacts, verify_turn_numbers  # noqa: E402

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