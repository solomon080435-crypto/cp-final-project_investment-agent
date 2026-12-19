import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from news_research.agent import InvestmentAgent
from news_research.freshness import TimeWindow, window_from_dates
from news_research.prompting import evidence_strength, sources_payload
from news_research.evidence import EvidenceNotFoundError
from news_research.web_search import SearchProviderError

app = FastAPI(title="Investment Agent API", version="0.1.0")
PAGE = Path(__file__).parent / "static" / "index.html"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)
    # Quiz mode (back-test): both dates, YYYYMMDD or YYYY-MM-DD. The agent
    # then only sees articles published inside this period.
    quiz_start: str | None = Field(default=None, max_length=10)
    quiz_end: str | None = Field(default=None, max_length=10)
    # None = server default (LLM_THINKING, off unless changed); True/False = override.
    thinking: bool | None = None

    def quiz_window(self) -> TimeWindow | None:
        if not self.quiz_start and not self.quiz_end:
            return None
        if not (self.quiz_start and self.quiz_end):
            raise ValueError("測驗模式需要同時提供開始與結束日期。")
        return window_from_dates(self.quiz_start, self.quiz_end, "quiz")


@lru_cache(maxsize=1)
def get_agent() -> InvestmentAgent:
    return InvestmentAgent()


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(PAGE)


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, object]:
    try:
        quiz_window = request.quiz_window()
        options: dict[str, object] = {}
        if quiz_window is not None:
            options["quiz_window"] = quiz_window
        if request.thinking is not None:
            options["thinking"] = request.thinking
        return get_agent().analyze(request.message, **options)
    except EvidenceNotFoundError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "message": str(error),
                "tool_calls": error.tool_calls,
            },
        ) from error
    except NotImplementedError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except SearchProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest) -> StreamingResponse:
    def sse(event_type: str, data: dict[str, object]) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    def generate() -> Iterator[str]:
        agent = get_agent()
        try:
            quiz_window = request.quiz_window()
            yield sse("status", {"message": "🧭 正在理解問題：公司、主題與時間範圍..."})
            window, company_note, plan_call = agent.plan(request.message, quiz_window)
            yield sse("tool_call", plan_call)
            yield sse("status", {"message": "🔍 正在路由工具並執行情報檢索與自我修正驗證..."})
            evidence_list, used_web, tool_calls = agent.gather_evidence(request.message, window)

            # 1. 第一時間推送工具呼叫與反思重試紀錄
            for call in tool_calls:
                yield sse("tool_call", call)

            # 2. 推送編號來源與程式計算的證據強度（回答中的 [n] 對應此編號）
            yield sse(
                "sources",
                {
                    "items": sources_payload(evidence_list),
                    "strength": evidence_strength(evidence_list),
                },
            )

            # 3. 開始 LLM 串流思考與分析（推理用盡額度時自動改用不推理模式重試）
            yield sse("status", {"message": "🧠 已取得驗證資料，AI 正在思考並撰寫分析報告..."})
            answer_parts: list[str] = []
            for kind, text in agent.stream_answer(
                request.message, evidence_list, window, company_note, request.thinking
            ):
                if kind == "thinking":
                    yield sse("thinking", {"delta": text})
                elif kind == "answer":
                    answer_parts.append(text)
                    yield sse("answer", {"delta": text})
                else:
                    yield sse("status", {"message": text})

            yield sse(
                "tool_call",
                {
                    "name": "llm.analyze",
                    "status": "completed",
                    "detail": f"使用 {len(evidence_list)} 筆證據串流生成分析。",
                },
            )
            yield sse(
                "verification",
                agent.verify("".join(answer_parts), evidence_list, request.thinking),
            )
            yield sse("done", {"used_web": used_web, "window": window.label()})
        except EvidenceNotFoundError as error:
            for call in error.tool_calls:
                yield sse("tool_call", call)
            yield sse("error", {"message": str(error)})
        except Exception as error:
            yield sse("error", {"message": str(error)})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )