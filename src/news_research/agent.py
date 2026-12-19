import json
import re
from collections.abc import Iterator

from langchain_core.tools import BaseTool

from news_research.config import analysis_thinking_enabled
from news_research.evidence import EvidenceNotFoundError, EvidencePipeline
from news_research.freshness import TimeWindow, default_window, window_from_dates
from news_research.llm import get_answer_only_llm, get_fast_llm, get_llm
from news_research.models import Evidence
from news_research.prompting import (  # noqa: F401  (re-exported)
    SYSTEM_PROMPT,
    build_messages,
    evidence_strength,
    format_evidence,
    sources_payload,
)
from news_research.verification import check_answer
from news_research.rag import RAGStore
from news_research.relevance import extract_query_profile
from news_research.tool import create_news_research_tool


class InvestmentAgent:
    def __init__(
        self,
        pipeline: EvidencePipeline | None = None,
        llm=None,
        extra_tools: list[BaseTool] | None = None,
        fallback_llm=None,
        router_llm=None,
        profile_fn=None,
    ) -> None:
        self.llm = llm or get_llm()
        # Per-request thinking override (CLI --thinking, web checkbox).
        self._llm_by_mode: dict[bool, object] = {}
        # Created lazily: only needed when routing between several tools, or
        # when the analysis model spends its whole budget on reasoning.
        self._fallback_llm = fallback_llm
        self._router_llm = router_llm
        # The planner (one fast LLM call + Finnhub check); injectable for tests.
        self._profile_fn = profile_fn or extract_query_profile
        self.pipeline = pipeline or EvidencePipeline(RAGStore(), llm=self.llm)

        # 建立標準化工具箱（未來新增財報查詢、股價指標等工具直接註冊於此）
        self.tools: dict[str, BaseTool] = {}
        self.register_tool(create_news_research_tool(self.pipeline))
        for extra_tool in extra_tools or []:
            self.register_tool(extra_tool)

    def register_tool(self, tool_instance: BaseTool) -> None:
        """註冊新工具至 Agent 工具箱（例如未來的財報查詢工具、籌碼工具）。"""
        self.tools[tool_instance.name] = tool_instance

    def _select_tools(self, idea: str) -> list[tuple[str, str]]:
        """根據使用者問題選擇要呼叫的工具與對應查詢參數。"""
        # 若工具箱僅有一個工具，直接指派以節省一次 LLM 路由延遲
        if len(self.tools) == 1:
            only_tool_name = next(iter(self.tools))
            return [(only_tool_name, idea)]

        tools_spec = "\n".join(
            f"- {name}: {t.description}" for name, t in self.tools.items()
        )
        router_prompt = f"""\
你是一個投資研究任務路由器。請根據使用者的問題，從下方可用工具中選擇最合適的一個或多個工具來蒐集證據。

可用工具清單：
{tools_spec}

使用者問題："{idea}"

僅回傳純 JSON 陣列（不要 Markdown 標記），每個元素包含 "tool" 與 "query"：
[
  {{"tool": "工具名稱", "query": "傳給該工具的查詢字串"}}
]
"""
        try:
            res = (self._router_llm or get_fast_llm()).invoke(router_prompt)
            raw = str(res.content or "").strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
            plan = json.loads(raw)
            selected = [
                (str(step["tool"]), str(step.get("query") or idea))
                for step in plan
                if isinstance(step, dict) and step.get("tool") in self.tools
            ]
            if selected:
                return selected
        except Exception:
            pass

        return [("research_company_news", idea)]

    def plan(
        self, idea: str, quiz_window: TimeWindow | None = None
    ) -> tuple[TimeWindow, str, dict[str, str]]:
        """Read the whole question once: which company (and is it real),
        which topic, and which time window to search.

        Window priority: quiz window (set by the user, cannot be widened) >
        explicit past period the planner found in the question > recent
        default (RAG_MAX_AGE_DAYS)."""
        profile = self._profile_fn(idea)
        company_note = str((profile.company_check or {}).get("note", ""))
        if quiz_window is not None:
            window = quiz_window
        elif profile.start_date and profile.end_date:
            try:
                window = window_from_dates(profile.start_date, profile.end_date, "requested")
            except ValueError:
                window = default_window()
        else:
            window = default_window()
        detail = (
            f"公司：{', '.join(profile.aliases[:4]) or '（未指定）'}｜{company_note}｜"
            f"主題：{', '.join(profile.topic_keywords[:6]) or '（無）'}｜"
            f"相關人物：{', '.join(profile.related_names[:4]) or '（無）'}｜"
            f"時間窗：{window.label()}"
        )
        return window, company_note, {"name": "agent.plan", "status": "planned", "detail": detail}

    def gather_evidence(
        self, idea: str, window: TimeWindow | None = None
    ) -> tuple[list[Evidence], bool, list[dict[str, str]]]:
        """透過工具路由執行對應工具，彙整所有驗證後的證據與工具執行紀錄。"""
        selected_plan = self._select_tools(idea)
        all_evidence: list[Evidence] = []
        all_tool_calls: list[dict[str, str]] = []
        any_used_web = False
        seen_sources: set[tuple[str, str]] = set()
        last_not_found_error: EvidenceNotFoundError | None = None

        for tool_name, tool_query in selected_plan:
            tool_obj = self.tools[tool_name]
            all_tool_calls.append(
                {
                    "name": f"agent.route → {tool_name}",
                    "status": "dispatched",
                    "detail": f"指派工具 `{tool_name}` 處理查詢：「{tool_query}」",
                }
            )
            try:
                raw_output = tool_obj.invoke(
                    {"query": tool_query, **(window or default_window()).to_args()}
                )
                parsed = json.loads(raw_output)
                any_used_web = any_used_web or bool(parsed.get("used_web", False))
                all_tool_calls.extend(parsed.get("tool_calls", []))
                for rec in parsed.get("evidence", []):
                    ev = Evidence(
                        text=rec["text"],
                        title=rec["title"],
                        source=rec["source"],
                        published_at=rec.get("published_at", ""),
                        relevance=rec.get("relevance"),
                        aliases=tuple(rec.get("aliases", [])),
                    )
                    key = (ev.title, ev.source)
                    if key not in seen_sources:
                        seen_sources.add(key)
                        all_evidence.append(ev)
            except EvidenceNotFoundError as err:
                all_tool_calls.extend(err.tool_calls)
                last_not_found_error = err

        if not all_evidence:
            if last_not_found_error is not None:
                raise EvidenceNotFoundError(
                    str(last_not_found_error), all_tool_calls
                ) from last_not_found_error
            raise EvidenceNotFoundError(
                "所有指派的研究工具皆未回傳有效證據。", all_tool_calls
            )

        return all_evidence, any_used_web, all_tool_calls

    @property
    def fallback_llm(self):
        if self._fallback_llm is None:
            self._fallback_llm = get_answer_only_llm()
        return self._fallback_llm

    def answer_llm(self, thinking: bool | None = None):
        """The analysis model: the default one, or a thinking on/off override."""
        if thinking is None:
            return self.llm
        if thinking not in self._llm_by_mode:
            self._llm_by_mode[thinking] = get_llm(thinking)
        return self._llm_by_mode[thinking]

    @staticmethod
    def thinking_used(thinking: bool | None = None) -> bool:
        return analysis_thinking_enabled() if thinking is None else thinking

    @classmethod
    def verify(cls, answer: str, evidence: list[Evidence], thinking: bool | None = None) -> dict:
        """check_answer, plus a hint when thinking was off and problems were found."""
        result = check_answer(answer, evidence)
        if result["issues"] and not cls.thinking_used(thinking):
            result["hint"] = (
                "思考模式目前關閉。以上問題請對照來源確認；"
                "也可以開啟思考模式（網頁勾選「思考模式」或 CLI 加 --thinking）再問一次比較。"
            )
        return result

    def stream_answer(
        self,
        idea: str,
        evidence: list[Evidence],
        window: TimeWindow | None = None,
        company_note: str = "",
        thinking: bool | None = None,
    ) -> Iterator[tuple[str, str]]:
        """Stream ("thinking" | "answer" | "notice", text) pieces.

        If the reasoning model finishes without any answer text (it used the
        whole token budget on thinking), retry once with thinking turned off,
        so the user always gets an answer instead of a blank panel.
        """
        messages = build_messages(idea, evidence, window=window, company_note=company_note)
        got_answer = False
        finish_reason = ""
        for chunk in self.answer_llm(thinking).stream(messages):
            extra = chunk.additional_kwargs if isinstance(chunk.additional_kwargs, dict) else {}
            reasoning = str(extra.get("reasoning_content") or "")
            if reasoning:
                yield "thinking", reasoning
            text = chunk.content if isinstance(chunk.content, str) else ""
            if text:
                if text.strip():
                    got_answer = True
                yield "answer", text
            meta = getattr(chunk, "response_metadata", None) or {}
            finish_reason = str(meta.get("finish_reason") or finish_reason)

        if got_answer:
            if finish_reason == "length":
                yield "answer", "\n\n> ⚠️ 回答達到長度上限而被截斷，可在 .env 調高 LLM_MAX_TOKENS。"
            return

        reason = (
            "模型推理用盡輸出額度"
            if finish_reason == "length"
            else f"模型推理串流提前結束且沒有答案（finish_reason={finish_reason or '未提供'}）"
        )
        yield "notice", f"{reason}，改用快速模式（不推理）重新產生答案…"
        for chunk in self.fallback_llm.stream(messages):
            text = chunk.content if isinstance(chunk.content, str) else ""
            if text:
                yield "answer", text

    def _invoke_answer(
        self,
        idea: str,
        evidence: list[Evidence],
        window: TimeWindow | None = None,
        company_note: str = "",
        thinking: bool | None = None,
    ) -> str:
        messages = build_messages(idea, evidence, window=window, company_note=company_note)
        response = self.answer_llm(thinking).invoke(messages)
        answer_text = str(response.content or "").strip()
        if answer_text:
            return answer_text
        retry = self.fallback_llm.invoke(messages)
        answer_text = str(retry.content or "").strip()
        if not answer_text:
            raise RuntimeError("LLM 回傳內容為空，請檢查模型設定或調高 LLM_MAX_TOKENS。")
        return answer_text

    def analyze(
        self,
        idea: str,
        quiz_window: TimeWindow | None = None,
        thinking: bool | None = None,
    ) -> dict[str, object]:
        idea = idea.strip()
        if not idea:
            raise ValueError("Investment idea cannot be empty.")

        window, company_note, plan_call = self.plan(idea, quiz_window)
        try:
            evidence, used_web, tool_calls = self.gather_evidence(idea, window)
        except EvidenceNotFoundError as error:
            error.tool_calls.insert(0, plan_call)
            raise
        tool_calls.insert(0, plan_call)
        answer_text = self._invoke_answer(idea, evidence, window, company_note, thinking)
        tool_calls.append(
            {
                "name": "llm.analyze",
                "status": "success",
                "detail": f"根據 {len(evidence)} 筆驗證證據產生分析。",
            }
        )
        return {
            "answer": answer_text,
            "verification": self.verify(answer_text, evidence, thinking),
            "thinking": self.thinking_used(thinking),
            "window": {**window.to_args(), "label": window.label()},
            "used_web": used_web,
            "tool_calls": tool_calls,
            "evidence_strength": evidence_strength(evidence),
            "sources": sources_payload(evidence),
        }
