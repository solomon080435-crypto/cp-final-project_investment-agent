"""Compare LLM_THINKING=on vs off on the same questions and the same evidence.

Usage (from the news-research folder):
    uv run python scripts/compare_thinking.py
    uv run python scripts/compare_thinking.py "問題一" "問題二"

For each question the evidence is gathered ONCE, then both modes answer it
in parallel, so the only difference is thinking. Results are printed and
written to docs/thinking_benchmark.md.

Measured per answer (all automatic, no LLM judge):
- seconds, reasoning characters, answer characters
- sections: how many of the 5 required headings are present
- citations: number of [n] markers
- numbers_ok: numbers found in the cited source / numbers checked
- issues: problems found by the automatic citation check
- single_src: how many「（單一來源）」flags the model wrote
- fallback: whether the empty-answer fallback had to run
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_nvidia_ai_endpoints import ChatNVIDIA

from news_research.agent import InvestmentAgent
from news_research.config import LLM_MODEL, analysis_max_tokens
from news_research.verification import check_answer

DEFAULT_QUESTIONS = [
    "我認為Nvidia執行長黃仁勳出軌，會撼動公司股價，想要做空",
    "台積電最近的營收與獲利表現如何？",
    "蘋果最近有哪些可能影響股價的消息？",
    "緯穎最近的營運有什麼風險？",
]
SECTIONS = ("一句話結論", "支持的證據", "反對或削弱的證據", "尚未確認", "接下來可觀察的事件")


def make_llm(thinking: bool) -> ChatNVIDIA:
    return ChatNVIDIA(
        model=LLM_MODEL,
        temperature=0.3,
        max_completion_tokens=analysis_max_tokens(),
        timeout=300,
        model_kwargs={"chat_template_kwargs": {"enable_thinking": thinking}},
    )


def run_mode(agent, question, evidence, window, note, thinking: bool) -> dict:
    worker = InvestmentAgent(pipeline=agent.pipeline, llm=make_llm(thinking))
    start = time.time()
    thinking_chars, parts, fallback = 0, [], False
    for kind, text in worker.stream_answer(question, evidence, window, note):
        if kind == "thinking":
            thinking_chars += len(text)
        elif kind == "answer":
            parts.append(text)
        else:
            fallback = True
    answer = "".join(parts)
    check = check_answer(answer, evidence)
    return {
        "mode": "on" if thinking else "off",
        "seconds": round(time.time() - start),
        "thinking_chars": thinking_chars,
        "answer_chars": len(answer),
        "sections": sum(name in answer for name in SECTIONS),
        "citations": check["citations"],
        "numbers_ok": f"{check['numbers_found']}/{check['numbers_checked']}",
        "issues": len(check["issues"]),
        "issue_list": check["issues"],
        "single_src": answer.count("單一來源"),
        "fallback": fallback,
        "answer": answer,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    questions = sys.argv[1:] or DEFAULT_QUESTIONS
    agent = InvestmentAgent()
    rows, details = [], []
    for question in questions:
        window, note, _plan = agent.plan(question)
        try:
            evidence, _used_web, _calls = agent.gather_evidence(question, window)
        except Exception as error:  # no evidence for this question
            print(f"SKIP {question}: {error}")
            continue
        print(f"\n=== {question} ({len(evidence)} sources) ===", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(
                lambda t: run_mode(agent, question, evidence, window, note, t), (True, False)
            ))
        for r in results:
            print({k: v for k, v in r.items() if k not in ("answer", "issue_list")}, flush=True)
            rows.append((question, len(evidence), r))
        details.append((question, results))

    header = "| question | src | mode | sec | thinking chars | sections /5 | citations | numbers ok | issues | 單一來源 flags | fallback |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    table = "".join(
        f"| {q[:18]} | {n} | {r['mode']} | {r['seconds']} | {r['thinking_chars']} | {r['sections']} | "
        f"{r['citations']} | {r['numbers_ok']} | {r['issues']} | {r['single_src']} | {'yes' if r['fallback'] else ''} |\n"
        for q, n, r in rows
    )
    body = [f"# Thinking on vs off\n\nModel: `{LLM_MODEL}`, LLM_MAX_TOKENS={analysis_max_tokens()}\n\n", header, table]
    for question, results in details:
        body.append(f"\n## {question}\n")
        for r in results:
            body.append(f"\n### thinking {r['mode']}\n\n{r['answer']}\n")
            if r["issue_list"]:
                body.append("\nCitation-check issues:\n" + "".join(f"- {i}\n" for i in r["issue_list"]))
    out = Path(__file__).resolve().parents[2] / "docs" / "news" / "thinking_benchmark.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(body), encoding="utf-8")
    print("\n" + header + table + f"\nWritten to {out}")


if __name__ == "__main__":
    main()
