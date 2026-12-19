from types import SimpleNamespace

from news_research.agent import InvestmentAgent
from news_research.models import Evidence
from news_research.relevance import QueryProfile


def fake_profile(_query):
    return QueryProfile(aliases=["EXM"], company_check={"note": "test"})
from news_research.prompting import build_messages, evidence_strength

EVIDENCE = [
    Evidence("營收成長。", "A", "https://www.a.test/1", "2026-12-11T00:00:00+00:00"),
    Evidence("營收成長。", "B", "https://b.test/2", "2026-12-12T00:00:00+00:00"),
    Evidence("營收成長。", "C", "https://a.test/3", "2026-12-12T05:00:00+00:00"),
]


class FakePipeline:
    def collect(self, _query, _window=None):
        return list(EVIDENCE), False, []


def chunk(content="", reasoning="", finish=None):
    return SimpleNamespace(
        content=content,
        additional_kwargs={"reasoning_content": reasoning} if reasoning else {},
        response_metadata={"finish_reason": finish} if finish else {},
    )


class StreamLLM:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = 0

    def stream(self, _messages):
        self.calls += 1
        yield from self.chunks

    def invoke(self, _messages):
        self.calls += 1
        return SimpleNamespace(content="".join(c.content for c in self.chunks))


def test_strength_counts_distinct_outlets_and_dates():
    result = evidence_strength(EVIDENCE)
    assert result["sources"] == 3
    assert result["outlets"] == 2  # www.a.test and a.test are the same outlet
    assert result["level"] == "中"
    assert result["date_range"] == "2026-12-11 ~ 2026-12-12"


def test_single_outlet_is_low_strength():
    assert evidence_strength(EVIDENCE[:1])["level"] == "低"


def test_prompt_numbers_evidence_and_requires_counter_evidence():
    system, human = build_messages("我想做空", EVIDENCE)
    assert "## 反對或削弱的證據" in system[1]
    assert "[1] Title: A" in human[1] and "[3] Title: C" in human[1]
    assert "資料廣度" in human[1]


def test_stream_falls_back_when_reasoning_uses_whole_budget():
    main = StreamLLM([chunk(reasoning="thinking..."), chunk(finish="length")])
    fallback = StreamLLM([chunk("## 一句話結論"), chunk("\n結論 [1]")])
    agent = InvestmentAgent(pipeline=FakePipeline(), llm=main, fallback_llm=fallback, profile_fn=fake_profile)

    events = list(agent.stream_answer("分析營收", EVIDENCE))

    assert fallback.calls == 1
    assert ("thinking", "thinking...") in events
    assert any(kind == "notice" for kind, _ in events)
    assert "".join(t for k, t in events if k == "answer") == "## 一句話結論\n結論 [1]"


def test_stream_does_not_fall_back_when_answer_exists():
    main = StreamLLM([chunk(reasoning="r"), chunk("答案"), chunk(finish="stop")])
    fallback = StreamLLM([chunk("不該出現")])
    agent = InvestmentAgent(pipeline=FakePipeline(), llm=main, fallback_llm=fallback, profile_fn=fake_profile)

    events = list(agent.stream_answer("分析營收", EVIDENCE))

    assert fallback.calls == 0
    assert [t for k, t in events if k == "answer"] == ["答案"]


def test_analyze_falls_back_on_empty_answer_and_returns_numbered_sources():
    main = StreamLLM([chunk("")])
    fallback = StreamLLM([chunk("備援答案 [2]")])
    agent = InvestmentAgent(pipeline=FakePipeline(), llm=main, fallback_llm=fallback, profile_fn=fake_profile)

    result = agent.analyze("分析營收")

    assert result["answer"] == "備援答案 [2]"
    assert [s["index"] for s in result["sources"]] == [1, 2, 3]
    assert result["evidence_strength"]["outlets"] == 2
