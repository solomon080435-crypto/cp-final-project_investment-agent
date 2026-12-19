from types import SimpleNamespace

from news_research.agent import InvestmentAgent
from news_research.models import Evidence
from news_research.relevance import QueryProfile


def fake_profile(_query):
    return QueryProfile(aliases=["EXM"], company_check={"note": "test"})


class FakePipeline:
    def collect(self, _query, _window=None):
        return (
            [Evidence("Revenue grew.", "Report", "https://example.test", "", 0.9)],
            False,
            [],
        )


class FakeLLM:
    def __init__(self):
        self.messages = None

    def invoke(self, messages):
        self.messages = messages
        return SimpleNamespace(content="分析結果")


def test_agent_prompt_requires_traditional_chinese_output():
    llm = FakeLLM()
    agent = InvestmentAgent(pipeline=FakePipeline(), llm=llm, profile_fn=fake_profile)

    agent.analyze("分析營收")

    assert "Traditional Chinese (繁體中文)" in llm.messages[0][1]
