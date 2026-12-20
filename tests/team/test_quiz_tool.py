"""run_quiz 工具與預測格式的離線測試（不呼叫模型）。"""

import asyncio
import json
from types import SimpleNamespace

import pytest

from quiz_mode.prediction import PredictionFormatError, parse_prediction, score
from quiz_mode.runner import run_quiz_once
from quiz_mode.session import QUIZ_EXCLUDED_TOOLS
from stock_advisor.tools_quiz import run_quiz, validate

GOOD = """分析……

## 預測（測驗模式）
股票：2330
方向：偏多
信心：中
依據：10/30 收盤 1,450 元站上月線"""


def test_prediction_is_read_from_the_fixed_format():
    assert parse_prediction(GOOD) == {"stock": "2330", "direction": "偏多", "confidence": "中",
                                      "reason": "10/30 收盤 1,450 元站上月線"}
    bold = GOOD.replace("方向：偏多", "- **方向**：偏空").replace("信心：中", "**信心：** 高")
    assert parse_prediction(bold)["direction"] == "偏空"
    assert parse_prediction(bold)["confidence"] == "高"


@pytest.mark.parametrize("broken, hint", [
    ("沒有預測段落", "找不到"),
    (GOOD.replace("方向：偏多", "方向：看漲"), "方向"),
    (GOOD.replace("方向：偏多", "方向：偏多或偏空"), "方向"),
    (GOOD.replace("信心：中", "信心：80%"), "信心"),
    (GOOD.replace("依據：10/30 收盤 1,450 元站上月線", "依據："), "依據"),
])
def test_wrong_format_gives_a_message_the_agent_can_act_on(broken, hint):
    with pytest.raises(PredictionFormatError, match=hint):
        parse_prediction(broken)


def test_scoring_is_done_by_code():
    assert score("偏多", 3.2) is True
    assert score("偏多", -1.0) is False
    assert score("偏空", -1.0) is True
    assert score("無法判斷", 5.0) is None
    assert score("偏多", None) is None


def test_quiz_tool_rejects_bad_blanks_with_instructions():
    assert "YYYYMMDD" in json.loads(run_quiz.invoke({"stock": "2330", "start": "10月20日", "end": "20261030"}))["error"]
    assert "早於今天" in json.loads(run_quiz.invoke({"stock": "2330", "start": "20990101", "end": "20990110"}))["error"]
    assert "找不到" in json.loads(run_quiz.invoke({"stock": "不存在的公司", "start": "20261020", "end": "20261030"}))["error"]
    assert "找不到美股" in json.loads(run_quiz.invoke({"stock": "ZZZZ", "start": "20261020", "end": "20261030"}))["error"]


def test_valid_blanks_and_knowledge_cutoff_note():
    ok = validate("台積電", "2026-10-20", "2026/10/30")
    assert ok["code"] == "2330" and ok["range"] == "20261020~20261030" and ok["notes"] == []
    old = validate("2330", "20250101", "20250110")
    assert "知識截止" in old["notes"][0]


def test_quiz_cannot_start_another_quiz_or_write_memory():
    assert {"run_quiz", "update_user_memory"} <= QUIZ_EXCLUDED_TOOLS


class _FakeAgent:
    """第一次回答格式錯，請它重寫後才對；用來測「格式錯就重寫、程式計分」的流程。"""

    def __init__(self):
        self.turns = []

    async def ainvoke(self, data, _cfg):
        message = data["messages"][0]["content"]
        self.turns.append(message)
        if len(self.turns) == 1:
            text = "台積電看起來不錯。\n## 預測（測驗模式）\n方向：看漲\n信心：中\n依據：站上月線"
        else:
            text = GOOD
        call = SimpleNamespace(tool_calls=[{"name": "detect_pattern", "args": {"stock": "2330"}}], content="")
        return {"messages": [call, SimpleNamespace(tool_calls=None, content=text)]}


def test_runner_asks_for_a_rewrite_then_scores_against_real_prices():
    agent = _FakeAgent()

    async def make_agent(_start, _end, _thinking):
        return agent

    result = asyncio.run(run_quiz_once("20261020~20261030", "台積電會漲嗎？", make_agent=make_agent))
    assert len(agent.turns) == 2 and "格式不對" in agent.turns[1]
    assert result["prediction"]["direction"] == "偏多"
    assert result["format_errors"] and "方向" in result["format_errors"][0]
    assert result["score"]["code"] == "2330"
    days = [r["days"] for r in result["score"]["results"]]
    assert days == [1, 5, 20]
    for r in result["score"]["results"]:
        assert r["correct"] == (r["change_pct"] > 0)


def test_prediction_must_be_for_the_assigned_stock():
    """Agent 只能交「指定股票」的預測；寫成別檔會被要求重寫，計分仍用指定的股票與日期。"""

    class _WrongStockAgent(_FakeAgent):
        async def ainvoke(self, data, _cfg):
            self.turns.append(data["messages"][0]["content"])
            text = GOOD.replace("股票：2330", "股票：2454") if len(self.turns) == 1 else GOOD
            return {"messages": [SimpleNamespace(tool_calls=None, content=text)]}

    agent = _WrongStockAgent()

    async def make_agent(_start, _end, _thinking):
        return agent

    result = asyncio.run(run_quiz_once("20261020~20261030", "台積電會漲嗎？", stock="2330", make_agent=make_agent))
    assert "只能填 2330" in agent.turns[1]
    assert result["prediction"]["stock"] == "2330"
    assert result["score"]["code"] == "2330"
    assert result["period"]["end"] == "2026-10-30"


def _fake_result(range_text, question, thinking=None, stock=None, make_agent=None):
    """假的 run_quiz_once：記下程式交給它的股票、期間、問題。"""
    _FAKE_CALLS.append({"range": range_text, "question": question, "stock": stock})
    start, end = range_text.split("~")
    return {
        "period": {"start": f"{start[:4]}-{start[4:6]}-{start[6:]}", "end": f"{end[:4]}-{end[4:6]}-{end[6:]}"},
        "answer": GOOD, "tool_calls": [{"name": "detect_pattern", "args": {"stock": stock}}],
        "prediction": {"stock": stock, "direction": "偏多", "confidence": "中", "reason": "測試"},
        "format_errors": [], "warnings": [], "answer_key": [],
        "number_check": {"checked": 3, "verified": 2, "issues": ["1,999 元在工具回傳裡找不到"]},
        "evidence_strength": {"summary": "新聞 3 篇"},
        "score": {"code": stock, "direction": "偏多", "results": [
            {"days": 1, "change_pct": 1.0, "correct": True},
            {"days": 5, "change_pct": -2.0, "correct": False},
            {"days": 20, "change_pct": 3.0, "correct": True}]},
    }


_FAKE_CALLS: list = []


async def _async_fake(*args, **kwargs):
    return _fake_result(*args, **kwargs)


def test_batch_uses_the_question_sheet_and_resumes(tmp_path, monkeypatch, capsys):
    """批次測驗：股票、日期、問題都來自題目表；結果每題寫一行；再跑一次會跳過已完成的題目。"""
    import quiz_mode.runner as runner
    from quiz_mode import batch

    monkeypatch.setattr(runner, "run_quiz_once", _async_fake)
    _FAKE_CALLS.clear()
    sheet = tmp_path / "q.csv"
    sheet.write_text("stock,start,end,question\n台積電,20261020,20261030,\n2454,2026-10-20,2026-10-30,\nZZZZ,20261020,20261030,\n",
                     encoding="utf-8")
    out = tmp_path / "out.csv"
    rows = asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert [c["stock"] for c in _FAKE_CALLS] == ["2330", "2454"]
    assert all(c["range"] == "20261020~20261030" for c in _FAKE_CALLS)
    assert "接下來一個月會漲還是跌" in _FAKE_CALLS[0]["question"] and "2330" in _FAKE_CALLS[0]["question"]
    assert len(rows) == 3 and "找不到美股" in rows[2]["error"]
    assert rows[0]["correct_1d"] == "1" and rows[0]["correct_5d"] == "0"
    assert rows[0]["numbers_checked"] == "3" and rows[0]["numbers_verified"] == "2"
    assert "1,999" in rows[0]["number_issues"] and rows[0]["news_strength"] == "新聞 3 篇"
    assert json.loads(rows[0]["tool_args"]) == [{"name": "detect_pattern", "args": {"stock": "2330"}}]

    asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert len(_FAKE_CALLS) == 2  # 第二次全部跳過（壞掉的那題也已經記錄）
    summary = batch.summarize(rows)
    assert "Agent 命中 2/2" in summary and "永遠猜漲" in summary
    assert "數字核查：回答裡 6 個數字，4 個" in summary


def test_command_line_stock_option_fixes_the_stock(monkeypatch, capsys):
    import quiz_mode.cli as cli

    monkeypatch.setattr(cli, "run_quiz_once", _async_fake)
    _FAKE_CALLS.clear()
    cli.run("20261020~20261030", "", None, "台積電")
    assert _FAKE_CALLS[-1]["stock"] == "2330"
    assert "指定股票：台積電（2330）" in capsys.readouterr().out
    with pytest.raises(ValueError, match="找不到"):
        cli.run("20261020~20261030", "", None, "不存在的公司")


def test_web_quiz_button_checks_blanks_before_running(monkeypatch):
    from fastapi.testclient import TestClient

    import stock_advisor.web as web

    monkeypatch.setattr(web, "run_quiz_once", _async_fake)
    _FAKE_CALLS.clear()
    client = TestClient(web.app)
    bad = client.post("/api/quiz", json={"stock": "2330", "start": "2099-01-01", "end": "2099-01-10"})
    assert bad.status_code == 422 and "早於今天" in bad.json()["detail"]
    ok = client.post("/api/quiz", json={"stock": "台積電", "start": "2026-10-20", "end": "2026-10-30", "thinking": False})
    assert ok.status_code == 200
    assert ok.json()["stock"]["code"] == "2330" and _FAKE_CALLS[-1]["stock"] == "2330"
    assert ok.json()["score"]["results"][0]["correct"] is True


def test_batch_retries_network_errors_and_counts_each_question_once(tmp_path, monkeypatch):
    import quiz_mode.runner as runner
    from quiz_mode import batch

    calls = {"n": 0}

    async def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("NVIDIA 伺服器沒有回應")
        return _fake_result(*args, **kwargs)

    monkeypatch.setattr(runner, "run_quiz_once", flaky)
    sheet = tmp_path / "q.csv"
    sheet.write_text("stock,start,end\n2330,20261020,20261030\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    first = asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert "ConnectionError" in first[0]["error"]
    second = asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert calls["n"] == 2 and len(second) == 1 and second[0]["direction"] == "偏多"
    asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert calls["n"] == 2  # 成功之後就不再重跑


def test_runner_records_the_number_check():
    """測驗結果要記錄數字核查：回答裡的 1,450 在工具回傳裡找得到，1,999 找不到。"""

    class _ToolAgent:
        async def ainvoke(self, data, _cfg):
            call = SimpleNamespace(tool_calls=[{"name": "detect_pattern", "args": {"stock": "2330"}}], content="")
            tool = SimpleNamespace(type="tool", tool_calls=None, content='{"close": 1450, "date": "2026-10-30"}')
            text = GOOD.replace("依據：10/30 收盤 1,450 元站上月線", "依據：10/30 收盤 1,450 元，目標 1,999 元")
            return {"messages": [call, tool, SimpleNamespace(tool_calls=None, content=text)]}

    async def make_agent(_start, _end, _thinking):
        return _ToolAgent()

    result = asyncio.run(run_quiz_once("20261020~20261030", "台積電會漲嗎？", stock="2330", make_agent=make_agent))
    check = result["number_check"]
    assert check["checked"] >= 2 and check["verified"] < check["checked"]
    assert any("1,999" in issue or "1999" in issue for issue in check["issues"])


def test_news_tool_crash_is_found_but_no_news_found_is_not():
    from quiz_mode.runner import news_failures

    crash = SimpleNamespace(type="tool", name="research_news",
                            content=json.dumps({"error": "查詢新聞失敗：[429] Too Many Requests"}, ensure_ascii=False))
    none_found = SimpleNamespace(type="tool", name="research_news",
                                 content=json.dumps({"error": "找不到 台積電 近期相關的新聞"}, ensure_ascii=False))
    other = SimpleNamespace(type="tool", name="detect_pattern", content='{"error": "查詢新聞失敗"}')
    assert news_failures([crash, none_found, other]) == ["查詢新聞失敗：[429] Too Many Requests"]


def test_batch_retries_news_crashes_and_stops_after_three_failures(tmp_path, monkeypatch):
    import quiz_mode.runner as runner
    from quiz_mode import batch

    calls = {"n": 0}

    async def news_down(*args, **kwargs):
        calls["n"] += 1
        return {**_fake_result(*args, **kwargs), "news_errors": ["查詢新聞失敗：[429]"]}

    monkeypatch.setattr(runner, "run_quiz_once", news_down)
    sheet = tmp_path / "q.csv"
    sheet.write_text("stock,start,end\n2330,20261020,20261030\n2454,20261020,20261030\n"
                     "2317,20261020,20261030\n2308,20261020,20261030\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    rows = asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert calls["n"] == 3  # 第 4 題沒有跑
    assert all(r["error"].startswith("新聞查詢失敗") for r in rows)
    assert "沒有可計分的題目" in batch.summarize(rows)  # 新聞出錯的題目不計分

    monkeypatch.setattr(runner, "run_quiz_once", _async_fake)
    rows = asyncio.run(batch.run_batch(batch.read_questions(sheet), out, None))
    assert len(rows) == 4 and not any(r["error"] for r in rows)  # 恢復後全部重跑成功，每題只算最後一次


def test_batch_results_file_is_separate_for_each_embedding_provider(monkeypatch):
    """不同的新聞向量模型 = 不同版本的 Agent，結果檔分開，命中率才不會混在一起。"""
    from pathlib import Path

    from quiz_mode.batch import default_out

    monkeypatch.setenv("EMBED_PROVIDER", "nvidia")
    assert default_out(Path("eval_2026.csv")).name == "eval_2026_results.csv"
    monkeypatch.setenv("EMBED_PROVIDER", "gemini")
    assert default_out(Path("eval_2026.csv")).name == "eval_2026_results_gemini.csv"


def test_news_only_switch_keeps_only_listed_tools_and_uses_own_file(monkeypatch):
    """消融實驗：QUIZ_TOOLS=research_news 時測驗 Agent 只拿到新聞工具，結果另開檔案；沒設定時跟原本一樣。"""
    import asyncio
    from pathlib import Path

    from langchain_core.tools import tool

    import quiz_mode.runner as runner
    from quiz_mode.batch import default_out

    @tool
    def research_news(stock: str) -> str:
        """news"""
        return ""

    @tool
    def detect_pattern(codes: str) -> str:
        """pattern"""
        return ""

    captured = {}

    async def fake_load_tools():
        return [research_news, detect_pattern]

    def fake_create_agent(model, tools, system_prompt, checkpointer):
        captured["tools"] = [t.name for t in tools]
        captured["prompt"] = system_prompt
        return object()

    import stock_advisor.agent as team_agent
    monkeypatch.setattr(team_agent, "load_tools", fake_load_tools)
    monkeypatch.setattr(team_agent, "get_team_llm", lambda thinking=None: None)
    monkeypatch.setattr(runner, "create_agent", fake_create_agent)
    monkeypatch.setenv("EMBED_PROVIDER", "gemini")

    monkeypatch.delenv("QUIZ_TOOLS", raising=False)
    asyncio.run(runner._default_agent("2026-07-01", "2026-07-03", False))
    assert captured["tools"] == ["research_news", "detect_pattern"]
    assert default_out(Path("eval_2026.csv")).name == "eval_2026_results_gemini.csv"

    monkeypatch.setenv("QUIZ_TOOLS", "research_news")
    asyncio.run(runner._default_agent("2026-07-01", "2026-07-03", False))
    assert captured["tools"] == ["research_news"]
    assert "只提供這些工具：research_news" in captured["prompt"]
    assert default_out(Path("eval_2026.csv")).name == "eval_2026_results_gemini_newsonly.csv"
