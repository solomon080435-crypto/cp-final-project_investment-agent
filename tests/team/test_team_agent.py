"""整合部分的離線測試（不呼叫 LLM、不上網）。執行：uv run pytest tests/team"""

import asyncio
import json
from pathlib import Path

from news_research.models import Evidence

ROOT = Path(__file__).resolve().parents[2]


def test_all_ten_tools_are_loaded():
    from stock_advisor.agent import load_tools

    names = [t.name for t in asyncio.run(load_tools())]
    assert sorted(names) == sorted(
        [
            "detect_pattern",
            "explain_concept",
            "backtest_pattern",
            "research_news",
            "show_chart",
            "screen_stock",
            "get_user_memory",
            "update_user_memory",
            "audit_investment_risk",
            "run_quiz",
        ]
    )


def test_persona_keeps_pattern_rules_and_resolves_conflicts():
    from technical_analysis.agent import PERSONA as pattern
    from stock_advisor.agent import PERSONA

    assert PERSONA.startswith(pattern)  # 王鎌禕 的規則原封不動
    assert "screen_stock" in PERSONA and "S&P 100" in PERSONA
    assert "新聞請用 research_news" in PERSONA  # 選股版原本說「新聞做不到」，整合版改掉


def test_thinking_switch(monkeypatch):
    from stock_advisor.agent import get_team_llm, thinking_enabled

    monkeypatch.delenv("TEAM_AGENT_THINKING", raising=False)
    monkeypatch.setenv("LLM_THINKING", "off")  # 新聞分析的設定，不影響整合 Agent
    assert thinking_enabled() is True
    assert thinking_enabled(False) is False
    monkeypatch.setenv("TEAM_AGENT_THINKING", "off")
    assert thinking_enabled() is False
    llm = get_team_llm(False)
    assert llm.model_kwargs["chat_template_kwargs"]["enable_thinking"] is False


def test_every_package_uses_the_shared_data_folder():
    from news_research.config import DATA_DIR as news_data
    from stock_screener.data import DATA_DIR as screener_data
    from technical_analysis.data import DATA as pattern_data

    assert news_data == screener_data == pattern_data.resolve() == ROOT / "data"


def test_old_news_copy_is_gone_and_research_news_uses_investment_agent(monkeypatch):
    from technical_analysis import tools_news

    assert not (ROOT / "src" / "technical_analysis" / "news").exists()

    class FakePipeline:
        def collect(self, query):
            self.query = query
            ev = Evidence("台積電法說會內容", "台積電法說會", "https://news.test/a", "2026-12-12T01:00:00Z")
            return [ev], True, [{"name": "multi_source_news_search", "detail": "fake"}]

    fake = FakePipeline()
    monkeypatch.setattr(tools_news, "_pipeline", fake)
    monkeypatch.setattr(tools_news, "price_move", lambda code: {"date": "2026-12-11", "change_5d_pct": -3.2})
    monkeypatch.setattr(tools_news, "stock_name", lambda code: "台積電")
    result = json.loads(tools_news.research_news.invoke({"stock": "2330", "question": "法說會"}))
    assert fake.query == "台積電 法說會"
    assert result["news"][0]["url"] == "https://news.test/a"
    assert result["price_move"]["change_5d_pct"] == -3.2


def test_prices_from_both_projects_were_merged_without_conflicts():
    rows = json.loads((ROOT / "data" / "prices" / "2330.json").read_text(encoding="utf-8"))
    dates = [r["date"] for r in rows]
    assert dates == sorted(set(dates))  # 由舊到新、沒有重複
    assert dates[0] <= "2023-12-01"  # 選股版從 2023-12 開始
    assert (ROOT / "data" / "prices" / "NVDA.json").exists()  # 美股也在


def test_screen_stock_runs_on_merged_data():
    from stock_screener.tools_screen import screen_stock

    result = json.loads(screen_stock.invoke({"codes": "0050", "top_n": 3}))
    assert "error" not in result, result
    assert len(result["results"]) == 3


def test_one_stock_updated_ahead_does_not_exclude_the_others():
    import pandas as pd

    from stock_screener.tools_screen import align_to_common_day

    def frame(last_day):
        days = pd.date_range(end=last_day, periods=3, freq="D")
        return pd.DataFrame({"date": days, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1})

    frames = {"2330": frame("2026-12-11"), "2317": frame("2026-12-10"), "2454": frame("2026-12-10")}
    notes = align_to_common_day(frames, {"2330": "TW", "2317": "TW", "2454": "TW"})
    assert frames["2330"]["date"].iloc[-1] == pd.Timestamp("2026-12-10")
    assert "2026-12-10" in notes[0] and "2330" in notes[0]


# --- 測驗模式（src/quiz_mode/）：各套件的時間截止擴充點 -----------------------
def test_quiz_mode_cuts_off_every_package_and_restores():
    from news_research import freshness
    from quiz_mode import activate, parse_range
    from stock_screener import data as screener_data
    from technical_analysis import data as pattern_data

    window = parse_range("20260917~20260929")
    with activate(window) as day:
        assert day == "2026-09-29"
        assert freshness.default_window() is window
        assert freshness.local_today().isoformat() == "2026-09-29"
        assert pattern_data.price_cutoff() == "2026-09-29"
        tw = screener_data.load_prices("2330")
        us = screener_data.load_prices("NVDA")
        assert tw[-1]["date"] <= "2026-09-29"
        assert us[-1]["date"] <= "2026-09-28"  # 美股早一天：美國 9/29 收盤是台灣 9/30 清晨
        assert pattern_data.start_for(120) <= "2026-03"  # 從截止日往回算，不是從今天
    assert freshness.window_override() is None
    assert pattern_data.price_cutoff() is None and screener_data.price_cutoff() is None
    assert screener_data.load_prices("2330")[-1]["date"] > "2026-09-29"


def test_screen_stock_in_quiz_mode_uses_the_cutoff_day():
    from quiz_mode import activate, parse_range
    from stock_screener.tools_screen import screen_stock

    with activate(parse_range("20261001~20261015")):
        result = json.loads(screen_stock.invoke({"codes": "0050", "top_n": 3}))
    assert result["as_of"] <= "2026-10-15"


def test_answer_key_finds_codes_and_measures_later_moves():
    from quiz_mode.answer_key import actual_moves, codes_from_tool_calls

    calls = [{"name": "research_news", "args": {"stock": "2330"}},
             {"name": "screen_stock", "args": {"codes": ["NVDA", "0050"]}},
             {"name": "detect_pattern", "args": {"codes": ["0050"]}}]
    assert codes_from_tool_calls(calls) == ["2330", "NVDA"]
    move = actual_moves("2330", "2026-10-15")
    assert move["base_date"] <= "2026-10-15"
    assert [m["days"] for m in move["moves"]] == [1, 5, 20]
    assert move["moves"][0]["date"] > "2026-10-15"


def test_taiwan_time_is_used_regardless_of_the_computer_clock():
    import time

    from technical_analysis import data as pattern_data

    expected = time.strftime("%Y-%m-%d", time.gmtime(time.time() + 8 * 3600))
    assert pattern_data.tw_date() == expected
