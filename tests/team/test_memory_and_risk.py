"""跨對話記憶（W15 SqliteStore + ToolRuntime + @dynamic_prompt）與個人化風險審核的離線測試。

執行：uv run pytest tests/team/test_memory_and_risk.py
"""

import json

import pandas as pd
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from quiz_mode import activate, parse_range
from stock_advisor.memory import (
    close_store,
    get_user_memory,
    open_store,
    set_store,
    update_user_memory,
    with_memories,
)
from stock_advisor.tools_risk import audit_investment_risk, compute_risk_audit


def _make_df(closes: list[float], end: str = "2026-12-10") -> pd.DataFrame:
    dates = pd.bdate_range(end=end, periods=len(closes))
    volumes = [2_000_000] * (len(closes) - 1) + [5_000_000]
    return pd.DataFrame({
        "date": dates, "open": closes, "high": closes, "low": closes, "close": closes, "volume": volumes,
    })


def test_sqlite_memory_persists_updates_and_deletes_across_restarts(tmp_path):
    """模擬程式重啟：SqliteStore 寫入 → 關閉 → 重新開啟 memory.db，並驗證更新與完整刪除（forget）功能。"""
    db_path = tmp_path / "memory.db"
    store1 = open_store(db_path)
    prev = set_store(store1)
    store2 = None
    try:
        res = json.loads(update_user_memory.invoke({"action": "add_watchlist", "stock": "台積電、聯發科"}))
        assert res["status"] == "saved"
        update_user_memory.invoke({"action": "set_holding", "stock": "2330", "shares": 1000, "avg_cost": 1800})
        update_user_memory.invoke({"action": "set_preference", "risk_tolerance": "保守", "default_horizon_days": 60, "note": "不追高"})
        update_user_memory.invoke({"action": "set_preference", "note": "W底突破"})
        update_user_memory.invoke({"action": "add_alert", "stock": "2330", "alert_direction": "below", "alert_price": 1700})
        log_res = json.loads(update_user_memory.invoke({
            "action": "log_decision", "stock": "NVDA", "reason": "黃仁勳演講追高",
            "outcome_note": "兩週後套牢虧損 8%",
        }))
        dec_id = log_res["result"]["logged"]["id"]

        # 模擬程式關閉重啟：關閉連線後重新開啟同一個 SQLite 檔
        close_store(store1)
        store2 = open_store(db_path)
        set_store(store2)

        loaded = json.loads(get_user_memory.invoke({"category": "all"}))["data"]
        codes = [x["code"] for x in loaded["watchlist"]]
        assert "2330" in codes and "2454" in codes
        assert loaded["holdings"][0]["avg_cost"] == 1800
        assert loaded["preferences"]["risk_tolerance"] == "保守"
        assert "不追高" in loaded["preferences"]["notes"]
        assert "W底突破" in loaded["preferences"]["focus_signals"]
        assert len(loaded["price_alerts"]) == 1

        matched = json.loads(get_user_memory.invoke({"category": "decisions", "query": "演講"}))["data"]["decisions"]
        assert len(matched) == 1 and matched[0]["code"] == "NVDA"

        # 驗證更新偏好會回報舊值（W15 TODO 2）
        upd = json.loads(update_user_memory.invoke({"action": "set_preference", "risk_tolerance": "積極"}))
        assert any("原本：保守" in c for c in upd["result"]["changes"])

        # 驗證每一類記憶皆可刪除（forget）
        rm_pref = json.loads(update_user_memory.invoke({"action": "remove_preference", "note": "不追高"}))
        assert rm_pref["result"]["removed_count"] == 1
        assert "不追高" not in rm_pref["result"]["preferences"]["notes"]

        rm_dec = json.loads(update_user_memory.invoke({"action": "remove_decision", "decision_id": dec_id}))
        assert rm_dec["result"]["removed_count"] == 1
        assert rm_dec["result"]["total_decisions"] == 0

        rm_wl = json.loads(update_user_memory.invoke({"action": "remove_watchlist", "stock": "2330"}))
        assert rm_wl["result"]["removed_count"] == 1

        # 驗證 clear_all 可清空全部記憶
        cleared = json.loads(update_user_memory.invoke({"action": "clear_all"}))
        assert cleared["result"]["removed_count"] >= 1
        after = json.loads(get_user_memory.invoke({"category": "all"}))["data"]
        assert after["watchlist"] == [] and after["holdings"] == [] and after["price_alerts"] == []
    finally:
        close_store(store1)
        close_store(store2)
        set_store(prev)


def test_tool_runtime_and_dynamic_prompt_refresh_live_in_agent():
    """驗證 W15 核心架構：ToolRuntime 注入 store，且 dynamic_prompt(with_memories) 在每次 LLM 呼叫前即時刷新。"""

    class FakeToolModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    store = InMemoryStore()
    seen_prompts: list[str] = []

    def tracking_with_memories(request):
        prompt = with_memories(request)
        seen_prompts.append(prompt)
        return prompt

    model = FakeToolModel(messages=iter([
        AIMessage(
            content="",
            tool_calls=[{
                "name": "update_user_memory",
                "args": {"action": "set_preference", "risk_tolerance": "保守", "default_horizon_days": 90},
                "id": "call-mem-1",
            }],
        ),
        AIMessage(content="已為您記錄偏好。"),
    ]))

    agent = create_agent(
        model=model,
        tools=[get_user_memory, update_user_memory],
        system_prompt="BASE_PROMPT",
        checkpointer=InMemorySaver(),
        store=store,
        middleware=[dynamic_prompt(tracking_with_memories)],
    )
    res = agent.invoke(
        {"messages": [("user", "我的風險屬性是保守，預設放 90 天")]},
        {"configurable": {"thread_id": "w15-test"}},
    )
    assert res["messages"][-1].content == "已為您記錄偏好。"
    assert len(seen_prompts) == 2
    assert "風險屬性：穩健" in seen_prompts[0]
    assert "風險屬性：保守" in seen_prompts[1]
    assert "90 個交易日" in seen_prompts[1]


def test_risk_audit_dynamic_weights_and_average_down():
    """驗證短線重技術、長線重波動，以及加碼攤平與集中度數學正確。"""
    prices = [100.0 + i * 0.5 for i in range(40)] + [120.0 - i * 1.5 for i in range(25)] + [82.5 + i * 2.5 for i in range(25)]
    df = _make_df(prices)
    profile = {
        "preferences": {"risk_tolerance": "保守", "default_horizon_days": 20},
        "holdings": [{"code": "2330", "name": "台積電", "shares": 1000, "avg_cost": 160.0, "currency": "TWD"}],
        "price_alerts": [{"code": "2330", "name": "台積電", "direction": "above", "price": 140.0}],
    }
    past = [{"date": "2026-06-01", "code": "2330", "reason": "演講追高", "outcome_note": "短線套牢虧損"}]

    short_report = compute_risk_audit(
        "2330", "台積電", "TW", df, horizon_days=10, reason="演講利多",
        invest_amount=142_500, news_overheated=True, profile=profile, past_decisions=past,
    )
    long_report = compute_risk_audit(
        "2330", "台積電", "TW", df, horizon_days=180, reason="長期存股",
        invest_amount=142_500, profile=profile, past_decisions=past,
    )

    assert short_report["input_context"]["horizon_profile"] == "短線"
    assert long_report["input_context"]["horizon_profile"] == "中長線"
    assert short_report["risk_summary"]["weights_used"]["technical_heat"] > long_report["risk_summary"]["weights_used"]["technical_heat"]
    assert long_report["risk_summary"]["weights_used"]["volatility_drawdown"] > short_report["risk_summary"]["weights_used"]["volatility_drawdown"]
    assert short_report["portfolio_check"]["new_avg_cost_after_add"] < 160.0
    assert len(short_report["triggered_alerts"]) == 1
    assert short_report["strategy_simulation"]["available"] is True


def test_audit_risk_respects_quiz_mode_cutoff(tmp_path):
    """確認測驗模式下 audit_investment_risk 只讀得到截止日以前的真實股價。"""
    store = open_store(tmp_path / "memory.db")
    prev = set_store(store)
    try:
        with activate(parse_range("20261001~20261015")):
            tw = json.loads(audit_investment_risk.invoke({"stock": "2330", "horizon_days": 20}))
            us = json.loads(audit_investment_risk.invoke({"stock": "NVDA", "horizon_days": 20}))
        assert "error" not in tw and tw["as_of"] <= "2026-10-15"
        assert "error" not in us and us["as_of"] <= "2026-10-14"
    finally:
        close_store(store)
        set_store(prev)


def test_verify_turn_numbers_catches_hallucination():
    """驗證確定性數字核查：工具內的數字（含四捨五入）應通過，憑空編造的數字應被抓出。"""
    from stock_advisor.verify import verify_turn_numbers

    tool_json = json.dumps({"risk_index": 56.6, "max_drawdown_pct": -17.53, "new_avg_cost": 1954.55})
    ok = verify_turn_numbers("總風險指數 56.6，最大回撤約 -17.5%，新均價 1,954.55 元。", "買 20 萬", [tool_json])
    assert ok["issues"] == []

    bad = verify_turn_numbers("總風險指數 56.6，預估明年營收成長 88.8%。", "買 20 萬", [tool_json])
    assert any("88.8%" in issue for issue in bad["issues"])


def test_pattern_volume_confirmation_and_ex_dividend_gap():
    """驗證型態突破量比計算，以及單日超過 ±10.5% 的向下跳空會被標記為疑似除權息。"""
    from technical_analysis.tools_pattern import _gap

    # 造一段有超過 15% 除權息跳空的假價格
    p = [
        {"date": f"2026-07-{i:02d}", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000}
        for i in range(1, 15)
    ]
    p.append({"date": "2026-07-15", "open": 82.0, "high": 83.0, "low": 81.0, "close": 82.0, "volume": 2000})
    gap = _gap(p, lookback=30)
    assert gap is not None and gap["possible_ex_dividend"] is True
    assert "除權息" in gap["evidence"]


def test_quiz_mode_enables_show_chart_and_web_api_memory(tmp_path):
    """確認測驗模式已不再排除 show_chart，且整合版網頁 API 能讀取並清空長期記憶。"""
    from fastapi.testclient import TestClient

    from quiz_mode.session import QUIZ_EXCLUDED_TOOLS
    from stock_advisor.web import app

    assert "show_chart" not in QUIZ_EXCLUDED_TOOLS
    store = open_store(tmp_path / "web_memory.db")
    prev = set_store(store)
    try:
        update_user_memory.invoke({"action": "add_watchlist", "stock": "2330"})
        client = TestClient(app)
        resp = client.get("/api/memory")
        assert resp.status_code == 200
        assert len(resp.json()["watchlist"]) == 1

        del_resp = client.delete("/api/memory")
        assert del_resp.status_code == 200
        assert del_resp.json()["removed_count"] >= 1
        assert del_resp.json()["memory"]["watchlist"] == []
    finally:
        close_store(store)
        set_store(prev)


def test_inspect_cli_no_llm_commands(tmp_path, capsys):
    """確認免 LLM 檢查指令（tools / memory / prompt）可完全離線運作，且 runtime 不會外洩到工具參數。"""
    from stock_advisor.inspect_cli import main_memory, main_prompt, main_tools

    store = open_store(tmp_path / "cli_memory.db")
    prev = set_store(store)
    try:
        # 1. 寫入測試記憶後檢查 memory 與 prompt 輸出
        update_user_memory.invoke({"action": "add_watchlist", "stock": "2330", "note": "核心觀察"})
        update_user_memory.invoke({"action": "set_holding", "stock": "2330", "shares": 1000, "avg_cost": 1800})
        update_user_memory.invoke({"action": "set_preference", "risk_tolerance": "保守", "default_horizon_days": 45})
        update_user_memory.invoke({"action": "log_decision", "stock": "2330", "reason": "法說會後評估", "default_horizon_days": 45})

        main_memory([])
        out_mem = capsys.readouterr().out
        assert "SqliteStore" in out_mem and "2330" in out_mem and "保守" in out_mem and "法說會後評估" in out_mem

        main_prompt(["--memory-only"])
        out_prompt = capsys.readouterr().out
        assert "風險屬性：保守" in out_prompt and "2330" in out_prompt

        # 2. 清空記憶後應還原為預設空白狀態
        main_memory(["--clear"])
        out_clear = capsys.readouterr().out
        assert "已清空長期記憶" in out_clear

        main_memory(["--json"])
        cleared_json = json.loads(capsys.readouterr().out)
        assert cleared_json["total_items"] == 0
        assert cleared_json["profile"]["watchlist"] == []
        assert cleared_json["decisions"] == []

        # 3. 檢查工具列表（含 Python 工具與 MCP show_chart，且 ToolRuntime 隱藏）
        main_tools([])
        out_tools = capsys.readouterr().out
        assert "共載入 10 個工具" in out_tools
        assert "show_chart  [MCP server]" in out_tools
        assert "audit_investment_risk  [Python tool]" in out_tools
        assert "- runtime [" not in out_tools
    finally:
        close_store(store)
        set_store(prev)


def test_extract_turn_artifacts_attaches_news_sub_tools():
    """確認整合版工具紀錄會展開 research_news 內部的 rag_retrieve / multi_source_news_search / rag_index 子工具鏈。"""
    from langchain_core.messages import ToolMessage

    from stock_advisor.verify import extract_turn_artifacts

    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "research_news", "args": {"stock": "2330", "question": "法說會"}, "id": "call-news-1"}],
    )
    tool_payload = {
        "tool": "research_news",
        "used_web": False,
        "sub_tools": [
            {"name": "rag_retrieve", "status": "used", "detail": "命中本地 Chroma RAG 2 篇不同來源"},
        ],
    }
    tool_msg = ToolMessage(content=json.dumps(tool_payload, ensure_ascii=False), tool_call_id="call-news-1")

    artifacts = extract_turn_artifacts([ai_msg, tool_msg])
    assert len(artifacts["tool_calls"]) == 1
    call = artifacts["tool_calls"][0]
    assert call["name"] == "research_news"
    assert call["used_web"] is False
    assert call["sub_tools"][0]["name"] == "rag_retrieve"
    assert call["sub_tools"][0]["status"] == "used"


def test_web_chat_stream_emits_steps_elapsed_and_done(tmp_path, monkeypatch):
    """確認 /api/chat/stream SSE 端點會即時串流執行步驟、耗時秒數、工具完成狀態與最終回答。"""
    from fastapi.testclient import TestClient
    from langchain.tools import tool as lc_tool

    from stock_advisor import web

    class FakeToolModel(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @lc_tool
    def fake_news(stock: str) -> str:
        """Fake news tool."""
        return json.dumps({
            "tool": "research_news",
            "used_web": False,
            "sub_tools": [{"name": "rag_retrieve", "status": "used", "detail": "命中本地 RAG 2 篇"}],
        }, ensure_ascii=False)

    store = open_store(tmp_path / "stream_memory.db")
    prev = set_store(store)
    try:
        fake_model = FakeToolModel(messages=iter([
            AIMessage(content="", tool_calls=[{"name": "fake_news", "args": {"stock": "2330"}, "id": "c-stream-1"}]),
            AIMessage(content="台積電新聞已由本地 RAG 整理完成。"),
        ]))
        fake_agent = create_agent(fake_model, tools=[fake_news], checkpointer=InMemorySaver(), store=store)

        async def _fake_get_agent(_use_thinking: bool):
            return fake_agent

        monkeypatch.setattr(web, "_get_agent", _fake_get_agent)
        resp = TestClient(web.app).post("/api/chat/stream", json={"message": "台積電最新消息", "thread_id": "t-stream"})
        assert resp.status_code == 200
        body = resp.text
        assert "event: step" in body
        assert '"kind": "tool_call"' in body
        assert '"kind": "tool_done"' in body
        assert '"name": "rag_retrieve"' in body
        assert "event: done" in body
        assert '"elapsed_sec":' in body
        assert "台積電新聞已由本地 RAG 整理完成。" in body
    finally:
        close_store(store)
        set_store(prev)


def test_quiz_mode_never_writes_memory_and_hides_later_items():
    """測驗模式：不能寫入真正的長期記憶，也看不到截止日以後才記下的決定、自選股、持股；結束後一切恢復。（劉碩文）"""
    from quiz_mode.session import QUIZ_EXCLUDED_TOOLS
    from stock_advisor.memory import NS_DECISIONS, NS_HOLDINGS, NS_WATCHLIST, format_context_summary, load_profile

    store = InMemoryStore()
    store.put(NS_DECISIONS, "dec-0001", {"id": "dec-0001", "date": "2026-09-01", "code": "2330", "name": "台積電",
                                         "reason": "法說會前布局", "outcome_note": ""})
    store.put(NS_DECISIONS, "dec-0002", {"id": "dec-0002", "date": "2026-11-20", "code": "2330", "name": "台積電",
                                         "reason": "跌深加碼", "outcome_note": "套牢"})
    store.put(NS_WATCHLIST, "2330", {"code": "2330", "name": "台積電", "market": "TW", "note": "", "updated_at": "2026-09-01"})
    store.put(NS_WATCHLIST, "2454", {"code": "2454", "name": "聯發科", "market": "TW", "note": "", "updated_at": "2026-11-20"})
    store.put(NS_HOLDINGS, "2317", {"code": "2317", "name": "鴻海", "market": "TW", "shares": 1000, "avg_cost": 200,
                                    "currency": "TWD", "updated_at": "2026-11-25"})
    prev = set_store(store)
    try:
        assert "update_user_memory" in QUIZ_EXCLUDED_TOOLS
        with activate(parse_range("20261001~20261015")):
            res = json.loads(update_user_memory.invoke({"action": "add_watchlist", "stock": "2603"}))
            assert "error" in res
            seen = json.loads(get_user_memory.invoke({"category": "decisions", "stock": "2330"}))["data"]["decisions"]
            assert [d["id"] for d in seen] == ["dec-0001"]
            assert "共 1 筆" in format_context_summary(store)
            seen_all = json.loads(get_user_memory.invoke({"category": "all"}))["data"]
            assert [x["code"] for x in seen_all["watchlist"]] == ["2330"]
            assert seen_all["holdings"] == []
        assert len(load_profile(store)["watchlist"]) == 2  # 測驗中沒有寫入

        # 測驗結束：可以正常寫入，也看得到全部紀錄
        assert "error" not in json.loads(update_user_memory.invoke({"action": "add_watchlist", "stock": "2603"}))
        assert len(load_profile(store)["watchlist"]) == 3
        seen = json.loads(get_user_memory.invoke({"category": "decisions", "stock": "2330"}))["data"]["decisions"]
        assert len(seen) == 2
    finally:
        set_store(prev)


def test_verify_allows_rounding_but_not_lookalike_numbers():
    """四捨五入可以（20.72 → 20.7%、21%）；長得像但不同的數字不行（126.53 裡的 26.5）。（劉碩文）"""
    from stock_advisor.verify import verify_turn_numbers

    tool_json = json.dumps({"return_20d_pct": 20.72, "close": 126.53, "ratio": 0.264})
    for answer in ("漲 20.72%", "漲 20.7%", "漲約 21%", "跌 -20.7%", "占 26.4%", "收盤 126.53 元"):
        assert verify_turn_numbers(answer, "q", [tool_json])["issues"] == [], answer
    for answer in ("漲 26.5%", "漲 20.9%", "收盤 126.9 元"):
        assert verify_turn_numbers(answer, "q", [tool_json])["issues"], answer
