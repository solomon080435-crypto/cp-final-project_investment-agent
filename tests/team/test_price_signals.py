"""教科書價格訊號（technical_analysis/signals.py）的離線測試。"""

import json

from technical_analysis.signals import compute_signals


def _prices(closes):
    return [{"date": f"2025-{1 + i // 28:02d}-{1 + i % 28:02d}", "open": c, "high": c * 1.01, "low": c * 0.99,
             "close": c, "volume": 1000} for i, c in enumerate(closes)]


def test_steady_rise_reads_bullish_trend_and_overbought():
    sig = compute_signals(_prices([100 + i for i in range(300)]))
    for name in ("mom_12_1", "mom_60", "mom_20", "ma_trend", "ma_cross"):
        assert sig[name]["direction"] == "偏多", name
    assert sig["rev_5"]["direction"] == "偏空"      # 漲多猜跌
    assert sig["rsi_rev"]["direction"] == "偏空"    # 一路漲 → RSI 超買


def test_short_history_gives_no_reading_instead_of_crashing():
    sig = compute_signals(_prices([100, 101, 99, 100]))
    assert sig["mom_12_1"]["direction"] == "" and sig["ma_trend"]["direction"] == ""


def test_signal_tool_is_off_by_default(monkeypatch):
    import asyncio

    import stock_advisor.agent as team_agent

    async def fake_pattern_tools():
        return []

    monkeypatch.setattr(team_agent, "load_pattern_tools", fake_pattern_tools)
    monkeypatch.delenv("ENABLE_PRICE_SIGNALS", raising=False)
    assert "price_signals" not in [t.name for t in asyncio.run(team_agent.load_tools())]
    monkeypatch.setenv("ENABLE_PRICE_SIGNALS", "on")
    assert "price_signals" in [t.name for t in asyncio.run(team_agent.load_tools())]


def test_signal_tool_respects_quiz_cutoff():
    from technical_analysis import data as D
    from technical_analysis.signals import price_signals

    D.set_price_cutoff("2026-07-03")
    try:
        out = json.loads(price_signals.invoke({"code": "2330"}))
    finally:
        D.set_price_cutoff(None)
    assert out["as_of"] <= "2026-07-03"
