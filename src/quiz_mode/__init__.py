"""測驗模式（回測）：讓整合 Agent「回到過去的某一天」，只看得到那天以前的新聞和股價，測它能不能預測之後的走勢。

這個套件不屬於任何一位組員；它只呼叫各套件提供的「時間截止」擴充點：
    news_research.freshness.set_window_override()   新聞只用這段期間發布的
    technical_analysis.data.set_price_cutoff()                  Kamai 的工具只看到截止日以前的股價
    stock_screener.data.set_price_cutoff()              screen_stock 只看到截止日以前的股價（美股早一天）

    uv run stock-advisor --quiz 20260917~20260929 "問題"
"""

from quiz_mode.session import QUIZ_EXCLUDED_TOOLS, activate, cutoff_day, parse_range

__all__ = ["QUIZ_EXCLUDED_TOOLS", "activate", "cutoff_day", "parse_range"]
