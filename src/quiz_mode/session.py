"""開啟／關閉測驗模式：一次設定三個套件的時間截止，結束後一定還原。"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta, timezone

from news_research import freshness
from news_research.freshness import TimeWindow, parse_quiz_range
from stock_screener import data as screener_data
from technical_analysis import data as pattern_data

TAIWAN = timezone(timedelta(hours=8))  # 專案的標準時間

# show_chart 已透過 STOCKAGENT_PRICE_CUTOFF 環境變數支援測驗模式截止日（李硯諶）。
# update_user_memory 不能用：測驗是假設的情境，不能把假的決定寫進使用者真正的長期記憶。
# （memory.py 在測驗模式也會拒絕寫入，並且只讀得到截止日以前的決策紀錄。）
# run_quiz 不能用：測驗裡不能再開測驗。
QUIZ_EXCLUDED_TOOLS: set[str] = {"update_user_memory", "run_quiz"}


def parse_range(text: str) -> TimeWindow:
    """"20260917~20260929" → 台灣時間 9/17 00:00 到 9/29 23:59:59 的期間（沿用新聞套件的解析）。"""
    return parse_quiz_range(text)


def cutoff_day(window: TimeWindow) -> str:
    """期間最後一天（台灣日期），也就是股價的截止日。"""
    return window.end.astimezone(TAIWAN).date().isoformat()


@contextmanager
def activate(window: TimeWindow) -> Iterator[str]:
    """with activate(window): 裡面呼叫的所有工具都只看得到 window 結束以前的資料。"""
    day = cutoff_day(window)
    previous = (
        freshness.set_window_override(window),
        pattern_data.set_price_cutoff(day),
        screener_data.set_price_cutoff(day),
    )
    try:
        yield day
    finally:
        freshness.set_window_override(previous[0])
        pattern_data.set_price_cutoff(previous[1])
        screener_data.set_price_cutoff(previous[2])
