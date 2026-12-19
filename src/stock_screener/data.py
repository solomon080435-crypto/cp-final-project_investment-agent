"""讀取股價資料的共用模組（參考版）。

組裡如果已經有 data.py，就用你們自己的，再把下面的 load_stocks_all() 加進去（只有新增，原本的函式沒有改）。

資料格式依照專題規範：
    data/stocks.json         [{"code": "2330", "name": "台積電"}, ...]（0050 的 50 檔）
    data/stocks_all.json     [{"code": "2330", "name": "台積電", "market": "TW", "group": "0050"}, ...]（全部 251 檔）
    data/prices/<代號>.json  [{"date": "YYYY-MM-DD", "open": ..., "high": ..., "low": ..., "close": ...,
                               "volume": 股數}, ...]
"""

import json
from pathlib import Path

import pandas as pd

# 專案根目錄是這個檔案往上兩層（stock_advisor/src/stock_screener/data.py → stock_advisor/），
# 所以不管在哪個資料夾執行，都找得到 data/。
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
COLUMNS = ["date", "open", "high", "low", "close", "volume"]

# 合併時新增（2026-12-13）：價格截止日（台灣日期）。測驗模式（src/quiz_mode/）設定後，只讀得到這天以前的資料。
# 美股的日期是美國當地日期，美國收盤是台灣隔天清晨，所以美股截止日要早一天，避免看到「台灣這天結束時還不知道」的收盤價。
_CUTOFF: str | None = None


def set_price_cutoff(day: str | None) -> str | None:
    """day="YYYY-MM-DD"（台灣日期）或 None。回傳原本的設定。"""
    global _CUTOFF
    previous, _CUTOFF = _CUTOFF, day
    return previous


def price_cutoff(code: str = "") -> str | None:
    """這檔股票的截止日：台股＝設定的那天；美股（代號是英文）＝前一天。"""
    if _CUTOFF is None or not code or code[0].isdigit():
        return _CUTOFF
    return (pd.Timestamp(_CUTOFF) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def load_stocks() -> list[dict]:
    """0050 成分股清單，每一筆是 {"code": "2330", "name": "台積電"}。"""
    return json.loads((DATA_DIR / "stocks.json").read_text(encoding="utf-8"))


def load_stocks_all() -> list[dict]:
    """全部股票清單，每一筆是 {"code", "name", "market", "group"}。

    market 是 "TW"（台股，新台幣）或 "US"（美股，美元）；group 是 "0050"、"0051" 或 "SP100"。
    沒有 stocks_all.json 時，就用 stocks.json（0050 的 50 檔）。
    """
    path = DATA_DIR / "stocks_all.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return [{**stock, "market": "TW", "group": "0050"} for stock in load_stocks()]


def load_prices(code: str) -> list[dict]:
    """一檔股票的每日價格（list[dict]），日期由舊到新。找不到檔案時丟 FileNotFoundError。"""
    rows = json.loads((DATA_DIR / "prices" / f"{code}.json").read_text(encoding="utf-8"))
    cutoff = price_cutoff(code)
    return [row for row in rows if row["date"] <= cutoff] if cutoff else rows


def load_df(code: str) -> pd.DataFrame:
    """一檔股票的每日價格（DataFrame），欄位 date、open、high、low、close、volume，日期由舊到新。"""
    df = pd.DataFrame(load_prices(code), columns=COLUMNS)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)
