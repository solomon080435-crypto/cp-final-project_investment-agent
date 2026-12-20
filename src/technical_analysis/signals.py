"""只用價格算的教科書訊號（動能、反轉、均線、RSI、KD、MACD、布林、乖離），每個都給「偏多／偏空／不判斷」。

規則都是教科書上的標準寫法，事先固定，沒有用測驗結果調整（劉碩文，2026-12-20）：

| 訊號 | 偏多 | 偏空 |
|---|---|---|
| mom_12_1   12-1 個月動能（學術上最常見的動能因子） | 252 天前到 21 天前漲 | 跌 |
| mom_60     60 日動能 | 近 60 日漲 | 跌 |
| mom_20     20 日動能 | 近 20 日漲 | 跌 |
| rev_5      5 日短期反轉 | 近 5 日跌 | 漲 |
| ma_trend   站上季線 | 收盤 > MA60 | 收盤 < MA60 |
| ma_cross   均線排列 | MA20 > MA60 | MA20 < MA60 |
| rsi_rev    RSI 超買超賣（反轉） | RSI14 ≤ 30 | RSI14 ≥ 70 |
| kd_rev     KD 超買超賣（反轉） | K ≤ 20 | K ≥ 80 |
| macd       MACD 多空 | DIF > DEA | DIF < DEA |
| boll_rev   布林通道（反轉） | 收盤 < 下軌 | 收盤 > 上軌 |
| bias_rev   20 日乖離（反轉，風險審核也用 ±8%） | 乖離 ≤ -8% | 乖離 ≥ +8% |

全部只用傳進來的價格（測驗模式下 get_prices 已經截到截止日），不會看到之後的資料。
"""

import json

from langchain_core.tools import tool

from technical_analysis.data import DataError, get_prices, resolve, stock_name
from technical_analysis.indicators import bollinger, kd, ma, macd, rsi

UP, DOWN, NONE = "偏多", "偏空", ""

DESCRIPTIONS = {
    "mom_12_1": "12-1 個月動能（252 天前到 21 天前的漲跌）",
    "mom_60": "60 日動能",
    "mom_20": "20 日動能",
    "rev_5": "5 日短期反轉（漲多猜跌、跌多猜漲）",
    "ma_trend": "收盤在季線（MA60）之上或之下",
    "ma_cross": "月線（MA20）在季線之上或之下",
    "rsi_rev": "RSI14 超買（≥70）猜跌、超賣（≤30）猜漲",
    "kd_rev": "K 值 ≥80 猜跌、≤20 猜漲",
    "macd": "MACD 的 DIF 在 DEA 之上或之下",
    "boll_rev": "收盤突破布林上軌猜跌、跌破下軌猜漲",
    "bias_rev": "20 日乖離 ≥ +8% 猜跌、≤ -8% 猜漲",
}


def _sign(x: float | None, up_if_positive: bool = True) -> str:
    if x is None or x == 0:
        return NONE
    return (UP if x > 0 else DOWN) if up_if_positive else (DOWN if x > 0 else UP)


def _ret(closes: list[float], back: int, skip: int = 0) -> float | None:
    if len(closes) <= back:
        return None
    return (closes[-1 - skip] / closes[-1 - back] - 1) * 100


def compute_signals(p: list[dict]) -> dict:
    """p：依日期排好的價格（最後一筆就是「今天」）。回傳 {訊號: {"direction": 偏多/偏空/"", "value": 數值}}。"""
    closes = [x["close"] for x in p]
    out: dict[str, dict] = {}

    def put(name, direction, value):
        out[name] = {"direction": direction, "value": None if value is None else round(value, 2)}

    m12 = _ret(closes, 252, skip=21)
    put("mom_12_1", _sign(m12), m12)
    m60, m20, r5 = _ret(closes, 60), _ret(closes, 20), _ret(closes, 5)
    put("mom_60", _sign(m60), m60)
    put("mom_20", _sign(m20), m20)
    put("rev_5", _sign(r5, up_if_positive=False), r5)

    ma20, ma60 = ma(closes, 20)[-1], ma(closes, 60)[-1]
    put("ma_trend", NONE if ma60 is None else _sign(closes[-1] - ma60), None if ma60 is None else (closes[-1] / ma60 - 1) * 100)
    put("ma_cross", NONE if ma20 is None or ma60 is None else _sign(ma20 - ma60),
        None if ma20 is None or ma60 is None else (ma20 / ma60 - 1) * 100)

    r = rsi(closes)[-1]
    put("rsi_rev", NONE if r is None else (DOWN if r >= 70 else UP if r <= 30 else NONE), r)
    k = kd(p)[0][-1] if p else None
    put("kd_rev", NONE if k is None else (DOWN if k >= 80 else UP if k <= 20 else NONE), k)
    dif, dea, _ = macd(closes)
    d1, d2 = (dif[-1], dea[-1]) if closes else (None, None)
    put("macd", NONE if d1 is None or d2 is None else _sign(d1 - d2), None if d1 is None or d2 is None else d1 - d2)
    mid, up, lo = bollinger(closes)
    if up and up[-1] is not None:
        c = closes[-1]
        put("boll_rev", DOWN if c > up[-1] else UP if c < lo[-1] else NONE, (c - mid[-1]) / (up[-1] - mid[-1]) if up[-1] != mid[-1] else 0)
    else:
        put("boll_rev", NONE, None)
    bias = None if ma20 is None else (closes[-1] / ma20 - 1) * 100
    put("bias_rev", NONE if bias is None else (DOWN if bias >= 8 else UP if bias <= -8 else NONE), bias)
    return out


@tool(parse_docstring=True)
def price_signals(code: str) -> str:
    """Textbook price-only signals for one Taiwan-listed stock as of the latest available day (in quiz mode,
    the cutoff day): 12-1 month momentum, 60/20-day momentum, 5-day reversal, moving-average trend, RSI, KD,
    MACD and Bollinger/bias mean reversion, each with a bullish/bearish/neutral reading and its value.
    Use it when the user asks about momentum, trend, overbought/oversold, or for extra technical evidence.
    Each signal's historical hit rate is weak (about a coin flip in our 2026 evaluation); say so when citing it.

    Args:
        code: Stock code or name, e.g. "2330" or "台積電".
    """
    try:
        c = resolve(code)
        p = get_prices(c, refresh=False, log=lambda s: None)
    except DataError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    sig = compute_signals(p)
    return json.dumps({
        "tool": "price_signals", "code": c, "name": stock_name(c), "as_of": p[-1]["date"],
        "signals": {k: {**v, "meaning": DESCRIPTIONS[k]} for k, v in sig.items()},
        "note": "偏多／偏空是教科書規則的讀法，不是預測；這些訊號在本專案 2026 年的測驗中單獨使用都接近擲硬幣。",
    }, ensure_ascii=False)
