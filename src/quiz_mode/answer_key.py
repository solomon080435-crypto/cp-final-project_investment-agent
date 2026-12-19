"""對答案：測驗結束後（截止日已解除），查 Agent 提到的股票在截止日之後實際怎麼走。"""

from stock_screener import data as screener_data
from technical_analysis import data as pattern_data

HORIZONS = (1, 5, 20)  # 截止日後第幾個交易日
CODE_ARGS = ("stock", "code", "codes")  # 各工具放股票的參數名稱
SCOPE_NAMES = {"0050", "0051", "TW", "US", "ALL", "SP100", "台股", "美股", "全部"}


def codes_from_tool_calls(calls: list[dict]) -> list[str]:
    """從工具呼叫的參數找出單一股票（範圍名稱如 "0050" 不算），轉成代號。"""
    found: list[str] = []
    for call in calls:
        for key in CODE_ARGS:
            value = call.get("args", {}).get(key)
            for item in value if isinstance(value, list) else [value]:
                if not item or str(item).upper() in SCOPE_NAMES:
                    continue
                text = str(item).strip()
                if text.isascii() and text.isalpha():  # 美股代號
                    found.append(text.upper())
                    continue
                try:
                    found.append(pattern_data.resolve(text))
                except pattern_data.DataError:
                    continue
    return list(dict.fromkeys(found))


def _prices(code: str) -> list[dict]:
    try:
        return screener_data.load_prices(code)
    except FileNotFoundError:
        return pattern_data.get_prices(code, log=lambda s: None)


def actual_moves(code: str, cutoff: str) -> dict:
    """截止日（或之前最後一個交易日）的收盤價，以及之後第 1、5、20 個交易日的漲跌幅。"""
    rows = _prices(code)
    before = [r for r in rows if r["date"] <= cutoff]
    after = [r for r in rows if r["date"] > cutoff]
    if not before:
        return {"code": code, "error": "截止日以前沒有資料"}
    base = before[-1]
    result = {"code": code, "base_date": base["date"], "base_close": base["close"], "moves": []}
    for n in HORIZONS:
        if len(after) >= n:
            row = after[n - 1]
            result["moves"].append({"days": n, "date": row["date"], "close": row["close"],
                                    "change_pct": round((row["close"] / base["close"] - 1) * 100, 2)})
    return result


def describe(move: dict) -> str:
    if "error" in move:
        return f"  {move['code']}：{move['error']}"
    head = f"  {move['code']}：{move['base_date']} 收盤 {move['base_close']}"
    if not move["moves"]:
        return head + "，之後還沒有資料。"
    parts = [f"{m['days']} 個交易日後（{m['date']}）{m['close']}（{m['change_pct']:+.2f}%）" for m in move["moves"]]
    return head + " → " + "；".join(parts)
