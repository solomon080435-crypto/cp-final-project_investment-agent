import json
from typing import Literal

from langchain_core.tools import tool

from technical_analysis.backtest import HORIZONS, SPLIT, collect, load_cache, stats
from technical_analysis.backtest import all_codes
from technical_analysis.data import DataError, price_cutoff, resolve, stock_name
from technical_analysis.tools_pattern import NAMES, Pattern

MIN_N = 30


def _verdict(tr, te, h):
    if tr.get("n", 0) + te.get("n", 0) < MIN_N:
        return f"樣本只有 {tr.get('n', 0) + te.get('n', 0)} 次，太少，無法判斷準不準。"
    if tr.get("n", 0) < 10 or te.get("n", 0) < 10:
        return "其中一段期間的樣本太少，只能參考整體數字。"
    a, b = tr["edge"], te["edge"]
    if a > 1 and b > 1:
        return f"訓練期和驗證期都比基準多出 1% 以上（{a:+}%、{b:+}%），在這段歷史中表現相對穩定。"
    if a < -1 and b < -1:
        return f"兩段期間都輸給基準（{a:+}%、{b:+}%），歷史上這個訊號反而不如隨便挑一天。"
    if (a > 0) != (b > 0):
        return f"兩段期間的結果方向相反（{a:+}%、{b:+}%），表現不穩定，很可能只是運氣。"
    return f"兩段期間都只比基準差一點點（{a:+}%、{b:+}%），看不出明顯的預測能力。"


@tool(parse_docstring=True)
def backtest_pattern(pattern: Pattern, code: str | None = None, horizon: Literal[5, 10, 20] = 20) -> str:
    """Check how reliable a chart pattern has been in the past (backtest on 2024 to now): after the pattern was
    confirmed, how often did the price move the expected way within the horizon, and by how much compared with
    the average day (the baseline). Use it when the user asks whether a pattern or a signal you gave is accurate,
    reliable, or worked before. Report the verdict, the sample size and the excess return (edge), and say that
    past results do not guarantee the future.

    Args:
        pattern: The pattern to check, such as "double_bottom".
        code: A stock code or name to check only that stock; leave empty to use all 50 stocks of the 0050 list.
        horizon: How many trading days after the signal to measure: 5, 10 or 20.
    """
    try:
        if code:
            code = resolve(code)
            ev, base = collect([code])
            scope = f"{code} {stock_name(code)}"
        elif price_cutoff():  # 測驗模式：快取用到截止日之後的資料，改成只用截止日前的資料重算（約 10～30 秒）
            codes = all_codes()
            ev, base = collect(codes)
            scope = f"0050 成分股 {len(codes)} 檔（只用 {price_cutoff()} 以前的資料）"
        else:
            c = load_cache()
            ev, base = c["events"], c["base"]
            scope = f"0050 成分股 {len(c['codes'])} 檔"
    except DataError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    ev = [e for e in ev if e["pattern"] == pattern]
    rows = []
    for name in sorted({e["name"] for e in ev}):
        sub = [e for e in ev if e["name"] == name]
        tr = stats([e for e in sub if e["date"] < SPLIT], base, horizon)
        te = stats([e for e in sub if e["date"] >= SPLIT], base, horizon)
        rows.append({"pattern": name, "train": tr, "test": te, "all": stats(sub, base, horizon),
                     "verdict": _verdict(tr, te, horizon)})
    recent = [{"code": e["code"], "date": e["date"], "name": e["name"],
               f"return_{horizon}d": None if e[horizon] is None else round(e[horizon], 2)}
              for e in sorted(ev, key=lambda e: e["date"])[-5:]]
    res = {"tool": "backtest_pattern", "scope": scope, "horizon_days": horizon,
           "baseline_pct": round(base.get(horizon, 0), 2), "split": SPLIT, "results": rows, "recent_events": recent,
           "note": (f"n=次數，win=往預測方向走的比例，avg={horizon} 天後的平均報酬（偏空型態以下跌為正），"
                    f"edge=比基準（隨便挑一天）多出的報酬。訓練期是 {SPLIT} 之前，驗證期是之後；"
                    f"兩期方向一致才算穩定。歷史表現不代表未來，這不是投資建議。")}
    if not rows:
        res["note"] = f"在{scope}的歷史資料中，沒有找到 {NAMES[pattern][0]} 確認的紀錄。"
    return json.dumps(res, ensure_ascii=False)
