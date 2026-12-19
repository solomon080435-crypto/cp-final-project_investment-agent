import json
import math
from typing import Literal

from langchain_core.tools import tool

from technical_analysis.data import DataError, get_prices, load_stocks, resolve, start_for, stock_name

K = 5
TOL = 0.04
FAIL_BUF = 0.0
HS_TOL = 0.06
MIN_DEPTH = 0.08
HEAD_MIN = 0.03
MIN_GAP = 10
MAX_GAP = 100
BOX_TOL = 0.03
FLAT = 0.02
CANDLE_DAYS = 10
GAP_MIN = 0.01

NAMES = {
    "double_bottom": ("W底", "偏多"),
    "double_top": ("M頭", "偏空"),
    "triple_bottom": ("三重底", "偏多"),
    "triple_top": ("三重頂", "偏空"),
    "head_shoulders_bottom": ("頭肩底", "偏多"),
    "head_shoulders_top": ("頭肩頂", "偏空"),
    "triangle": ("三角收斂", "看突破方向"),
    "box": ("箱型整理", "看突破方向"),
    "engulfing": ("吞噬", "看方向"),
    "gap": ("跳空缺口", "看方向"),
}

Pattern = Literal["double_bottom", "double_top", "triple_bottom", "triple_top", "head_shoulders_bottom",
                  "head_shoulders_top", "triangle", "box", "engulfing", "gap"]


def pivots(p: list[dict], k: int | None = None) -> list[tuple[int, str, float]]:
    k = k or K
    raw = []
    for i in range(k, len(p) - k):
        w = p[i - k:i + k + 1]
        if p[i]["high"] == max(x["high"] for x in w):
            raw.append((i, "H", p[i]["high"]))
        if p[i]["low"] == min(x["low"] for x in w):
            raw.append((i, "L", p[i]["low"]))
    res = []
    for pv in raw:
        if res and res[-1][1] == pv[1]:
            last = res[-1]
            if (pv[1] == "H" and pv[2] >= last[2]) or (pv[1] == "L" and pv[2] <= last[2]):
                res[-1] = pv
        else:
            res.append(pv)
    return res


def _pt(p, role, pv):
    return {"role": role, "date": p[pv[0]]["date"], "price": round(pv[2], 2)}


def _pct(a, b):
    return round((a / b - 1) * 100, 2)


def _ohlc(x):
    return {"date": x["date"], "open": round(x["open"], 2), "high": round(x["high"], 2),
            "low": round(x["low"], 2), "close": round(x["close"], 2)}


def _up(price, meaning):
    return {"direction": "up", "close_above": round(price, 2), "meaning": meaning}


def _down(price, meaning):
    return {"direction": "down", "close_below": round(price, 2), "meaning": meaning}


def _multi(p, pts, bottom):
    ext = pts[0::2]
    mid = pts[1::2]
    xs = [x[2] for x in ext]
    avg = sum(xs) / len(xs)
    span = ext[-1][0] - ext[0][0]
    if not (MIN_GAP * (len(ext) - 1) <= span <= MAX_GAP * (len(ext) - 1)):
        return None
    diff = (max(xs) - min(xs)) / avg
    if diff > TOL:
        return None
    neck = max(x[2] for x in mid) if bottom else min(x[2] for x in mid)
    depth = (neck - avg) / avg if bottom else (avg - neck) / avg
    if depth < MIN_DEPTH:
        return None
    end = ext[-1][0]
    after = p[end + 1:]
    if bottom and any(x["close"] < min(xs) * (1 - FAIL_BUF) for x in after):
        return None
    if not bottom and any(x["close"] > max(xs) * (1 + FAIL_BUF) for x in after):
        return None
    brk = None
    for x in after:
        if (bottom and x["close"] > neck) or (not bottom and x["close"] < neck):
            brk = x["date"]
            break
    target = neck + (neck - avg) if bottom else neck - (avg - neck)
    name = ("W底" if len(ext) == 2 else "三重底") if bottom else ("M頭" if len(ext) == 2 else "三重頂")
    if bottom and not brk:
        trig = [_up(neck, f"站上頸線，{name}成立，偏多"),
                _down(min(xs) * (1 - FAIL_BUF), f"跌破底部，{name}失敗，偏空")]
    elif bottom:
        trig = [_down(neck, f"跌回頸線之下，{name}可能是假突破")]
    elif not brk:
        trig = [_down(neck, f"跌破頸線，{name}成立，偏空"),
                _up(max(xs) * (1 + FAIL_BUF), f"突破頭部，{name}失敗，偏多")]
    else:
        trig = [_up(neck, f"站回頸線之上，{name}可能是假跌破")]
    n = len(ext)
    if bottom:
        roles = ["左底", "頸線高點", "右底"] if n == 2 else ["第一底", "高點", "第二底", "高點", "第三底"]
    else:
        roles = ["左頭", "頸線低點", "右頭"] if n == 2 else ["第一頂", "低點", "第二頂", "低點", "第三頂"]
    word = "低" if bottom else "高"
    return {
        "points": [_pt(p, r, v) for r, v in zip(roles, pts)],
        "neckline": round(neck, 2),
        "breakout_date": brk,
        "target": round(target, 2),
        "triggers": trig,
        "evidence": (f"{n} 個{word}點最大相差 {round(diff * 100, 2)}%（容許 {TOL * 100:.0f}% 內），"
                     f"橫跨 {span} 個交易日，型態深度 {round(depth * 100, 2)}%（至少 {MIN_DEPTH * 100:.0f}%）"),
        "end": end,
    }


def _hs(p, s1, n1, h, n2, s2, top):
    ih, _, xh = h
    x1, x3 = s1[2], s2[2]
    if top and not (xh > x1 * (1 + HEAD_MIN) and xh > x3 * (1 + HEAD_MIN)):
        return None
    if not top and not (xh < x1 * (1 - HEAD_MIN) and xh < x3 * (1 - HEAD_MIN)):
        return None
    diff = abs(x1 - x3) / ((x1 + x3) / 2)
    if diff > HS_TOL:
        return None
    if not (MIN_GAP <= s2[0] - s1[0] <= MAX_GAP * 1.5):
        return None
    slope = (n2[2] - n1[2]) / (n2[0] - n1[0])

    def neck(j):
        return n1[2] + slope * (j - n1[0])

    height = abs(xh - neck(ih))
    if height / xh < MIN_DEPTH:
        return None
    after = range(s2[0] + 1, len(p))
    if top and any(p[j]["high"] > xh for j in after):
        return None
    if not top and any(p[j]["low"] < xh for j in after):
        return None
    brk = None
    for j in after:
        if (top and p[j]["close"] < neck(j)) or (not top and p[j]["close"] > neck(j)):
            brk = p[j]["date"]
            break
    now = neck(len(p) - 1)
    nxt = neck(len(p))
    target = now - height if top else now + height
    name = "頭肩頂" if top else "頭肩底"
    if top and not brk:
        trig = [_down(nxt, f"跌破頸線，{name}成立，偏空"), _up(xh, f"突破頭部，{name}失敗，偏多")]
    elif top:
        trig = [_up(nxt, f"站回頸線之上，{name}可能是假跌破")]
    elif not brk:
        trig = [_up(nxt, f"站上頸線，{name}成立，偏多"), _down(xh, f"跌破頭部，{name}失敗，偏空")]
    else:
        trig = [_down(nxt, f"跌回頸線之下，{name}可能是假突破")]
    roles = ("左肩", "左頸", "頭", "右頸", "右肩")
    return {
        "points": [_pt(p, r, v) for r, v in zip(roles, (s1, n1, h, n2, s2))],
        "neckline": round(now, 2),
        "breakout_date": brk,
        "target": round(target, 2),
        "triggers": trig,
        "evidence": (f"頭部比兩肩{'高' if top else '低'}至少 {HEAD_MIN * 100:.0f}%，兩肩相差 {round(diff * 100, 2)}%"
                     f"（容許 {HS_TOL * 100:.0f}% 內），型態高度 {round(height / xh * 100, 2)}%"),
        "end": s2[0],
    }


def _line(a, b):
    s = (b[2] - a[2]) / (b[0] - a[0])
    return lambda j: a[2] + s * (j - a[0])


def _range(p, pv):
    hs = [x for x in pv if x[1] == "H"][-3:]
    ls = [x for x in pv if x[1] == "L"][-3:]
    if len(hs) < 2 or len(ls) < 2:
        return None
    first = min(hs[0][0], ls[0][0])
    last = max(hs[-1][0], ls[-1][0])
    if last - first < 2 * MIN_GAP:
        return None
    if len(p) - 1 - last > 30:
        return None
    return hs, ls, first, last


def _breakout(p, last, up, lo):
    for j in range(last + 1, len(p)):
        if p[j]["close"] > up(j):
            return p[j]["date"], "向上突破", "偏多"
        if p[j]["close"] < lo(j):
            return p[j]["date"], "向下跌破", "偏空"
    return None, "整理中（尚未突破）", "看突破方向"


def _triangle(p, pv):
    r = _range(p, pv)
    if not r:
        return None
    hs, ls, first, last = r
    up, lo = _line(hs[0], hs[-1]), _line(ls[0], ls[-1])
    ref = p[last]["close"]
    du = (hs[-1][2] - hs[0][2]) / ref
    dl = (ls[-1][2] - ls[0][2]) / ref
    w0, w1 = up(first) - lo(first), up(last) - lo(last)
    if w1 <= 0 or w1 > w0 * 0.7:
        return None
    if du < -FLAT and dl > FLAT:
        kind, base = "對稱三角形", "看突破方向"
    elif abs(du) <= FLAT and dl > FLAT:
        kind, base = "上升三角形", "偏多"
    elif du < -FLAT and abs(dl) <= FLAT:
        kind, base = "下降三角形", "偏空"
    else:
        return None
    brk, status, sig = _breakout(p, last, up, lo)
    n = len(p) - 1
    if not brk:
        trig = [_up(up(n + 1), f"站上{kind}上緣，向上突破，偏多"), _down(lo(n + 1), f"跌破{kind}下緣，向下跌破，偏空")]
    elif sig == "偏多":
        trig = [_down(up(n + 1), f"跌回{kind}上緣之下，可能是假突破")]
    else:
        trig = [_up(lo(n + 1), f"站回{kind}下緣之上，可能是假跌破")]
    return {
        "subtype": kind,
        "triggers": trig,
        "signal": sig if brk else base,
        "status": status,
        "points": [_pt(p, "高點", x) for x in hs] + [_pt(p, "低點", x) for x in ls],
        "upper_line_now": round(up(n), 2),
        "lower_line_now": round(lo(n), 2),
        "breakout_date": brk,
        "evidence": (f"{kind}：上緣變化 {round(du * 100, 2)}%、下緣變化 {round(dl * 100, 2)}%，"
                     f"區間寬度從 {round(w0, 2)} 收斂到 {round(w1, 2)}（縮小 {round((1 - w1 / w0) * 100)}%）"),
        "end": last,
    }


def _box(p, pv):
    r = _range(p, pv)
    if not r:
        return None
    hs, ls, first, last = r
    top = max(x[2] for x in hs)
    bot = min(x[2] for x in ls)
    dh = (top - min(x[2] for x in hs)) / top
    dl = (max(x[2] for x in ls) - bot) / bot
    height = (top - bot) / bot
    if dh > BOX_TOL or dl > BOX_TOL or not (MIN_DEPTH <= height <= 0.25):
        return None
    brk, status, sig = _breakout(p, last, lambda j: top, lambda j: bot)
    if not brk:
        trig = [_up(top, "站上箱頂，向上突破箱型，偏多"), _down(bot, "跌破箱底，向下跌破箱型，偏空")]
    elif sig == "偏多":
        trig = [_down(top, "跌回箱頂之下，可能是假突破")]
    else:
        trig = [_up(bot, "站回箱底之上，可能是假跌破")]
    return {
        "triggers": trig,
        "signal": sig,
        "status": status,
        "points": [_pt(p, "箱頂", x) for x in hs] + [_pt(p, "箱底", x) for x in ls],
        "box_top": round(top, 2),
        "box_bottom": round(bot, 2),
        "breakout_date": brk,
        "evidence": (f"{len(hs)} 個高點最大相差 {round(dh * 100, 2)}%、{len(ls)} 個低點最大相差 {round(dl * 100, 2)}%（各容許 {BOX_TOL * 100:.0f}% 內），"
                     f"箱子高度 {round(height * 100, 2)}%，整理 {last - first} 個交易日"),
        "end": last,
    }


def _engulfing(p):
    for i in range(len(p) - 1, max(5, len(p) - CANDLE_DAYS) - 1, -1):
        a, b = p[i - 1], p[i]
        ba, bb = abs(a["close"] - a["open"]), abs(b["close"] - b["open"])
        if bb <= ba or ba == 0:
            continue
        bull = a["close"] < a["open"] and b["close"] > b["open"] and b["open"] <= a["close"] and b["close"] >= a["open"]
        bear = a["close"] > a["open"] and b["close"] < b["open"] and b["open"] >= a["close"] and b["close"] <= a["open"]
        if bull and p[i - 1]["close"] < p[i - 5]["close"]:
            kind, sig = "多頭吞噬", "偏多"
        elif bear and p[i - 1]["close"] > p[i - 5]["close"]:
            kind, sig = "空頭吞噬", "偏空"
        else:
            continue
        if sig == "偏多":
            trig = [_up(b["close"], "收盤高於吞噬當天，多頭吞噬得到確認"), _down(min(a["low"], b["low"]), "跌破吞噬低點，訊號失敗")]
        else:
            trig = [_down(b["close"], "收盤低於吞噬當天，空頭吞噬得到確認"), _up(max(a["high"], b["high"]), "突破吞噬高點，訊號失敗")]
        return {
            "subtype": kind,
            "triggers": trig,
            "signal": sig,
            "status": f"{len(p) - 1 - i} 個交易日前出現",
            "points": [{"role": "前一天", **_ohlc(a)}, {"role": "吞噬當天", **_ohlc(b)}],
            "breakout_date": b["date"],
            "evidence": (f"{kind}：當天實體 {round(bb, 2)} 元完全包住前一天實體 {round(ba, 2)} 元，"
                         f"出現在{'下跌' if sig == '偏多' else '上漲'}之後（前 5 天變化 {_pct(p[i - 1]['close'], p[i - 5]['close'])}%）"),
            "end": i,
        }
    return None


def _gap(p, lookback):
    start = max(1, len(p) - lookback)
    for i in range(len(p) - 1, start - 1, -1):
        a, b = p[i - 1], p[i]
        if b["low"] > a["high"] * (1 + GAP_MIN):
            kind, sig, lo, hi = "向上跳空缺口", "偏多", a["high"], b["low"]
            filled = next((x["date"] for x in p[i + 1:] if x["low"] <= lo), None)
        elif b["high"] < a["low"] * (1 - GAP_MIN):
            kind, sig, lo, hi = "向下跳空缺口", "偏空", b["high"], a["low"]
            filled = next((x["date"] for x in p[i + 1:] if x["high"] >= hi), None)
        else:
            continue
        if filled:
            continue
        if sig == "偏多":
            trig = [_down(lo, "跌回缺口下緣，缺口被回補，上漲力道減弱")]
        else:
            trig = [_up(hi, "漲回缺口上緣，缺口被回補，下跌力道減弱")]
        close_chg = _pct(b["close"], a["close"])
        possible_ex_div = sig == "偏空" and abs(close_chg) > 10.5
        warn = (
            f"⚠ 跳空當天收盤單日變動 {close_chg:+}%（超過台股 ±10% 漲跌幅限制），極可能為除權息或減資造成的假向下跳空，請勿直接當成賣壓！"
            if possible_ex_div
            else "注意：除權息日也會造成向下跳空，需自行確認。"
        )
        return {
            "subtype": kind,
            "triggers": trig,
            "signal": sig,
            "status": "疑似除權息調整缺口（尚未回補）" if possible_ex_div else "缺口尚未回補",
            "possible_ex_dividend": possible_ex_div,
            "points": [{"role": "缺口前一天", **_ohlc(a)}, {"role": "跳空當天", **_ohlc(b)}],
            "gap_bottom": round(lo, 2),
            "gap_top": round(hi, 2),
            "gap_size": round(hi - lo, 2),
            "gap_size_pct": _pct(hi, lo),
            "gap_range": [round(lo, 2), round(hi, 2)],
            "breakout_date": b["date"],
            "evidence": (f"{kind}：{round(lo, 2)}～{round(hi, 2)} 元之間沒有任何成交（缺口 {round(hi - lo, 2)} 元、{_pct(hi, lo)}%；"
                         f"{'前一天最低價' if sig == '偏空' else '前一天最高價'}與{'跳空當天最高價' if sig == '偏空' else '跳空當天最低價'}之間），"
                         f"之後股價還沒回到這個區間。{warn}"),
            "end": i,
        }
    return None


def find_patterns(p: list[dict], lookback: int = 120, want: list[str] | None = None) -> list[dict]:
    want = want or list(NAMES)
    start = max(0, len(p) - lookback)
    pv = [x for x in pivots(p) if x[0] >= start]
    best = {}
    for i in range(len(pv)):
        a = pv[i:i + 3]
        if len(a) == 3:
            key = "double_bottom" if a[0][1] == "L" else "double_top"
            if key in want:
                r = _multi(p, a, a[0][1] == "L")
                if r:
                    best[key] = r
        b = pv[i:i + 5]
        if len(b) == 5:
            bottom = b[0][1] == "L"
            key = "triple_bottom" if bottom else "triple_top"
            if key in want:
                r = _multi(p, b, bottom)
                if r:
                    best[key] = r
            key = "head_shoulders_bottom" if bottom else "head_shoulders_top"
            if key in want:
                r = _hs(p, *b, not bottom)
                if r:
                    best[key] = r
    for t, d in (("triple_bottom", "double_bottom"), ("triple_top", "double_top")):
        if t in best and d in best and best[d]["end"] == best[t]["end"]:
            del best[d]
    if "triangle" in want:
        r = _triangle(p, pv)
        if r:
            best["triangle"] = r
    if "box" in want and "triangle" not in best:
        r = _box(p, pv)
        if r:
            best["box"] = r
    if "engulfing" in want:
        r = _engulfing(p)
        if r:
            best["engulfing"] = r
    if "gap" in want:
        r = _gap(p, lookback)
        if r:
            best["gap"] = r

    res = []
    last = p[-1]["close"]
    pos_by_date = {x["date"]: idx for idx, x in enumerate(p)}
    for k, r in best.items():
        for t in r.get("triggers", []):
            t["pattern"] = NAMES[k][0] if "subtype" not in r else r["subtype"]
        name, sig = NAMES[k]
        r["pattern"] = k
        r["pattern_name"] = name
        r.setdefault("signal", sig)
        if "status" not in r:
            r["status"] = "已突破頸線（型態確認）" if r["breakout_date"] else "形成中（尚未突破頸線）"
        r["last_close"] = round(last, 2)
        if "neckline" in r:
            r["to_neckline_pct"] = _pct(last, r["neckline"])
        brk_date = r.get("breakout_date")
        if brk_date and brk_date in pos_by_date:
            bi = pos_by_date[brk_date]
            if bi >= 5:
                avg_v5 = sum(x["volume"] for x in p[bi - 5:bi]) / 5
                if avg_v5 > 0:
                    vr = round(p[bi]["volume"] / avg_v5, 2)
                    r["breakout_volume_ratio"] = vr
                    r["volume_confirmed"] = vr >= 1.5
        r["days_since_end"] = len(p) - 1 - r.pop("end")
        res.append(r)
    return res


LIMIT = 0.10


def min_days(price: float, last: float) -> int:
    d = price / last
    if d >= 1:
        return max(1, math.ceil(math.log(d) / math.log(1 + LIMIT) - 1e-9))
    return max(1, math.ceil(math.log(d) / math.log(1 - LIMIT) - 1e-9))


def _when(x):
    n = x["min_days"]
    if n == 1:
        return "下一個交易日就可能達到"
    return f"超過單日 10% 漲跌幅限制，至少需要 {n} 個交易日"


def scenarios(found: list[dict], last: float) -> dict:
    ups, downs = {}, {}
    for r in found:
        for t in r.get("triggers", []):
            if t["direction"] == "up" and t["close_above"] > last:
                ups.setdefault(t["close_above"], []).append(t["meaning"])
            if t["direction"] == "down" and t["close_below"] < last:
                downs.setdefault(t["close_below"], []).append(t["meaning"])
    up = [{"close_above": k, "meaning": v, "distance_pct": _pct(k, last), "min_days": min_days(k, last)}
          for k, v in sorted(ups.items())]
    down = [{"close_below": k, "meaning": v, "distance_pct": _pct(k, last), "min_days": min_days(k, last)}
            for k, v in sorted(downs.items(), reverse=True)]
    lines = [f"目前收盤 {round(last, 2)} 元。"]
    for x in up[:2]:
        lines.append(f"收盤站上 {x['close_above']} 元（距今 {x['distance_pct']:+}%，{_when(x)}）："
                     + "；".join(x["meaning"]) + "。")
    for x in down[:2]:
        lines.append(f"收盤跌破 {x['close_below']} 元（距今 {x['distance_pct']:+}%，{_when(x)}）："
                     + "；".join(x["meaning"]) + "。")
    if up and down:
        lines.append(f"在 {down[0]['close_below']}～{up[0]['close_above']} 元之間：型態都還沒確認，方向未明。")
    return {"up": up, "down": down, "summary": "".join(lines)}


@tool(parse_docstring=True)
def detect_pattern(codes: list[str], patterns: list[Pattern] | None = None, lookback_days: int = 120) -> str:
    """Find chart patterns in Taiwan listed stocks: reversal patterns (W bottom, M top, triple bottom/top,
    head-and-shoulders bottom/top), consolidation patterns (triangle, box) and candlestick signals (engulfing, gap).
    Use it when the user asks which stocks show a chart pattern, whether a stock is forming a pattern, or wants
    to scan the 0050 stocks. A pattern only counts once the closing price breaks a key level, so for each stock
    explain the scenarios: above which closing price the outlook turns bullish and below which it turns bearish,
    and which pattern each level belongs to. Cite the dates and prices in the evidence. These are technical
    signals, not buy or sell advice.

    Args:
        codes: Stock codes or names such as ["2330", "聯發科"]. Use ["0050"] to scan all 50 stocks of the 0050 list.
        patterns: Which patterns to look for; leave empty to look for all of them.
        lookback_days: How many recent trading days to search, 40 to 500. 120 is about half a year.
    """
    lookback_days = max(40, min(500, lookback_days))
    scan = "0050" in codes
    if scan:
        codes = [s["code"] for s in load_stocks()]
    want = list(patterns) if patterns else list(NAMES)
    out = []
    errs = []
    as_of = ""
    for c in codes:
        try:
            c = resolve(c)
            p = get_prices(c, start=start_for(lookback_days), refresh=not scan)
        except DataError as e:
            errs.append({"code": c, "error": str(e)})
            continue
        if len(p) < 40:
            errs.append({"code": c, "error": f"{c} 只有 {len(p)} 天資料，太少無法判斷型態。"})
            continue
        as_of = max(as_of, p[-1]["date"])
        found = find_patterns(p, lookback_days, want)
        if not found:
            continue
        found.sort(key=lambda r: (r["breakout_date"] is None, r["days_since_end"]))
        out.append({"code": c, "name": stock_name(c), "last_close": round(p[-1]["close"], 2),
                    "scenarios": scenarios(found, p[-1]["close"]), "patterns": found})
    total = sum(len(x["patterns"]) for x in out)
    note = (f"在 {len(codes)} 檔股票、最近 {lookback_days} 個交易日中，{len(out)} 檔共找到 {total} 個型態。"
            f"型態要等收盤價突破關鍵價位才算成立，回答時請以 scenarios 說明：收盤站上哪個價格偏多、跌破哪個價格偏空。"
            f"台股單日漲跌幅限制為 10%，distance_pct 是目前價格到該價位的距離，不是單日漲跌；min_days 大於 1 的價位不能說成明天會到。"
            f"轉折點需要前後各 {K} 天的資料才能確認，所以最近 {K} 天內的新轉折還看不到；"
            f"K 線型態只看最近 {CANDLE_DAYS} 個交易日。")
    if scan:
        note += "掃描模式使用已存的資料，沒有重新抓今天的股價。"
    if scan:
        out = [{"code": x["code"], "name": x["name"], "last_close": x["last_close"],
                "patterns": [{"pattern_name": r["pattern_name"], "subtype": r.get("subtype", ""),
                              "status": r["status"], "signal": r["signal"]} for r in x["patterns"]],
                "scenarios": x["scenarios"]["summary"]} for x in out]
        note += "掃描模式只列出摘要；要看某檔股票的轉折點和判斷依據，請用該股票代號再查一次。"
    res = {"tool": "detect_pattern", "as_of": as_of, "results": out, "note": note}
    if errs:
        res["errors"] = errs
    return json.dumps(res, ensure_ascii=False)
