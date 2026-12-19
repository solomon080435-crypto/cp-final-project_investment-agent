import calendar
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent.parent / "data"
PRICES = DATA / "prices"
META = DATA / "meta.json"
URL = "https://www.twse.com.tw/exchangeReport/STOCK_DAY"
LIST_URL = "https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL"
LISTED = DATA / "listed.json"
START = "2024-01"
EARLIEST = "2010-01"
WAIT = 3


class DataError(Exception):
    pass


# 合併時新增（2026-12-13）：
# 1. 時間一律用台灣時間（UTC+8），不看電腦的時區設定（證交所 14:30 收盤後才有當天資料）。
# 2. 價格截止日：測驗模式（src/quiz_mode/）設定後，get_prices() 只回傳這天以前的資料，start_for() 也從這天往回算。
TW_OFFSET = 8 * 3600
_CUTOFF: str | None = os.getenv("STOCKAGENT_PRICE_CUTOFF", "").strip() or None


def _tw(t: float | None = None) -> time.struct_time:
    """台灣時間的 struct_time（不管電腦設在哪個時區）。"""
    return time.gmtime((time.time() if t is None else t) + TW_OFFSET)


def tw_date() -> str:
    """今天的台灣日期，YYYY-MM-DD。"""
    return time.strftime("%Y-%m-%d", _tw())


def set_price_cutoff(day: str | None) -> str | None:
    """day="YYYY-MM-DD"：之後 get_prices() 只回傳這天（含）以前的資料；None 取消。回傳原本的設定。"""
    global _CUTOFF
    previous, _CUTOFF = _CUTOFF, day
    return previous


def price_cutoff() -> str | None:
    return _CUTOFF


def _read(path, default):
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def _num(s):
    s = s.replace(",", "").strip()
    if s in ("", "--"):
        return None
    return float(s)


def _date(s):
    y, m, d = s.split("/")
    return f"{int(y) + 1911}-{m}-{d}"


def _clean(row):
    o, h, l, c = _num(row[3]), _num(row[4]), _num(row[5]), _num(row[6])
    v = _num(row[1])
    if None in (o, h, l, c, v):
        return None
    return {"date": _date(row[0]), "open": o, "high": h, "low": l, "close": c, "volume": int(v)}


def _this_month():
    return time.strftime("%Y-%m", _tw())


def _today():
    t = _tw()
    half = "pm" if (t.tm_hour, t.tm_min) >= (14, 30) else "am"
    return time.strftime("%Y-%m-%d", t) + " " + half


def _prev_month():
    t = _tw()
    y, m = t.tm_year, t.tm_mon - 1
    if m == 0:
        y, m = y - 1, 12
    return f"{y}-{m:02d}"


def start_for(days: int) -> str:
    now = time.time()
    if _CUTOFF:  # 測驗模式：從截止日往回算
        now = calendar.timegm(time.strptime(_CUTOFF, "%Y-%m-%d")) - TW_OFFSET + 86400  # 截止日結束的時刻
    t = now - (days * 1.5 + 60) * 86400
    m = time.strftime("%Y-%m", _tw(t))
    return max(m, EARLIEST)


def _months(start):
    y, m = int(start[:4]), int(start[5:7])
    end = _this_month()
    res = []
    while f"{y}-{m:02d}" <= end:
        res.append(f"{y}-{m:02d}")
        m += 1
        if m == 13:
            y += 1
            m = 1
    return res


def _get_month(code, ym):
    p = {"response": "json", "date": ym.replace("-", "") + "01", "stockNo": code}
    for i in range(3):
        try:
            r = requests.get(URL, params=p, timeout=15)
            j = r.json()
            if j.get("stat") == "OK":
                return j.get("data", []), j.get("title", "")
            return [], ""
        except Exception:
            time.sleep(10 * (i + 1))
    return None, ""


def _name_from_title(t, code):
    parts = t.split()
    if code in parts:
        i = parts.index(code)
        if i + 1 < len(parts):
            return parts[i + 1]
    return ""


def load_stocks() -> list[dict]:
    return _read(DATA / "stocks.json", [])


def stock_name(code: str) -> str:
    for s in load_stocks():
        if s["code"] == code:
            return s["name"]
    return _read(META, {}).get(code, {}).get("name", "")


def listed() -> list[tuple[str, str]]:
    c = _read(LISTED, {})
    if c.get("date", "") >= time.strftime("%Y-%m-%d", _tw(time.time() - 7 * 86400)):
        return [tuple(x) for x in c["stocks"]]
    try:
        r = requests.get(LIST_URL, timeout=20)
        rows = r.json()
        res = []
        for x in rows:
            code = x.get("Code") or x.get("證券代號")
            name = x.get("Name") or x.get("證券名稱")
            if code and name:
                res.append((code.strip(), name.strip()))
        if res:
            _write(LISTED, {"date": tw_date(), "stocks": res})
            return res
    except Exception:
        pass
    return [tuple(x) for x in c.get("stocks", [])]


def resolve(s: str) -> str:
    s = s.strip()
    if s.isdigit():
        return s
    for x in s.split():
        if x.isdigit():
            return x
    names = [(x["code"], x["name"]) for x in load_stocks()]
    names += [(c, v.get("name", "")) for c, v in _read(META, {}).items() if v.get("name")]
    for c, n in names:
        if n == s:
            return c
    all_ = None
    hits = sorted({c for c, n in names if n and (n in s or s in n)})
    if not hits:
        all_ = listed()
        for c, n in all_:
            if n == s:
                return c
        hits = sorted({c for c, n in all_ if n in s or s in n})
    elif len(hits) == 1 and s not in dict(names).values():
        all_ = listed()
        for c, n in all_:
            if n == s:
                return c
    if len(hits) == 1:
        return hits[0]
    if 1 < len(hits) <= 15:
        pool = dict(all_ or names)
        named = "、".join(f"{c} {pool.get(c, '')}" for c in hits)
        raise DataError(f"「{s}」可能是 {named}，請用股票代號指定。")
    raise DataError(f"在上市股票中找不到「{s}」。本系統只支援上市股票，上櫃股票查不到；也可以直接用股票代號查詢。")


def load_prices(code: str) -> list[dict]:
    return _read(PRICES / f"{code}.json", [])


def _done(code, meta, have):
    if code not in meta and have:
        return {m for m in _months(START) if m < have[-1]["date"][:7]}
    return set(meta.get(code, {}).get("checked", []))


def todo_months(code: str, start: str = START, refresh: bool = True) -> list[str]:
    meta = _read(META, {})
    info = meta.get(code, {})
    have = load_prices(code)
    done = _done(code, meta, have)
    now = _this_month()
    res = [m for m in _months(start) if m != now and m not in done]
    if refresh and info.get("updated") != _today():
        res.append(now)
    elif not have:
        res.append(now)
    return res


def update(code: str, start: str = START, refresh: bool = True, log=print) -> dict:
    if not (code.isdigit() and 4 <= len(code) <= 6):
        raise DataError(f"「{code}」不是有效的股票代號，請用 4 到 6 位數字，例如 2330。")
    if not (EARLIEST <= start <= _this_month()):
        raise DataError(f"起始月份要在 {EARLIEST} 到 {_this_month()} 之間，格式為 YYYY-MM。")

    todo = todo_months(code, start, refresh)
    if not todo:
        return {"code": code, "fetched_months": 0}

    if not load_prices(code):
        found = False
        for ym in (_this_month(), _prev_month()):
            rows, _ = _get_month(code, ym)
            time.sleep(WAIT)
            if rows is None:
                raise DataError(f"抓取 {code} 時無法連上證交所，可能是網路斷線或請求太頻繁被暫時阻擋，請稍後再試。")
            if rows:
                found = True
                break
        if not found:
            raise DataError(f"證交所查無 {code} 最近的交易資料。本系統只支援上市股票，可能是上櫃股票、已下市或代號錯誤。")

    log(f"正在向證交所抓取 {code} 共 {len(todo)} 個月的資料，大約需要 {len(todo) * (WAIT + 1)} 秒，請稍候……")
    meta = _read(META, {})
    have = load_prices(code)
    info = meta.get(code, {"updated": "", "name": ""})
    info["checked"] = sorted(_done(code, meta, have))
    days = {d["date"]: d for d in have}
    now = _this_month()
    failed = False

    for ym in todo:
        rows, title = _get_month(code, ym)
        time.sleep(WAIT)
        if rows is None:
            failed = True
            break
        for row in rows:
            d = _clean(row)
            if d:
                days[d["date"]] = d
        if title and not info.get("name"):
            info["name"] = _name_from_title(title, code)
        if ym != now and ym not in info["checked"]:
            info["checked"].append(ym)
        if ym == now:
            info["updated"] = _today()

    info["checked"].sort()
    meta[code] = info
    _write(META, meta)
    if days:
        _write(PRICES / f"{code}.json", [days[k] for k in sorted(days)])

    if failed:
        raise DataError(f"抓取 {code} 時無法連上證交所，可能是網路斷線或請求太頻繁被暫時阻擋，請稍後再試。已抓到的部分已經存檔。")
    if not days:
        raise DataError(f"證交所查無 {code} 的資料。本系統只支援上市股票，可能是上櫃股票或代號錯誤。")
    return {"code": code, "fetched_months": len(todo)}


def get_prices(code: str, start: str = START, refresh: bool = True, log=print) -> list[dict]:
    if _CUTOFF:  # 測驗模式：過去的資料不會變，不必補抓當月
        refresh = False
    update(code, start, refresh, log)
    p = [d for d in load_prices(code) if d["date"] >= start + "-01" and (not _CUTOFF or d["date"] <= _CUTOFF)]
    if not p:
        if _CUTOFF:
            raise DataError(f"{code} 在 {start} 到 {_CUTOFF}（測驗模式截止日）之間沒有交易資料。")
        raise DataError(f"{code} 在 {start} 之後沒有交易資料。")
    return p


def load_df(code: str, start: str = START, refresh: bool = True) -> pd.DataFrame:
    df = pd.DataFrame(get_prices(code, start, refresh))
    df["date"] = pd.to_datetime(df["date"])
    return df
