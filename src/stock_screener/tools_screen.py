"""條件選股工具 screen_stock（期末專題・負責人：張沐衡）

使用者用白話描述想找的股票，例如「一張 10 萬以內、今天爆量的」，Agent 把它轉成這個工具的參數；
工具從台股（0050、0051 成分股）和美股（S&P 100 成分股）中篩出「同時符合所有條件」的股票，
並附上每一檔的日期、收盤價和各條件的實際數值，讓使用者可以自己驗證。

程式分成兩層：
    screen()        純計算：給它每檔股票的價格表和條件，回傳結果（不讀檔，測試直接呼叫這一層）
    screen_stock()  給 Agent 用的 @tool：檢查參數、讀資料、呼叫 screen()、轉成 JSON 字串

需要的共用模組：
    stock_screener.data        load_stocks_all()、load_df(code)
    stock_screener.indicators  ma(series, n)、rsi(series, n)
"""

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from langchain_core.tools import tool

from stock_screener.data import load_df, load_stocks_all
from stock_screener.indicators import ma, rsi

TOOL_NAME = "screen_stock"
DEFAULT_SCOPE = "TW"  # 沒有指定範圍時：台股 150 檔
SCOPES = {  # codes 可以填的範圍名稱（不分大小寫，"S&P 100" 也可以）→ 包含哪些 group（stocks_all.json 的 group 欄位）
    "TW": ("0050", "0051"), "台股": ("0050", "0051"),
    "0050": ("0050",), "0051": ("0051",),  # 規範：傳入 "0050" 代表 0050 的全部 50 檔
    "US": ("SP100",), "SP100": ("SP100",), "美股": ("SP100",),
    "ALL": ("0050", "0051", "SP100"), "全部": ("0050", "0051", "SP100"),
}
MARKET_LABEL = {"TW": "台股", "US": "美股"}
CURRENCY = {"TW": "TWD", "US": "USD"}
PRICE_UNIT = {"TW": "元", "US": "美元"}

MA_PERIODS = (5, 10, 20, 60, 120, 240)  # 週線、雙週線、月線、季線、半年線、年線
RSI_PERIOD = 14
RSI_FIELD = f"rsi{RSI_PERIOD}"
RSI_LOOKBACK = 60  # RSI 會受到大約最近 60 個交易日的價格影響
VOLUME_AVG_DAYS = 20  # 量比的分母：前 20 個交易日的平均成交量
MAX_DAYS = 240  # 天數參數的上限（約一年的交易日）
TW_JUMP_LIMIT = 0.105  # 台股一天最多漲跌 10%，超過就是除權息、減資或拆股讓價格「跳一下」（資料沒有還原）

MaPeriod = Literal[5, 10, 20, 60, 120, 240]
SortKey = Literal["return", "volume_ratio", "rsi", "price"]


# ---------------------------------------------------------------------------
# 條件
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Criteria:
    """使用者設定的篩選條件。None 代表沒有設定這個條件。"""

    price_min: float | None = None
    price_max: float | None = None
    return_days: int = 20
    return_min: float | None = None
    return_max: float | None = None
    above_ma: int | None = None
    below_ma: int | None = None
    rsi_min: float | None = None
    rsi_max: float | None = None
    volume_ratio_min: float | None = None
    new_high_days: int | None = None
    new_low_days: int | None = None

    @property
    def return_field(self) -> str:
        """漲跌幅在結果裡的欄位名稱，例如 return_20d_pct。"""
        return f"return_{self.return_days}d_pct"

    def validate(self) -> str | None:
        """參數有問題時回傳錯誤說明（寫給 LLM 看，讓它知道怎麼改），沒問題回傳 None。"""
        problems: list[str] = []
        for name, low, high in (
            ("price", self.price_min, self.price_max),
            ("return", self.return_min, self.return_max),
            ("rsi", self.rsi_min, self.rsi_max),
        ):
            if low is not None and high is not None and low > high:
                problems.append(f"{name}_min（{low:g}）大於 {name}_max（{high:g}），不可能有股票同時符合")
        for name, value in (("price_min", self.price_min), ("price_max", self.price_max)):
            if value is not None and value < 0:
                problems.append(f"{name} 不能是負數")
        for name, value in (("rsi_min", self.rsi_min), ("rsi_max", self.rsi_max)):
            if value is not None and not 0 <= value <= 100:
                problems.append(f"{name} 要在 0 到 100 之間")
        for name, value in (("above_ma", self.above_ma), ("below_ma", self.below_ma)):
            if value is not None and value not in MA_PERIODS:
                problems.append(
                    f"{name} 只能是 5、10、20、60、120、240（週線 5、月線 20、季線 60、半年線 120、年線 240）"
                )
        if self.above_ma is not None and self.above_ma == self.below_ma:
            problems.append("above_ma 和 below_ma 是同一條均線，收盤價不可能同時在它之上又在它之下")
        if not 1 <= self.return_days <= MAX_DAYS:
            problems.append(f"return_days 要在 1 到 {MAX_DAYS} 之間（近一個月約 20）")
        for name, value in (("new_high_days", self.new_high_days), ("new_low_days", self.new_low_days)):
            if value is not None and not 5 <= value <= MAX_DAYS:
                problems.append(f"{name} 要在 5 到 {MAX_DAYS} 之間（近三個月約 60）")
        if self.new_high_days is not None and self.new_low_days is not None:
            problems.append("new_high_days 和 new_low_days 不能同時設定，收盤價不會同時創新高又創新低")
        if self.volume_ratio_min is not None and self.volume_ratio_min <= 0:
            problems.append("volume_ratio_min 要大於 0（爆量約為 2）")
        return "；".join(problems) + "。" if problems else None


def mixed_price_problem(markets: set[str], c: Criteria, sort_by: str) -> str | None:
    """台股（新台幣）和美股（美元）的價格不能放在一起比，有用到價格時要分開查。"""
    if len(markets) > 1 and (c.price_min is not None or c.price_max is not None or sort_by == "price"):
        return ("台股（新台幣）和美股（美元）的價格不能直接比較：有價格條件或依價格排序時，"
                "請把 codes 改成只有台股（\"TW\"）或只有美股（\"US\"），分開查。")
    return None


@dataclass(frozen=True)
class Check:
    """一個篩選條件。label 給人看；field 是判斷時要用的數值欄位；passes 判斷這檔股票是否符合。"""

    label: str
    field: str
    passes: Callable[[dict], bool]


def build_checks(c: Criteria, unit: str = "元") -> list[Check]:
    """把有設定的條件轉成 Check 清單，沒設定的條件不會出現。unit 是價格單位（元或美元）。"""
    checks: list[Check] = []
    if c.price_min is not None:
        checks.append(Check(f"收盤價 ≥ {c.price_min:g} {unit}", "close", lambda s, v=c.price_min: s["close"] >= v))
    if c.price_max is not None:
        checks.append(Check(f"收盤價 ≤ {c.price_max:g} {unit}", "close", lambda s, v=c.price_max: s["close"] <= v))

    field = c.return_field
    if c.return_min is not None:
        checks.append(Check(f"近 {c.return_days} 日漲跌幅 ≥ {c.return_min:g}%", field,
                            lambda s, f=field, v=c.return_min: s[f] >= v))
    if c.return_max is not None:
        checks.append(Check(f"近 {c.return_days} 日漲跌幅 ≤ {c.return_max:g}%", field,
                            lambda s, f=field, v=c.return_max: s[f] <= v))

    if c.above_ma is not None:
        field = f"ma{c.above_ma}"
        checks.append(Check(f"收盤在 {c.above_ma} 日均線之上", field, lambda s, f=field: s["close"] > s[f]))
    if c.below_ma is not None:
        field = f"ma{c.below_ma}"
        checks.append(Check(f"收盤在 {c.below_ma} 日均線之下", field, lambda s, f=field: s["close"] < s[f]))

    if c.rsi_min is not None:
        checks.append(Check(f"RSI{RSI_PERIOD} ≥ {c.rsi_min:g}", RSI_FIELD, lambda s, v=c.rsi_min: s[RSI_FIELD] >= v))
    if c.rsi_max is not None:
        checks.append(Check(f"RSI{RSI_PERIOD} ≤ {c.rsi_max:g}", RSI_FIELD, lambda s, v=c.rsi_max: s[RSI_FIELD] <= v))

    if c.volume_ratio_min is not None:
        checks.append(Check(f"量比 ≥ {c.volume_ratio_min:g}", "volume_ratio",
                            lambda s, v=c.volume_ratio_min: s["volume_ratio"] >= v))

    # 創 N 日新高：今天收盤比「之前 N-1 個交易日」每一天都高（平盤不算創新高）
    if c.new_high_days is not None:
        field = extreme_field("high", c.new_high_days)
        checks.append(Check(f"收盤創近 {c.new_high_days} 日新高", field, lambda s, f=field: s["close"] > s[f]))
    if c.new_low_days is not None:
        field = extreme_field("low", c.new_low_days)
        checks.append(Check(f"收盤創近 {c.new_low_days} 日新低", field, lambda s, f=field: s["close"] < s[f]))
    return checks


def extreme_field(kind: Literal["high", "low"], n: int) -> str:
    """「之前 n-1 個交易日最高（或最低）收盤價」的欄位名稱，例如 prev_59d_high。"""
    return f"prev_{n - 1}d_{kind}"


def sort_field(sort_by: SortKey, c: Criteria) -> str:
    """排序要用的欄位。"""
    return {"return": c.return_field, "volume_ratio": "volume_ratio", "rsi": RSI_FIELD, "price": "close"}[sort_by]


def sort_label(sort_by: SortKey, c: Criteria) -> str:
    """排序依據的中文說明。"""
    return {"return": f"近 {c.return_days} 日漲跌幅", "volume_ratio": "量比",
            "rsi": f"RSI{RSI_PERIOD}", "price": "收盤價"}[sort_by]


def lookback_rows(fields: set[str], c: Criteria) -> int:
    """這次要算的數值，最多會用到最近幾個交易日的價格。"""
    rows = 1
    if c.return_field in fields:
        rows = max(rows, c.return_days + 1)
    rows = max([rows] + [n for n in MA_PERIODS if f"ma{n}" in fields])
    if RSI_FIELD in fields:
        rows = max(rows, RSI_LOOKBACK)
    if "volume_ratio" in fields:
        rows = max(rows, VOLUME_AVG_DAYS + 1)
    return max([rows] + [n for n in (c.new_high_days, c.new_low_days) if n is not None])


# ---------------------------------------------------------------------------
# 計算每檔股票最新一天的數值
# ---------------------------------------------------------------------------


def _num(value: object, digits: int = 2) -> float | None:
    """轉成可以放進 JSON 的數字：四捨五入；NaN 或無限大（資料不夠算）變成 None。"""
    if value is None:
        return None
    number = float(value)  # type: ignore[arg-type]
    return round(number, digits) if math.isfinite(number) else None


def _date_str(value: object) -> str:
    """日期轉成 "YYYY-MM-DD"，不管原本是字串還是 Timestamp。"""
    return value.strftime("%Y-%m-%d") if hasattr(value, "strftime") else str(value)[:10]


def _prepare(df: pd.DataFrame) -> pd.DataFrame:
    """不管 load_df 把日期放在欄位還是 index，都整理成「有 date 欄、日期由舊到新」的表。"""
    if "date" not in df.columns:
        df = df.rename_axis("date").reset_index()
    return df.sort_values("date").reset_index(drop=True)


def compute_snapshot(df: pd.DataFrame, fields: set[str], c: Criteria, market: str = "TW") -> dict:
    """算出一檔股票「最新一個交易日」判斷時需要的數值。資料天數不夠的值是 None。"""
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)
    snap: dict = {"date": _date_str(df["date"].iloc[-1]), "close": _num(close.iloc[-1]), "currency": CURRENCY[market]}

    if c.return_field in fields:
        n = c.return_days  # 今天收盤 ÷ n 個交易日前的收盤 − 1
        snap[c.return_field] = _num((close.iloc[-1] / close.iloc[-1 - n] - 1) * 100) if len(close) > n else None

    for n in MA_PERIODS:
        if f"ma{n}" in fields:
            snap[f"ma{n}"] = _num(ma(close, n).iloc[-1])

    if RSI_FIELD in fields:
        snap[RSI_FIELD] = _num(rsi(close, RSI_PERIOD).iloc[-1])

    if "volume_ratio" in fields:
        # 昨天的 20 日均量 = 今天之前 20 個交易日的平均量（不含今天）
        average = ma(volume, VOLUME_AVG_DAYS).iloc[-2] if len(volume) > VOLUME_AVG_DAYS else float("nan")
        if market == "TW":
            snap["volume_lots"] = int(volume.iloc[-1] // 1000)  # 資料的單位是「股」，台股 1 張 = 1000 股
        else:
            snap["volume_shares"] = int(volume.iloc[-1])  # 美股沒有「張」，用股數
        snap["volume_ratio"] = _num(volume.iloc[-1] / average) if average > 0 else None

    for n, kind in ((c.new_high_days, "high"), (c.new_low_days, "low")):
        if n is not None:
            before = close.iloc[-n:-1]  # 今天之前的 n-1 個交易日（不含今天）
            extreme = before.max() if kind == "high" else before.min()
            snap[extreme_field(kind, n)] = _num(extreme) if len(close) >= n else None
    return snap


def find_jump(df: pd.DataFrame, rows: int) -> tuple[str, float] | None:
    """最近 rows 個交易日裡，單日變動超過 ±10.5% 的最大一次（日期, 變動 %）；沒有就回傳 None。

    台股一天最多漲跌 10%，超過就是除權息、減資或拆股造成的（價格資料沒有還原），
    這段期間的均線、漲跌幅、RSI 都會算錯。只用在台股：美股的價格已經調整過拆股，也沒有漲跌幅限制。
    """
    close = df["close"].astype(float).iloc[-rows:]
    change = (close / close.shift(1) - 1).iloc[1:]  # 每天比前一天的變動
    big = change[change.abs() > TW_JUMP_LIMIT]
    if big.empty:
        return None
    worst = big.abs().idxmax()
    return _date_str(df["date"].loc[worst]), round(float(big.loc[worst]) * 100, 1)


# ---------------------------------------------------------------------------
# 篩選核心（純計算）
# ---------------------------------------------------------------------------


def _list_names(codes: list[str], names: dict[str, str], limit: int = 5) -> str:
    """把代號列成「2330 台積電、2454 聯發科 等 7 檔」這種文字。"""
    shown = "、".join(f"{code} {names.get(code, '')}".strip() for code in codes[:limit])
    return shown + (f" 等 {len(codes)} 檔" if len(codes) > limit else "")


def _field_notes(fields: set[str], c: Criteria, markets: set[str]) -> list[str]:
    """結果裡出現的欄位，各自是什麼意思。"""
    notes = []
    if len(markets) > 1:
        notes.append("close＝收盤價，currency 是它的幣別（TWD 新台幣、USD 美元）")
    if c.return_field in fields:
        notes.append(f"{c.return_field}＝近 {c.return_days} 個交易日漲跌幅"
                     "（%，價格沒有還原股利，期間有除權息會被低估）")
    notes += [f"ma{n}＝{n} 日均線" for n in MA_PERIODS if f"ma{n}" in fields]
    if RSI_FIELD in fields:
        notes.append(f"{RSI_FIELD}＝{RSI_PERIOD} 日 RSI")
    if "volume_ratio" in fields:
        volume = [text for market, text in (("TW", "volume_lots＝當天成交張數（台股）"),
                                            ("US", "volume_shares＝當天成交股數（美股）")) if market in markets]
        notes.append(f"volume_ratio＝當天成交量 ÷ 前 {VOLUME_AVG_DAYS} 個交易日平均量、" + "、".join(volume))
    for n, kind, word in ((c.new_high_days, "high", "高"), (c.new_low_days, "low", "低")):
        if n is not None:
            notes.append(f"{extreme_field(kind, n)}＝今天之前 {n - 1} 個交易日的最{word}收盤價"
                         f"（今天收盤比它{word}，就是創近 {n} 日新{word}）")
    return notes


def screen(
    frames: dict[str, pd.DataFrame],
    names: dict[str, str],
    criteria: Criteria,
    sort_by: SortKey = "return",
    ascending: bool = False,
    top_n: int = 10,
    extra_notes: list[str] | None = None,
    markets: dict[str, str] | None = None,
) -> dict:
    """篩選的核心：frames 是「代號 → 價格表」，names 是「代號 → 名稱」。回傳規範格式的 dict。

    markets 是「代號 → "TW" 或 "US"」，沒給的代號當成台股。
    extra_notes 是呼叫端想補充的說明（例如哪些代號被略過），會放在 note 的最後一句之前。
    """
    market_of = {code: (markets or {}).get(code, "TW") for code in frames}
    present = set(market_of.values())
    problem = mixed_price_problem(present, criteria, sort_by)
    if problem:
        return {"error": problem}
    checks = build_checks(criteria, PRICE_UNIT[next(iter(present))] if len(present) == 1 else "元")
    key = sort_field(sort_by, criteria)
    fields = {check.field for check in checks} | {key}

    # 1. 每檔股票算出最新一天的數值
    prepared = {code: _prepare(df) for code, df in frames.items() if not df.empty}
    snapshots = {code: compute_snapshot(df, fields, criteria, market_of[code]) for code, df in prepared.items()}
    if not snapshots:
        return {"error": "沒有可以篩選的價格資料，請先執行 scripts/update_daily.py 抓資料。"}

    # 2. 同一個市場只比較同一天：最新資料不是該市場最新交易日的股票（例如當天暫停交易）先排除。
    #    台股和美股各自看自己的最新交易日（美股是美國當地日期，通常比台股晚一天）。
    latest: dict[str, str] = {}
    for code, snap in snapshots.items():
        latest[market_of[code]] = max(latest.get(market_of[code], ""), snap["date"])
    as_of = max(latest.values())
    stale = sorted(code for code, snap in snapshots.items() if snap["date"] != latest[market_of[code]])

    # 3. 台股價格沒有還原：這次要用到的那幾天裡有除權息、減資或拆股的跳動，數值會算錯，先排除
    rows_needed = lookback_rows(fields, criteria)
    jumps = {code: jump for code, df in prepared.items()
             if code not in stale and market_of[code] == "TW" and (jump := find_jump(df, rows_needed))}

    # 4. 逐檔檢查每個條件，同時記下每個條件「單獨」符合幾檔（沒有結果時用來建議放寬哪個條件）
    matched: list[str] = []
    lacking: list[str] = []
    passed = {check.label: 0 for check in checks}
    for code, snap in snapshots.items():
        if code in stale or code in jumps:
            continue
        ok = True
        for check in checks:
            if snap.get(check.field) is None:  # 資料天數不夠，算不出這個數值
                ok = False
                if code not in lacking:
                    lacking.append(code)
            elif check.passes(snap):
                passed[check.label] += 1
            else:
                ok = False
        if ok:
            matched.append(code)

    # 5. 排序（算不出排序數值的放最後），取前 top_n 檔
    rows = [{"code": code, "name": names.get(code, ""), **snapshots[code]} for code in matched]
    with_value = sorted((row for row in rows if row.get(key) is not None),
                        key=lambda row: row[key], reverse=not ascending)
    results = (with_value + [row for row in rows if row.get(key) is None])[:top_n]

    # 6. note：用了哪些條件、幾檔符合、欄位意思、資料日期、排除了哪些股票
    evaluated = len(snapshots) - len(stale) - len(jumps)
    parts = ["條件：" + "、".join(check.label for check in checks) + "。" if checks else "沒有設定條件，直接排行。"]
    if results:
        order = "由小到大" if ascending else "由大到小"
        parts.append(f"共篩選 {evaluated} 檔，符合 {len(rows)} 檔，"
                     f"依{sort_label(sort_by, criteria)}{order}列出前 {len(results)} 檔。")
    elif checks:
        counts = "；".join(f"{label}：{count} 檔" for label, count in passed.items())
        parts.append(f"共篩選 {evaluated} 檔，沒有股票同時符合全部條件。"
                     f"各條件單獨符合的檔數：{counts}。可以放寬符合檔數最少的條件再試。")
    else:
        parts.append(f"共篩選 {evaluated} 檔，沒有可以列出的股票。")
    field_notes = _field_notes(fields, criteria, present)
    if results and field_notes:
        parts.append("欄位說明：" + "；".join(field_notes) + "。")
    if "US" in latest:
        parts.append("資料日期：" + "、".join(f"{MARKET_LABEL[m]} {latest[m]}" for m in ("TW", "US") if m in latest)
                     + "（美股是美國當地的交易日）。")
    if lacking:
        parts.append(f"資料天數不夠、無法判斷部分條件而排除：{_list_names(lacking, names)}。")
    if jumps:
        shown = "、".join(f"{code} {names.get(code, '')}（{day} {pct:+.1f}%）" for code, (day, pct) in
                         list(jumps.items())[:5]) + (f" 等 {len(jumps)} 檔" if len(jumps) > 5 else "")
        parts.append(f"計算期間內有除權息、減資或拆股造成的價格跳動（資料沒有還原），這次的數值會算錯而排除：{shown}。")
    for market in ("TW", "US"):
        stale_here = [code for code in stale if market_of[code] == market]
        if stale_here:
            parts.append(f"最新資料不是{MARKET_LABEL[market]}最新交易日 {latest[market]}、已排除："
                         f"{_list_names(stale_here, names)}。")
    parts += extra_notes or []
    parts.append("以上是依技術條件篩選的結果，不是買賣建議。")

    return {"tool": TOOL_NAME, "as_of": as_of, "results": results, "note": " ".join(parts)}


# ---------------------------------------------------------------------------
# 給 Agent 用的工具
# ---------------------------------------------------------------------------


def _scope_key(text: str) -> str:
    """範圍名稱的比對用寫法："S&P 100"、"sp100" 都變成 "SP100"，"tw" 變成 "TW"。"""
    return re.sub(r"[\s&]", "", text).upper()


SCOPE_KEYS = {_scope_key(name): groups for name, groups in SCOPES.items()}


def resolve_codes(codes: str | list[str], stocks: list[dict]) -> tuple[list[str], list[str]]:
    """把範圍名稱、代號或名稱轉成代號。回傳（找得到的代號, 找不到的輸入）。

    範圍名稱見 SCOPES；代號不分大小寫（nvda、BRK-B、2330.TW 都可以）；名稱可以只寫一部分，只要只符合一檔。
    """
    if isinstance(codes, str):
        text = re.sub(r"S\s*&?\s*P\s*100", "SP100", codes, flags=re.IGNORECASE)  # 先把 "S&P 100" 接起來再切開
        items = re.split(r"[\s,，、]+", text)
    else:
        items = [str(item) for item in codes]
    items = [item.strip() for item in items if item.strip()] or [DEFAULT_SCOPE]

    by_code = {stock["code"].upper(): stock["code"] for stock in stocks}
    by_name = {stock["name"].casefold(): stock["code"] for stock in stocks}
    found: list[str] = []
    unknown: list[str] = []
    for item in items:
        groups = SCOPE_KEYS.get(_scope_key(item))
        if groups is not None:  # 範圍名稱
            members = [stock["code"] for stock in stocks if stock.get("group", "0050") in groups]
            found += [code for code in members if code not in found]
            if not members:
                unknown.append(f"{item}（資料裡沒有這個範圍的股票）")
            continue
        ticker = re.sub(r"\.TWO?$", "", item.upper()).replace("-", ".")
        code = by_code.get(ticker) or by_name.get(item.casefold())
        if code is None and len(item) >= 2:  # 名稱只寫一部分，例如「台積」「Berkshire」
            partial = [stock["code"] for stock in stocks if item.casefold() in stock["name"].casefold()]
            if len(partial) > 1:
                unknown.append(f"{item}（符合好幾檔：{'、'.join(partial[:5])}，請改用代號）")
                continue
            code = partial[0] if partial else None
        if code is None:
            unknown.append(item)
        elif code not in found:
            found.append(code)
    return found, unknown


def align_to_common_day(frames: dict[str, pd.DataFrame], markets: dict[str, str]) -> list[str]:
    """（合併時新增，2026-12-13）同一個市場只用「大多數股票都有的最新一天」比較。

    合併後 Kamai 的工具（detect_pattern、research_news…）會自動把「單一檔」補抓到今天，
    例如 2330 有 12/11、其他 149 檔只到 12/10。原本 screen() 取最新日期 12/11，會把那 149 檔當成「資料不是最新」排除。
    這裡先把「比大多數股票新」的那幾天切掉（同票數取較早的一天），落後的股票仍由 screen() 排除，規則不變。
    回傳要放進 note 的說明。
    """
    notes: list[str] = []
    for market in sorted({markets.get(code, "TW") for code in frames}):
        codes = [code for code in frames if markets.get(code, "TW") == market and not frames[code].empty]
        last = {code: _date_str(_prepare(frames[code])["date"].iloc[-1]) for code in codes}
        if not last:
            continue
        counts: dict[str, int] = {}
        for day in last.values():
            counts[day] = counts.get(day, 0) + 1
        common = min(counts, key=lambda day: (-counts[day], day))
        ahead = sorted(code for code, day in last.items() if day > common)
        for code in ahead:
            df = _prepare(frames[code])
            frames[code] = df[df["date"].map(_date_str) <= common].reset_index(drop=True)
        if ahead:
            notes.append(f"{MARKET_LABEL.get(market, market)}以大多數股票都有的 {common} 比較"
                         f"（{'、'.join(ahead[:5])}{' 等' if len(ahead) > 5 else ''} 已有更新的資料，其他股票還沒更新）。")
    return notes


def _error(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)


@tool(parse_docstring=True)
def screen_stock(
    codes: str | list[str] = DEFAULT_SCOPE,
    price_min: float | None = None,
    price_max: float | None = None,
    return_days: int = 20,
    return_min: float | None = None,
    return_max: float | None = None,
    above_ma: MaPeriod | None = None,
    below_ma: MaPeriod | None = None,
    rsi_min: float | None = None,
    rsi_max: float | None = None,
    volume_ratio_min: float | None = None,
    new_high_days: int | None = None,
    new_low_days: int | None = None,
    sort_by: SortKey = "return",
    ascending: bool = False,
    top_n: int = 10,
) -> str:
    """從台股和美股中，依價格、漲跌幅、均線、RSI、成交量等技術條件篩選股票，列出符合的股票和每一檔的實際數值。

    資料範圍：台股是 0050 和 0051 的成分股，共 150 檔（價格單位新台幣）；
    美股是 S&P 100 成分股，共 101 檔（價格單位美元）。使用者沒有指定市場時，篩選台股 150 檔。

    什麼時候用：使用者想知道「哪些股票符合某些條件」或想看排行，例如「一張 10 萬以內、今天爆量的股票」、
    「美股最近一個月漲最多的 5 檔」、「我的自選股裡哪些跌破季線」。有填的條件要同時符合；一個條件都不填就是排行榜。

    白話對照：週線＝5 日均線、月線＝20 日均線、季線＝60 日均線、半年線＝120 日均線、年線＝240 日均線；
    近一個月約 20 個交易日、近三個月約 60 個交易日；台股一張＝1000 股，所以「一張 10 萬以內」是 price_max=100；
    「爆量」約是 volume_ratio_min=2；RSI 30 以下常稱超賣、70 以上常稱過熱。

    什麼時候不要用：要判斷「某一檔」現在偏多還是偏空，請用型態分析工具。本工具只回答哪些股票符合條件，不提供買賣建議。
    資料只有每日開高低收量，不支援殖利率、本益比、產業別、法人買賣超，也沒有範圍以外的股票（例如上櫃股票）；
    使用者問這些時要直接說明做不到，不要用其他條件代替。

    Args:
        codes: 篩選範圍。"TW" 是台股 150 檔（預設），"0050" 是台灣50，"0051" 是台灣中型100，
            "US" 是美股 S&P 100，"ALL" 是台股加美股；也可以傳代號或名稱的清單，例如自選股 ["2330", "聯發科", "NVDA"]。
            美股請用英文代號，例如 AAPL、BRK.B。
        price_min: 收盤價下限，台股是新台幣、美股是美元。台股和美股一起篩選時不能用。
        price_max: 收盤價上限，例如台股一張 10 萬以內填 100。台股和美股一起篩選時不能用。
        return_days: 漲跌幅要看近幾個交易日，預設 20（約一個月）。
        return_min: 近 return_days 日漲跌幅下限，單位是 %，例如漲超過 10% 填 10。
        return_max: 近 return_days 日漲跌幅上限，單位是 %，例如跌超過 5% 填 -5。
        above_ma: 收盤價要在哪一條均線之上，只能填 5、10、20、60、120、240，例如站上月線填 20。
        below_ma: 收盤價要在哪一條均線之下，只能填 5、10、20、60、120、240，例如跌破季線填 60。
        rsi_min: 14 日 RSI 下限（0 到 100）。
        rsi_max: 14 日 RSI 上限（0 到 100），例如還沒過熱填 70。
        volume_ratio_min: 量比下限，量比＝當天成交量 ÷ 前 20 個交易日平均量，例如爆量填 2。
        new_high_days: 收盤價創近幾個交易日的新高（比之前每一天都高），例如創三個月新高填 60。
        new_low_days: 收盤價創近幾個交易日的新低（比之前每一天都低），例如創一個月新低填 20。
        sort_by: 結果依什麼排序，"return" 是漲跌幅、"volume_ratio" 是量比、"rsi" 是 RSI、
            "price" 是收盤價（台股和美股一起時不能用）。
        ascending: 預設 false 由大到小；true 由小到大，例如「跌最多」用 sort_by="return" 且 ascending=true。
        top_n: 最多列出幾檔，預設 10。
    """
    try:
        criteria = Criteria(
            price_min=price_min, price_max=price_max,
            return_days=return_days, return_min=return_min, return_max=return_max,
            above_ma=above_ma, below_ma=below_ma, rsi_min=rsi_min, rsi_max=rsi_max,
            volume_ratio_min=volume_ratio_min, new_high_days=new_high_days, new_low_days=new_low_days,
        )
        problem = criteria.validate() or (None if top_n >= 1 else "top_n 至少要是 1。")
        if problem:
            return _error(problem)

        stocks = load_stocks_all()
        names = {stock["code"]: stock["name"] for stock in stocks}
        markets = {stock["code"]: stock.get("market", "TW") for stock in stocks}
        targets, unknown = resolve_codes(codes, stocks)
        if not targets:
            return _error(f"找不到這些股票：{'、'.join(unknown)}。"
                          "資料範圍是台股 0050、0051 成分股（150 檔）和美股 S&P 100（101 檔）；"
                          "範圍可以填 \"TW\"、\"0050\"、\"0051\"、\"US\"、\"ALL\"，美股請用英文代號，例如 NVDA。")
        problem = mixed_price_problem({markets[code] for code in targets}, criteria, sort_by)
        if problem:
            return _error(problem)

        frames: dict[str, pd.DataFrame] = {}
        missing: list[str] = []
        for code in targets:
            try:
                frames[code] = load_df(code)
            except FileNotFoundError:
                missing.append(code)

        skipped = align_to_common_day(frames, markets)  # 合併時新增，見函式說明
        if unknown:
            skipped.append(f"不在資料範圍裡、已略過：{'、'.join(unknown)}。")
        if missing:
            skipped.append(f"找不到價格資料、已略過：{_list_names(missing, names)}（請執行 scripts/screener/update_daily.py）。")
        output = screen(frames, names, criteria, sort_by, ascending, top_n, extra_notes=skipped, markets=markets)
        return json.dumps(output, ensure_ascii=False, allow_nan=False)
    except Exception as error:  # 規範：出錯回傳 {"error": ...}，不要丟例外
        return _error(f"選股時發生錯誤（{type(error).__name__}）：{error}")


if __name__ == "__main__":
    # 手動試跑（data/ 裡要先有資料）：uv run python -m stock_screener.tools_screen
    print(screen_stock.invoke({"codes": "US", "above_ma": 20, "volume_ratio_min": 1.5, "top_n": 5}))
