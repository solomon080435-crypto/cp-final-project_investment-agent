"""screen_stock 的測試：用自己造的價格資料，確認每個條件、排序和錯誤處理都算對。

在專案根目錄執行（Mac、Windows 指令一樣）：
    uv run python tests/screener/test_tools_screen.py
組裡有裝 pytest 的話，也可以用：uv run pytest tests/test_tools_screen.py

造的資料（每檔 80 個交易日，最後一天 2026-12-10；美股最後一天 2026-12-09，美國當地日期）：
    上漲股 A：100, 101, ..., 179    → 近 20 日漲 179/159-1 = 12.58%，20 日均線 = 160~179 的平均 = 169.5
    下跌股 B：200, 199, ..., 121    → 近 20 日跌 121/141-1 = -14.18%
    盤整股 C：每天都是 100           → 漲跌幅 0%，收盤剛好等於均線
"""

import json
import traceback

import pandas as pd
from langchain_core.utils.function_calling import convert_to_openai_tool

from stock_screener import tools_screen
from stock_screener.tools_screen import Criteria, resolve_codes, screen, screen_stock

LAST_DAY = "2026-12-10"
US_LAST_DAY = "2026-12-09"
NAMES = {"A": "上漲股", "B": "下跌股", "C": "盤整股", "D": "低價上漲股", "S": "新上市股", "E": "停牌股",
         "P1": "50元股", "P2": "99元股", "P3": "150元股", "U": "美股上漲股", "V": "停牌美股", "J": "除權股"}


def make_df(closes: list[float], volumes: list[int] | None = None, end: str = LAST_DAY) -> pd.DataFrame:
    """造一檔股票的價格表：日期是連續的平日，最後一天是 end；volume 單位是股。"""
    dates = pd.bdate_range(end=end, periods=len(closes))
    volumes = volumes if volumes is not None else [2_000_000] * len(closes)
    return pd.DataFrame({"date": dates, "open": closes, "high": closes, "low": closes,
                         "close": closes, "volume": volumes})


def rising(n: int = 80, start: float = 100.0) -> list[float]:
    return [start + i for i in range(n)]


def falling(n: int = 80, start: float = 200.0) -> list[float]:
    return [start - i for i in range(n)]


def flat(n: int = 80, price: float = 100.0) -> list[float]:
    return [price] * n


ABC = {"A": make_df(rising()), "B": make_df(falling()), "C": make_df(flat())}


def run(frames: dict[str, pd.DataFrame], sort_by="return", ascending=False, top_n=10, **criteria) -> dict:
    return screen(frames, NAMES, Criteria(**criteria), sort_by, ascending, top_n)


def codes_of(output: dict) -> list[str]:
    return [row["code"] for row in output["results"]]


# --- 每一個條件 ---------------------------------------------------------------


def test_price_range():
    frames = {"P1": make_df(flat(price=50)), "P2": make_df(flat(price=99)), "P3": make_df(flat(price=150))}
    assert sorted(codes_of(run(frames, price_max=100))) == ["P1", "P2"]  # 一張 10 萬以內
    assert codes_of(run(frames, price_min=60, price_max=120)) == ["P2"]


def test_return_over_n_days():
    out = run(ABC, return_min=10)
    assert codes_of(out) == ["A"]
    assert out["results"][0]["return_20d_pct"] == 12.58  # 179 / 159 - 1
    assert codes_of(run(ABC, return_max=-10)) == ["B"]
    assert codes_of(run(ABC, return_days=5, return_min=2)) == ["A"]  # 179 / 174 - 1 = 2.87%


def test_moving_average():
    out = run(ABC, above_ma=20)
    assert codes_of(out) == ["A"]  # C 收盤剛好等於均線，不算「之上」
    assert out["results"][0]["ma20"] == 169.5  # 160~179 的平均
    assert out["results"][0]["date"] == LAST_DAY and out["results"][0]["close"] == 179
    assert codes_of(run(ABC, below_ma=20)) == ["B"]


def test_rsi():
    out = run(ABC, rsi_min=70)
    assert codes_of(out) == ["A"] and out["results"][0]["rsi14"] == 100  # 只漲不跌 → RSI 100
    assert codes_of(run(ABC, rsi_max=30)) == ["B"]  # 只跌不漲 → RSI 0


def test_volume_ratio():
    burst = [1_000_000] * 79 + [3_000_000]  # 最後一天的量是前 20 天平均的 3 倍
    frames = {"A": make_df(rising(), burst), "B": make_df(falling())}
    out = run(frames, volume_ratio_min=2)
    assert codes_of(out) == ["A"]
    assert out["results"][0]["volume_ratio"] == 3.0
    assert out["results"][0]["volume_lots"] == 3000  # 3,000,000 股 = 3000 張


def test_new_high_and_low():
    out = run(ABC, new_high_days=60)  # C 每天都 100 元，平盤不算創新高
    assert codes_of(out) == ["A"] and out["results"][0]["prev_59d_high"] == 178  # 179 比之前 59 天的最高 178 還高
    out = run(ABC, new_low_days=60)
    assert codes_of(out) == ["B"] and out["results"][0]["prev_59d_low"] == 122


def test_all_conditions_must_match():
    frames = {"A": make_df(rising()), "D": make_df(rising(start=10))}  # D 最後收 89 元
    assert codes_of(run(frames, above_ma=20, price_max=100)) == ["D"]  # A 站上月線但 179 元太貴


# --- 排序和排行 -----------------------------------------------------------------


def test_ranking_without_conditions():
    assert codes_of(run(ABC)) == ["A", "C", "B"]  # 漲跌幅由大到小
    assert codes_of(run(ABC, top_n=2)) == ["A", "C"]
    assert codes_of(run(ABC, ascending=True)) == ["B", "C", "A"]  # 跌最多的排前面
    assert codes_of(run(ABC, sort_by="price")) == ["A", "B", "C"]  # 179 > 121 > 100


# --- 沒有結果、資料不夠、資料過期 ----------------------------------------------


def test_no_match_explains_each_condition():
    out = run(ABC, above_ma=20, return_max=-10)  # A 站上月線、B 跌超過 10%，沒有一檔兩個都符合
    assert out["results"] == []
    assert "收盤在 20 日均線之上：1 檔" in out["note"]
    assert "近 20 日漲跌幅 ≤ -10%：1 檔" in out["note"]


def test_not_enough_days_is_excluded():
    frames = {"A": make_df(rising()), "S": make_df(rising(n=30))}  # S 只有 30 天，算不出季線
    out = run(frames, above_ma=60)
    assert codes_of(out) == ["A"]
    assert "資料天數不夠" in out["note"] and "S 新上市股" in out["note"]


def test_stale_data_is_excluded():
    frames = {"A": make_df(rising()), "E": make_df(rising(), end="2026-12-08")}
    out = run(frames, above_ma=20)
    assert out["as_of"] == LAST_DAY and codes_of(out) == ["A"]
    assert "E 停牌股" in out["note"]


# --- 參數檢查 -------------------------------------------------------------------


def test_validation():
    assert Criteria().validate() is None
    assert "price_min" in Criteria(price_min=200, price_max=100).validate()
    assert Criteria(above_ma=20, below_ma=20).validate() is not None
    assert Criteria(rsi_max=150).validate() is not None
    assert Criteria(above_ma=21).validate() is not None
    assert Criteria(new_high_days=60, new_low_days=60).validate() is not None
    assert Criteria(return_days=0).validate() is not None


STOCKS = [
    {"code": "2330", "name": "台積電", "market": "TW", "group": "0050"},
    {"code": "2454", "name": "聯發科", "market": "TW", "group": "0050"},
    {"code": "2449", "name": "京元電子", "market": "TW", "group": "0051"},
    {"code": "BRK.B", "name": "Berkshire Hathaway (Class B)", "market": "US", "group": "SP100"},
    {"code": "GOOGL", "name": "Alphabet (Class A)", "market": "US", "group": "SP100"},
    {"code": "GOOG", "name": "Alphabet (Class C)", "market": "US", "group": "SP100"},
]


def test_resolve_codes():
    assert resolve_codes(["聯發科", "2330", "2330"], STOCKS) == (["2454", "2330"], [])
    assert resolve_codes("2330, 聯發科", STOCKS) == (["2330", "2454"], [])
    assert resolve_codes(["2330", "9999"], STOCKS) == (["2330"], ["9999"])
    assert resolve_codes(["brk-b", "googl", "2330.TW"], STOCKS) == (["BRK.B", "GOOGL", "2330"], [])  # 不分大小寫
    assert resolve_codes(["台積", "Berkshire"], STOCKS) == (["2330", "BRK.B"], [])  # 名稱只寫一部分也可以
    found, unknown = resolve_codes(["Alphabet", "9999"], STOCKS)  # Alphabet 有兩檔 → 請用代號
    assert found == [] and "GOOGL" in unknown[0] and unknown[1] == "9999"


def test_scopes():
    taiwan, us = ["2330", "2454", "2449"], ["BRK.B", "GOOGL", "GOOG"]
    assert resolve_codes("0050", STOCKS) == (["2330", "2454"], [])  # 規範：0050 是它的全部成分股
    assert resolve_codes("0051", STOCKS) == (["2449"], [])
    for scope in ("TW", "台股", "", []):
        assert resolve_codes(scope, STOCKS) == (taiwan, []), scope  # 沒指定 → 台股
    for scope in ("US", "美股", "S&P 100", "sp100", ["S&P 100"]):
        assert resolve_codes(scope, STOCKS) == (us, []), scope
    assert resolve_codes("all", STOCKS) == (taiwan + us, [])
    assert resolve_codes(["0051", "NVDA"], STOCKS) == (["2449"], ["NVDA"])
    assert resolve_codes("US", STOCKS[:3])[1] == ["US（資料裡沒有這個範圍的股票）"]


# --- 整個工具（換掉讀檔函式，用造的資料）-----------------------------------------


def test_tool_end_to_end():
    stocks = [{"code": code, "name": name, "market": market, "group": group} for code, name, market, group in (
        ("2330", "台積電", "TW", "0050"), ("2454", "聯發科", "TW", "0050"), ("2317", "鴻海", "TW", "0050"),
        ("2412", "中華電", "TW", "0050"), ("2449", "京元電子", "TW", "0051"), ("NVDA", "Nvidia", "US", "SP100"))]
    frames = {"2330": make_df(rising()), "2454": make_df(falling()), "2317": make_df(flat()),
              "2449": make_df(rising(start=50)), "NVDA": make_df(rising(), end=US_LAST_DAY)}

    def fake_load_df(code: str) -> pd.DataFrame:
        if code not in frames:
            raise FileNotFoundError(code)  # 2412 還沒抓資料
        return frames[code].copy()

    original = tools_screen.load_stocks_all, tools_screen.load_df
    tools_screen.load_stocks_all, tools_screen.load_df = lambda: stocks, fake_load_df
    try:
        out = json.loads(screen_stock.invoke({"above_ma": 20}))  # 沒指定範圍 → 台股（0050 + 0051）
        assert set(out) == {"tool", "as_of", "results", "note"}  # 規範的統一格式
        assert out["tool"] == "screen_stock" and out["as_of"] == LAST_DAY
        assert codes_of(out) == ["2449", "2330"] and out["results"][1]["name"] == "台積電"  # 18.35% > 12.58%
        assert "2412" in out["note"]  # 找不到價格資料的股票有說明

        assert codes_of(json.loads(screen_stock.invoke({"codes": "0051"}))) == ["2449"]
        out = json.loads(screen_stock.invoke({"codes": "US", "above_ma": 20}))
        assert codes_of(out) == ["NVDA"] and out["as_of"] == US_LAST_DAY and out["results"][0]["currency"] == "USD"
        out = json.loads(screen_stock.invoke({"codes": "2330, nvda", "above_ma": 20}))  # 台股、美股一起
        assert sorted(codes_of(out)) == ["2330", "NVDA"] and out["as_of"] == LAST_DAY
        assert "error" in json.loads(screen_stock.invoke({"codes": "ALL", "price_max": 100}))  # 新台幣不能跟美元比

        out = json.loads(screen_stock.invoke({"codes": ["聯發科", "2317"], "sort_by": "price"}))
        assert codes_of(out) == ["2454", "2317"]  # 可以用名稱；121 元 > 100 元

        out = json.loads(screen_stock.invoke({"codes": ["2330", "9999"]}))
        assert codes_of(out) == ["2330"] and "9999" in out["note"]  # 不在資料範圍裡的略過並說明
        assert out["note"].endswith("不是買賣建議。")  # 規範：不給買賣建議，而且這句一定在最後

        assert "error" in json.loads(screen_stock.invoke({"codes": ["9999"]}))  # 全部找不到 → error
        assert "error" in json.loads(screen_stock.invoke({"price_min": 200, "price_max": 100}))
        assert "error" in json.loads(screen_stock.invoke({"top_n": 0}))
    finally:
        tools_screen.load_stocks, tools_screen.load_df = original


def test_tool_schema_for_llm():
    spec = convert_to_openai_tool(screen_stock)["function"]
    assert spec["name"] == "screen_stock"
    assert "月線＝20 日均線" in spec["description"]  # 白話對照有進到描述裡
    params = spec["parameters"]["properties"]
    assert len(params) == 16 and all(params[name].get("description") for name in params)
    assert "S&P 100" in params["codes"]["description"] and "BRK.B" in params["codes"]["description"]
    assert "240" in json.dumps(params["above_ma"])  # 均線只能選固定的幾條


# --- 台股和美股 -----------------------------------------------------------------


def test_each_market_has_its_own_latest_day():
    """美股是美國當地日期，通常比台股晚一天：各自跟自己市場的最新交易日比，不會被當成過期資料。"""
    frames = {"A": make_df(rising()), "U": make_df(rising(start=300), end=US_LAST_DAY),
              "V": make_df(rising(start=50), end="2026-12-08")}  # V 比其他美股少一天（停牌）
    out = screen(frames, NAMES, Criteria(above_ma=20), markets={"A": "TW", "U": "US", "V": "US"})
    assert out["as_of"] == LAST_DAY and sorted(codes_of(out)) == ["A", "U"]
    rows = {row["code"]: row for row in out["results"]}
    assert rows["U"]["date"] == US_LAST_DAY and rows["U"]["currency"] == "USD" and rows["A"]["currency"] == "TWD"
    assert "美股 2026-12-09" in out["note"] and "V 停牌美股" in out["note"]


def test_prices_are_compared_within_one_market():
    frames = {"A": make_df(rising()), "U": make_df(rising(start=300), end=US_LAST_DAY)}
    markets = {"A": "TW", "U": "US"}
    assert "error" in screen(frames, NAMES, Criteria(price_max=200), markets=markets)  # 新台幣和美元不能比
    assert "error" in screen(frames, NAMES, Criteria(), "price", markets=markets)
    out = screen({"U": frames["U"]}, NAMES, Criteria(price_max=500), markets=markets)
    assert codes_of(out) == ["U"] and "收盤價 ≤ 500 美元" in out["note"]


def test_volume_units_by_market():
    burst = [1_000_000] * 79 + [3_000_000]
    frames = {"A": make_df(rising(), burst), "U": make_df(rising(start=300), burst, end=US_LAST_DAY)}
    rows = {row["code"]: row for row in screen(frames, NAMES, Criteria(volume_ratio_min=2),
                                               markets={"A": "TW", "U": "US"})["results"]}
    assert rows["A"]["volume_lots"] == 3000 and "volume_shares" not in rows["A"]  # 台股：張
    assert rows["U"]["volume_shares"] == 3_000_000 and "volume_lots" not in rows["U"]  # 美股：股


def test_price_jump_is_excluded():
    """台股價格沒有還原：30 天前除權（7800 → 2610），季線會算錯要排除；月線只看最近 20 天，不受影響。"""
    jump = [7800.0] * 50 + [2610.0 + 10 * i for i in range(30)]  # 最後收 2900
    frames = {"J": make_df(jump), "A": make_df(rising())}
    out = run(frames, above_ma=60)
    assert codes_of(out) == ["A"]
    assert "J 除權股" in out["note"] and "-66.5%" in out["note"] and "價格跳動" in out["note"]
    assert codes_of(run(frames, above_ma=20)) == ["A", "J"]  # 依漲跌幅：A 12.58% > J 2900/2700-1 = 7.41%
    # 美股的價格已經調整過拆股，不檢查跳動
    out = screen(frames, NAMES, Criteria(below_ma=60), markets={"J": "US", "A": "TW"})
    assert codes_of(out) == ["J"]


TESTS = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception:  # noqa: BLE001  測試失敗也印出來，繼續跑下一個
            failed += 1
            print(f"FAIL  {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} 個測試通過")
    raise SystemExit(1 if failed else 0)
