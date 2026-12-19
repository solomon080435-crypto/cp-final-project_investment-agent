"""fetch_history.py 的測試：用證交所真實回傳的資料格式，確認轉換、續抓和被擋時的重試都正確。不會連網路。

在 stock_advisor 資料夾執行（Mac、Windows 指令一樣）：
    uv run python tests/screener/test_fetch_history.py
"""

import sys
import traceback
import urllib.error
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "screener"))

import fetch_history  # noqa: E402
from fetch_history import (  # noqa: E402
    FetchError,
    PoliteClient,
    describe,
    first_day_to_fetch,
    parse_day,
    to_number,
    weekdays_between,
)

# 證交所「每日收盤行情」真實回傳的格式（2024-12-02，只留幾列）
FIELDS = ["證券代號", "證券名稱", "成交股數", "成交筆數", "成交金額", "開盤價", "最高價", "最低價", "收盤價",
          "漲跌(+/-)", "漲跌價差", "最後揭示買價", "最後揭示買量", "最後揭示賣價", "最後揭示賣量", "本益比"]
SAMPLE_DAY = {
    "stat": "OK",
    "date": "20241202",
    "tables": [
        {"title": "113年12月02日 價格指數(臺灣證券交易所)", "fields": ["指數", "收盤指數"],
         "data": [["發行量加權股價指數", "22,000"]]},
        {"title": "113年12月02日 每日收盤行情(全部(不含權證、牛熊證、可展延牛熊證))", "fields": FIELDS, "data": [
            ["1301", "台塑", "23,207,861", "12,828", "954,484,909", "41.45", "42.10", "40.80", "41.20",
             "<p style= color:green>-</p>", "0.15", "41.20", "174", "41.25", "97", "0.00"],
            ["2330", "台積電", "33,333,423", "42,112", "34,325,585,125", "1,020.00", "1,040.00", "1,015.00", "1,035.00",
             "<p style= color:red>+</p>", "39.00", "1,035.00", "206", "1,040.00", "4,392", "25.88"],
            ["00625K", "富邦上証+R", "0", "0", "0", "--", "--", "--", "--",
             "<p> </p>", "0.00", "7.42", "5", "7.47", "5", "0.00"],
        ]},
    ],
}
DAY = date(2024, 12, 2)


def test_numbers_without_commas():
    assert to_number("1,035.00") == 1035.0
    assert to_number("33,333,423") == 33333423
    assert to_number("--") is None and to_number("") is None


def test_parse_day_matches_the_spec_format():
    rows = parse_day(SAMPLE_DAY, {"2330", "1301"}, DAY)
    assert rows == {
        "1301": {"date": "2024-12-02", "open": 41.45, "high": 42.1, "low": 40.8, "close": 41.2, "volume": 23207861},
        "2330": {"date": "2024-12-02", "open": 1020.0, "high": 1040.0, "low": 1015.0, "close": 1035.0,
                 "volume": 33333423},
    }
    assert all(isinstance(row["volume"], int) and isinstance(row["close"], float) for row in rows.values())


def test_only_requested_codes_and_no_trade_days_are_skipped():
    assert set(parse_day(SAMPLE_DAY, {"2330"}, DAY)) == {"2330"}  # 其他股票不要
    assert parse_day(SAMPLE_DAY, {"00625K"}, DAY) == {}  # 價格是 "--"（沒有成交），依規範不存


def test_columns_are_found_by_name():
    table = SAMPLE_DAY["tables"][1]
    order = [FIELDS.index(name) for name in ("收盤價", "證券代號", "開盤價", "最低價", "最高價", "成交股數")]
    reordered = {"stat": "OK", "date": "20241202", "tables": [{
        "fields": [FIELDS[i] for i in order], "data": [[row[i] for i in order] for row in table["data"]]}]}
    assert parse_day(reordered, {"2330", "1301"}, DAY) == parse_day(SAMPLE_DAY, {"2330", "1301"}, DAY)


def test_market_closed_day_is_empty():
    assert parse_day({"stat": "很抱歉，沒有符合條件的資料!"}, {"2330"}, DAY) == {}


def test_unexpected_reply_raises_so_it_is_retried():
    bad_replies = [
        {"stat": "查詢失敗，請稍後再試"},
        {},
        {"stat": "OK", "tables": [{"fields": ["指數"], "data": []}]},  # 找不到每日收盤行情表
        {"stat": "OK", "tables": [{"fields": ["證券代號", "收盤價"], "data": []}]},  # 欄位不夠
    ]
    for payload in bad_replies:
        try:
            parse_day(payload, {"2330"}, DAY)
        except ValueError:
            continue
        raise AssertionError(f"應該要丟 ValueError：{payload}")


def test_weekdays_only():
    days = weekdays_between(date(2024, 12, 6), date(2024, 12, 10))  # 五、六、日、一、二
    assert days == [date(2024, 12, 6), date(2024, 12, 9), date(2024, 12, 10)]


def test_resume_after_the_newest_day():
    assert first_day_to_fetch({}) == date(2023, 12, 1)
    assert first_day_to_fetch({"2330": "2026-12-10", "1301": None}) == date(2023, 12, 1)  # 有新股票 → 從頭抓
    # 1301 停止交易兩天而落後：12/09、12/10 都已經問過了，不用為了它重抓
    assert first_day_to_fetch({"2330": "2026-12-10", "1301": "2026-12-08"}) == date(2026, 12, 11)


def test_block_page_is_explained():
    blocked = urllib.error.HTTPError("https://www.twse.com.tw/", 307, "Temporary Redirect", None, None)
    assert "安全機制" in describe(blocked)


def test_client_waits_slows_down_and_retries_when_blocked():
    replies = [urllib.error.HTTPError("u", 307, "Temporary Redirect", None, None),
               urllib.error.HTTPError("u", 307, "Temporary Redirect", None, None),
               SAMPLE_DAY]
    slept: list[float] = []
    now = [0.0]

    def fake_get_json(url: str) -> dict:
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    client = PoliteClient(get_json=fake_get_json, sleep=fake_sleep, clock=lambda: now[0])
    rows = client.fetch("u", lambda payload: parse_day(payload, {"2330"}, DAY))
    assert rows["2330"]["close"] == 1035.0  # 被擋兩次，第三次成功
    assert slept[:1] == [15] and 30 in slept  # 第一次休息 15 秒、第二次 30 秒
    assert client.interval == 5.0  # 每被擋一次，間隔加 1 秒：3 → 5


def test_client_respects_the_minimum_interval():
    slept: list[float] = []
    now = [100.0]
    client = PoliteClient(get_json=lambda url: SAMPLE_DAY, sleep=lambda s: slept.append(s), clock=lambda: now[0])
    client.fetch("u", lambda payload: payload)
    now[0] += 1.0  # 一秒後就要送下一個請求
    client.fetch("u", lambda payload: payload)
    assert slept == [2.0]  # 要再等 2 秒，湊滿 3 秒


def test_client_gives_up_after_all_cool_downs():
    def always_blocked(url: str) -> dict:
        raise urllib.error.HTTPError(url, 307, "Temporary Redirect", None, None)

    client = PoliteClient(get_json=always_blocked, sleep=lambda s: None, clock=lambda: 0.0)
    try:
        client.fetch("u", lambda payload: payload)
    except FetchError as error:
        assert "安全機制" in str(error)
        return
    raise AssertionError("應該要丟 FetchError")


def test_run_saves_progress_and_resumes():
    """用假的證交所跑一次 run()：存檔格式正確，而且重跑時只抓最後一天之後的日子。"""
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "data").mkdir()
        (root / "data" / "stocks.json").write_text(json.dumps([{"code": "2330", "name": "台積電"}]), encoding="utf-8")
        original = (fetch_history.STOCKS_FILE, fetch_history.STOCKS_ALL_FILE, fetch_history.PRICES_DIR,
                    fetch_history.START_DATE)
        fetch_history.STOCKS_FILE, fetch_history.PRICES_DIR = root / "data" / "stocks.json", root / "data" / "prices"
        fetch_history.STOCKS_ALL_FILE = root / "data" / "stocks_all.json"  # 不存在 → 用 stocks.json
        fetch_history.START_DATE = date(2024, 12, 2)
        asked: list[str] = []

        def fake_twse(url: str) -> dict:
            asked.append(url)
            day = url.split("date=")[1][:8]
            if day == "20241203":
                return {"stat": "很抱歉，沒有符合條件的資料!"}  # 假裝這天休市
            payload = json.loads(json.dumps(SAMPLE_DAY))
            payload["date"] = day
            return payload

        try:
            client = PoliteClient(get_json=fake_twse, sleep=lambda s: None, clock=lambda: 0.0)
            assert fetch_history.run(client, today=date(2024, 12, 4)) == 0
            saved = json.loads((root / "data" / "prices" / "2330.json").read_text(encoding="utf-8"))
            assert [row["date"] for row in saved] == ["2024-12-02", "2024-12-04"]  # 12/03 休市，沒有資料
            assert len(asked) == 3

            asked.clear()
            assert fetch_history.run(client, today=date(2024, 12, 6)) == 0  # 隔兩天再跑
            assert [url.split("date=")[1][:8] for url in asked] == ["20241205", "20241206"]  # 只抓新的日子
        finally:
            (fetch_history.STOCKS_FILE, fetch_history.STOCKS_ALL_FILE, fetch_history.PRICES_DIR,
             fetch_history.START_DATE) = original


TESTS = [value for name, value in list(globals().items()) if name.startswith("test_") and callable(value)]

if __name__ == "__main__":
    failed = 0
    for test in TESTS:
        try:
            test()
            print(f"PASS  {test.__name__}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(TESTS) - failed}/{len(TESTS)} 個測試通過")
    raise SystemExit(1 if failed else 0)
