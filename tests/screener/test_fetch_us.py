"""fetch_us.py 的測試：用 Nasdaq 真實回傳的資料格式，確認轉換、找不到代號、合併存檔都正確。不會連網路。

在 stock_advisor 資料夾執行（Mac、Windows 指令一樣）：
    uv run python tests/screener/test_fetch_us.py
"""

import json
import sys
import tempfile
import traceback
import urllib.error
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "screener"))

import fetch_history  # noqa: E402
import fetch_us  # noqa: E402
from fetch_history import PoliteClient, describe  # noqa: E402
from fetch_us import NotFound, parse_history, to_price  # noqa: E402

# Nasdaq 真實回傳的格式（AAPL，只留幾列；新的日子在前面）
SAMPLE = {
    "data": {"symbol": "AAPL", "totalRecords": 4, "tradesTable": {"asOf": None, "headers": {}, "rows": [
        {"date": "12/09/2026", "close": "$352.27", "volume": "31,715,300", "open": "$353.56", "high": "$353.85",
         "low": "$348.14"},
        {"date": "12/08/2026", "close": "$354.05", "volume": "38,083,150", "open": "$350.63", "high": "$354.70",
         "low": "$348.16"},
        {"date": "12/05/2026", "close": "N/A", "volume": "N/A", "open": "N/A", "high": "N/A", "low": "N/A"},
        {"date": "12/01/2023", "close": "$191.24", "volume": "45,704,820", "open": "$190.33", "high": "$191.56",
         "low": "$189.4511"},
    ]}},
    "message": None,
    "status": {"rCode": 200, "bCodeMessage": None, "developerMessage": None},
}
NOT_EXIST = {"data": None, "message": None, "status": {
    "rCode": 400, "bCodeMessage": [{"code": 1001, "errorMessage": "Symbol not exists."}], "developerMessage": None}}


def test_prices_without_dollar_signs():
    assert to_price("$1,035.50") == 1035.5
    assert to_price("$187.4511") == 187.4511
    assert to_price("N/A") is None and to_price("") is None and to_price(None) is None


def test_parse_history_matches_the_spec_format():
    rows = parse_history(SAMPLE)
    assert rows == [  # 日期由舊到新、ISO 格式；沒有成交（N/A）的日子不存
        {"date": "2023-12-01", "open": 190.33, "high": 191.56, "low": 189.4511, "close": 191.24, "volume": 45704820},
        {"date": "2026-12-08", "open": 350.63, "high": 354.7, "low": 348.16, "close": 354.05, "volume": 38083150},
        {"date": "2026-12-09", "open": 353.56, "high": 353.85, "low": 348.14, "close": 352.27, "volume": 31715300},
    ]
    assert all(isinstance(row["volume"], int) and isinstance(row["close"], float) for row in rows)


def test_unknown_symbol_is_not_retried():
    for payload in (NOT_EXIST, {"status": {"rCode": 200}, "data": {"tradesTable": {"rows": []}}}):
        try:
            parse_history(payload)
        except NotFound:
            continue
        raise AssertionError(f"應該要丟 NotFound：{payload}")


def test_other_errors_are_retried():
    try:
        parse_history({"status": {"rCode": 500, "bCodeMessage": [{"errorMessage": "Server busy"}]}})
    except ValueError as error:
        assert "Server busy" in str(error)
        return
    raise AssertionError("應該要丟 ValueError")


def test_error_messages_name_the_site():
    blocked = urllib.error.HTTPError("https://api.nasdaq.com/", 403, "Forbidden", None, None)
    assert describe(blocked, "Nasdaq") == "Nasdaq回應 HTTP 403"
    assert "安全機制" in describe(urllib.error.HTTPError("u", 307, "Temporary Redirect", None, None))  # 證交所不變


def test_run_saves_merges_and_reports_unknown_codes():
    """用假的 Nasdaq 跑一次 run()：只抓美股、找不到的代號跳過、舊檔裡這次沒抓到的日子保留。"""
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder) / "data"
        (data / "prices").mkdir(parents=True)
        (data / "stocks_all.json").write_text(json.dumps([
            {"code": "2330", "name": "台積電", "market": "TW", "group": "0050"},
            {"code": "AAPL", "name": "Apple", "market": "US", "group": "SP100"},
            {"code": "ZZZZ", "name": "打錯的代號", "market": "US", "group": "SP100"},
        ]), encoding="utf-8")
        old_row = {"date": "2023-11-30", "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1}
        (data / "prices" / "AAPL.json").write_text(json.dumps([old_row]), encoding="utf-8")
        original = fetch_us.STOCKS_ALL_FILE, fetch_us.PRICES_DIR
        fetch_us.STOCKS_ALL_FILE, fetch_us.PRICES_DIR = data / "stocks_all.json", data / "prices"
        asked: list[str] = []

        def fake_nasdaq(url: str) -> dict:
            asked.append(url)
            return SAMPLE if "/AAPL/" in url else NOT_EXIST

        try:
            client = PoliteClient(get_json=fake_nasdaq, sleep=lambda s: None, clock=lambda: 0.0, site="Nasdaq")
            assert fetch_us.run(client, today=date(2026, 12, 10)) == 0
            assert len(asked) == 2 and all("fromdate=2023-12-01&todate=2026-12-10" in url for url in asked)
            saved = json.loads((data / "prices" / "AAPL.json").read_text(encoding="utf-8"))
            assert [row["date"] for row in saved] == ["2023-11-30", "2023-12-01", "2026-12-08", "2026-12-09"]
            assert not (data / "prices" / "ZZZZ.json").exists() and not (data / "prices" / "2330.json").exists()
        finally:
            fetch_us.STOCKS_ALL_FILE, fetch_us.PRICES_DIR = original


def test_taiwan_script_takes_only_taiwan_stocks():
    with tempfile.TemporaryDirectory() as folder:
        data = Path(folder)
        (data / "stocks.json").write_text(json.dumps([{"code": "2330", "name": "台積電"}]), encoding="utf-8")
        original = fetch_history.STOCKS_FILE, fetch_history.STOCKS_ALL_FILE
        fetch_history.STOCKS_FILE, fetch_history.STOCKS_ALL_FILE = data / "stocks.json", data / "stocks_all.json"
        try:
            assert [s["code"] for s in fetch_history.load_tw_stocks()] == ["2330"]  # 沒有 stocks_all.json → 0050
            (data / "stocks_all.json").write_text(json.dumps([
                {"code": "2330", "name": "台積電", "market": "TW", "group": "0050"},
                {"code": "2449", "name": "京元電子", "market": "TW", "group": "0051"},
                {"code": "AAPL", "name": "Apple", "market": "US", "group": "SP100"},
            ]), encoding="utf-8")
            assert [s["code"] for s in fetch_history.load_tw_stocks()] == ["2330", "2449"]  # 美股不歸證交所
        finally:
            fetch_history.STOCKS_FILE, fetch_history.STOCKS_ALL_FILE = original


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
