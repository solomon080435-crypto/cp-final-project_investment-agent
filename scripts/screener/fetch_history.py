"""從臺灣證券交易所抓台股的每日股價，存成 data/prices/<代號>.json（專題規範的固定格式）。

用法（在 stock_advisor 資料夾執行，Mac 和 Windows 指令一樣）：
    uv run python scripts/screener/fetch_history.py

要抓哪些股票：
- 有 data/stocks_all.json 時，抓裡面 market 是 "TW" 的股票（0050 + 0051 成分股，共 150 檔）。
- 沒有 stocks_all.json 時，抓 data/stocks.json 裡的股票（0050 的 50 檔）。

運作方式：
- 用證交所的「每日收盤行情」（MI_INDEX）：一個請求就拿到「某一天全部上市股票」的開高低收量，
  再挑出名單裡的股票。所以 50 檔和 150 檔的請求數一樣：從 2023-12-01 抓到今天，大約 790 個請求、40 分鐘以上。
  （如果改用「個股日成交資訊」一檔一個月地抓，150 檔 × 37 個月要 5500 個請求，很容易被證交所擋下。）
- 每次請求間隔至少 3 秒（規範）。被證交所擋下或連線失敗時，會先休息一段時間再重試，並自動放慢速度。
- 可以隨時中斷（Ctrl+C）再重跑：重跑時會從資料的最後一天接著抓。每天更新也是用同一個指令（scripts/update_daily.py）。
- 名單加了還沒有資料的新股票時，會從 2023-12-01 整段重抓一次，才能補齊新股票的歷史資料。
- 價格沒有調整除權息、減資（規範），所以除權息、減資的那天股價會「跳一下」。
"""

import json
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TypeVar

import truststore

ROOT = Path(__file__).resolve().parents[2]  # stock_advisor/（合併後在 scripts/screener/，往上兩層）
STOCKS_FILE = ROOT / "data" / "stocks.json"
STOCKS_ALL_FILE = ROOT / "data" / "stocks_all.json"
PRICES_DIR = ROOT / "data" / "prices"

START_DATE = date(2023, 12, 1)  # 資料從 2023-12-01 開始，大約三年
URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={day:%Y%m%d}&type=ALLBUT0999&response=json"
MIN_INTERVAL = 3.0  # 規範：每次請求間隔至少 3 秒
MAX_INTERVAL = 10.0  # 一直被擋時，最多放慢到 10 秒一個請求
COOL_DOWNS = (15, 30, 60, 120, 300)  # 同一個請求連續失敗時，依序休息幾秒再試（全部加起來約 9 分鐘）
SPEED_UP_AFTER = 30  # 連續成功這麼多次之後，把間隔縮短 0.5 秒（不會低於 3 秒）
SAVE_EVERY = 20  # 每抓幾天存一次檔（中斷或出錯時也會先存檔）
TIMEOUT = 60  # 一個請求最多等幾秒
NO_DATA = "沒有符合條件的資料"  # 證交所在「這天沒有開盤」時回的訊息
PRICE_FIELDS = ("開盤價", "最高價", "最低價", "收盤價")
HEADERS = {"User-Agent": "Mozilla/5.0 (NTU course project; technical_analysis)"}

# 用作業系統的憑證（Mac 的鑰匙圈、Windows 的憑證存放區）驗證 HTTPS。
# Python 內建的憑證有時驗不過證交所的網站，但我們不關掉驗證，而是改用系統的憑證。
SSL_CONTEXT = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

T = TypeVar("T")


class FetchError(Exception):
    """休息、重試好幾次之後，還是抓不到資料。"""


# ---------------------------------------------------------------------------
# 解析證交所的回傳資料（純函式，有測試）
# ---------------------------------------------------------------------------


def to_number(text: str) -> float | None:
    """去掉千分位逗號轉成數字：「1,035.00」→ 1035.0；沒有成交的「--」→ None。"""
    cleaned = text.replace(",", "").strip()
    if not cleaned or set(cleaned) == {"-"}:
        return None
    return float(cleaned)


def parse_day(payload: dict, codes: set[str], day: date) -> dict[str, dict]:
    """把一天的「每日收盤行情」轉成 {代號: 規範格式的一筆}，只留 codes 裡的股票。沒有開盤的日子回傳 {}。

    欄位用名稱找位置（不寫死第幾欄），證交所之後調整欄位也不會抓錯。
    回傳內容不是「OK」也不是「沒有資料」時丟 ValueError，交給呼叫端重試。
    """
    stat = str(payload.get("stat", ""))
    if stat != "OK":
        if NO_DATA in stat:
            return {}  # 這天沒有開盤（國定假日、颱風假）
        raise ValueError(f"證交所回傳：{stat or '（空白）'}")

    table = next((t for t in payload.get("tables", []) if "證券代號" in (t.get("fields") or [])), None)
    if table is None:
        raise ValueError("回傳裡找不到「每日收盤行情」表")
    fields = table["fields"]
    missing = [name for name in ("證券代號", "成交股數", *PRICE_FIELDS) if name not in fields]
    if missing:
        raise ValueError(f"證交所的欄位變了，找不到：{'、'.join(missing)}")
    col = {name: fields.index(name) for name in ("證券代號", "成交股數", *PRICE_FIELDS)}

    stamp = str(payload.get("date", ""))  # 例如 "20241202"
    iso = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}" if len(stamp) == 8 and stamp.isdigit() else day.isoformat()
    rows: dict[str, dict] = {}
    for raw in table.get("data", []):
        code = raw[col["證券代號"]].strip()
        if code not in codes:
            continue
        prices = [to_number(raw[col[name]]) for name in PRICE_FIELDS]
        if any(price is None for price in prices):
            continue  # 規範：無成交（價格為 "--"）的日子不存
        open_, high, low, close = prices
        rows[code] = {"date": iso, "open": open_, "high": high, "low": low, "close": close,
                      "volume": int(raw[col["成交股數"]].replace(",", ""))}  # 單位：股
    return rows


def weekdays_between(first: date, last: date) -> list[date]:
    """first 到 last（都包含）之間的星期一到五。週末證交所不開盤，不用問。"""
    return [first + timedelta(days=n) for n in range((last - first).days + 1)
            if (first + timedelta(days=n)).weekday() < 5]


def first_day_to_fetch(last_dates: dict[str, str | None]) -> date:
    """從哪一天開始抓：有任何一檔還沒有資料，就從 2023-12-01；否則從「資料裡最新的一天」的隔天。

    每一天的請求都會同時拿到全部股票，所以最新那天之前的日子都已經問過了。
    某一檔停止交易而落後時，再問一次舊的日子也補不到資料，所以不用從落後那檔的日期重抓。
    """
    if not last_dates or any(last is None for last in last_dates.values()):
        return START_DATE
    return date.fromisoformat(max(last for last in last_dates.values() if last)) + timedelta(days=1)


def describe(error: Exception, site: str = "證交所") -> str:
    """把錯誤轉成看得懂的中文。"""
    if isinstance(error, urllib.error.HTTPError):
        if error.code == 307 and site == "證交所":
            return "被證交所的安全機制暫時擋下（HTTP 307）"
        return f"{site}回應 HTTP {error.code}"
    if isinstance(error, json.JSONDecodeError):
        return f"{site}回傳的不是 JSON（可能是阻擋頁面）"
    if isinstance(error, ValueError):
        return f"回傳內容異常：{error}"
    return f"連線失敗：{error}"


# ---------------------------------------------------------------------------
# 網路請求：間隔至少 3 秒；被擋就休息、放慢
# ---------------------------------------------------------------------------


def http_get_json(url: str, headers: dict[str, str] = HEADERS) -> dict:
    """送出一個 GET 請求並解析 JSON。"""
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT, context=SSL_CONTEXT) as response:
        return json.loads(response.read().decode("utf-8"))


class PoliteClient:
    """對網站「有禮貌」的連線（證交所、Nasdaq 都用這個）。

    - 兩個請求之間至少間隔 interval 秒（一開始是 3 秒）。
    - 失敗（被擋、連線錯誤、回傳異常）時：休息 COOL_DOWNS 裡的秒數再試，並把間隔加 1 秒。
    - 連續成功 SPEED_UP_AFTER 次之後，間隔縮短 0.5 秒，但不會低於 3 秒。
    get_json、sleep、clock 可以換成假的，測試時就不用真的連網路、真的等。site 是錯誤訊息裡的網站名稱。
    """

    def __init__(self, get_json: Callable[[str], dict] = http_get_json,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 site: str = "證交所") -> None:
        self.interval = MIN_INTERVAL
        self.site = site
        self._get_json, self._sleep, self._clock = get_json, sleep, clock
        self._last_start: float | None = None
        self._successes = 0

    def fetch(self, url: str, parse: Callable[[dict], T]) -> T:
        """抓一個網址並用 parse 解析；全部重試都失敗時丟 FetchError。"""
        for attempt in range(len(COOL_DOWNS) + 1):
            self._wait_for_turn()
            try:
                result = parse(self._get_json(url))
            except (OSError, ValueError) as error:  # 連線失敗、逾時、HTTP 錯誤、回傳不是 JSON、內容異常
                self._successes = 0
                if attempt == len(COOL_DOWNS):
                    raise FetchError(describe(error, self.site)) from error
                self.interval = min(MAX_INTERVAL, self.interval + 1)
                print(f"\n    {describe(error, self.site)}：休息 {COOL_DOWNS[attempt]} 秒後重試，"
                      f"之後每個請求間隔 {self.interval:g} 秒", flush=True)
                self._sleep(COOL_DOWNS[attempt])
            else:
                self._successes += 1
                if self._successes >= SPEED_UP_AFTER and self.interval > MIN_INTERVAL:
                    self.interval = max(MIN_INTERVAL, self.interval - 0.5)
                    self._successes = 0
                return result
        raise AssertionError("unreachable")

    def _wait_for_turn(self) -> None:
        if self._last_start is not None:
            wait = self.interval - (self._clock() - self._last_start)
            if wait > 0:
                self._sleep(wait)
        self._last_start = self._clock()


# ---------------------------------------------------------------------------
# 讀寫檔案
# ---------------------------------------------------------------------------


def load_tw_stocks() -> list[dict]:
    """要抓的台股名單：有 stocks_all.json 就用裡面 market 是 "TW" 的股票，沒有就用 stocks.json（0050）。"""
    if STOCKS_ALL_FILE.exists():
        stocks = json.loads(STOCKS_ALL_FILE.read_text(encoding="utf-8"))
        return [stock for stock in stocks if stock.get("market", "TW") == "TW"]
    return json.loads(STOCKS_FILE.read_text(encoding="utf-8"))


def load_book(codes: list[str]) -> dict[str, dict[str, dict]]:
    """讀進已經有的資料：{代號: {日期: 一筆}}。"""
    book: dict[str, dict[str, dict]] = {}
    for code in codes:
        path = PRICES_DIR / f"{code}.json"
        rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        book[code] = {row["date"]: row for row in rows}
    return book


def save_book(book: dict[str, dict[str, dict]]) -> None:
    """每檔存成日期由舊到新、不重複的 list。先寫暫存檔再改名，寫到一半被中斷也不會弄壞原本的檔案。"""
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    for code, by_date in book.items():
        if not by_date:
            continue
        rows = [by_date[day] for day in sorted(by_date)]
        path = PRICES_DIR / f"{code}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=0), encoding="utf-8")
        temporary.replace(path)


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------


def taiwan_today() -> date:
    """台灣（UTC+8）的今天，不管電腦設在哪個時區（合併時新增，2026-12-13）。"""
    return (datetime.now(timezone.utc) + timedelta(hours=8)).date()


def run(client: PoliteClient | None = None, today: date | None = None) -> int:
    client = client or PoliteClient()
    today = today or taiwan_today()
    names = {stock["code"]: stock["name"] for stock in load_tw_stocks()}
    codes = list(names)
    book = load_book(codes)

    start = first_day_to_fetch({code: max(book[code], default=None) for code in codes})
    days = weekdays_between(start, today)
    if not days:
        print("資料已經是最新的，不用抓。")
        return 0
    print(f"要抓 {days[0]} 到 {days[-1]}，共 {len(days)} 個平日（一天一個請求，休市日會自動跳過），"
          f"大約需要 {len(days) * (MIN_INTERVAL + 0.5) / 60:.0f} 分鐘以上。")
    print("每個點是一個交易日，- 是休市日。可以隨時按 Ctrl+C 中斷，重跑會接著抓。\n")

    code_set = set(codes)
    month, trading_days, status = "", 0, 0
    try:
        for index, day in enumerate(days, start=1):
            if f"{day:%Y-%m}" != month:  # 換月份就換一行
                if month:
                    print(f"  {trading_days} 個交易日")
                month, trading_days = f"{day:%Y-%m}", 0
                print(f"{month} ", end="", flush=True)
            rows = client.fetch(URL.format(day=day), lambda payload, d=day: parse_day(payload, code_set, d))
            for code, row in rows.items():
                book[code][row["date"]] = row
            trading_days += bool(rows)
            print("." if rows else "-", end="", flush=True)
            if index % SAVE_EVERY == 0:
                save_book(book)
        print(f"  {trading_days} 個交易日")
    except KeyboardInterrupt:
        print("\n\n已中斷。抓到的資料都存好了，下次執行同一個指令會從中斷的地方接著抓。")
        status = 130
    except FetchError as error:
        print(f"\n\n休息、重試好幾次還是失敗：{error}")
        print("抓到的資料都存好了。請過 20～30 分鐘再執行同一個指令，會從中斷的地方接著抓。"
              "如果錯誤訊息有 CERTIFICATE_VERIFY_FAILED，請把整段訊息貼給組員或助教。")
        status = 1
    finally:
        save_book(book)
    if status:
        return status

    print_summary(book, names)
    return 0


def print_summary(book: dict[str, dict[str, dict]], names: dict[str, str]) -> None:
    """抓完之後檢查一下：最新日期、哪幾檔落後、哪幾檔完全沒有資料（代號可能打錯）。"""
    latest = max((max(by_date) for by_date in book.values() if by_date), default=None)
    empty = [code for code, by_date in book.items() if not by_date]
    behind = [code for code, by_date in book.items() if by_date and max(by_date) != latest]
    a_month_later = (START_DATE + timedelta(days=31)).isoformat()
    late_start = [code for code, by_date in book.items() if by_date and min(by_date) > a_month_later]
    print(f"\n全部完成：{len(book) - len(empty)} 檔有資料，最新資料日期 {latest}。")
    if behind:
        print("最新資料不是這天（可能暫停交易）：" + "、".join(f"{c} {names[c]}（到 {max(book[c])}）" for c in behind))
    if late_start:
        listed = "、".join(f"{c} {names[c]}（{min(book[c])} 起）" for c in late_start)
        print(f"{START_DATE} 之後才上市，資料從上市日開始：{listed}")
    if empty:
        print("在證交所的每日收盤行情裡完全找不到（請檢查名單裡的代號，上櫃股票不在證交所）："
              + "、".join(f"{c} {names[c]}" for c in empty))


def main() -> int:
    return run()


if __name__ == "__main__":
    sys.exit(main())
