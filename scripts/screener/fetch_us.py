"""從 Nasdaq 網站抓美股的每日股價，存成 data/prices/<代號>.json（跟台股同一個格式）。

用法（在 stock_advisor 資料夾執行，Mac 和 Windows 指令一樣）：
    uv run python scripts/screener/fetch_us.py

要抓哪些股票：data/stocks_all.json 裡 market 是 "US" 的股票（S&P 100 成分股，101 檔）。

運作方式：
- 一檔一個請求，每次都抓「2023-12-01 到今天」整段，再跟舊檔合併。101 個請求、間隔至少 3 秒，大約 6～8 分鐘。
  每次整段重抓的原因：Nasdaq 的價格有調整「股票分割」，之後如果有股票分割，
  舊的日子也會換成調整後的價格，前後才對得起來。
- 價格單位是美元，成交量單位是股（跟台股一樣）。
- 價格「有」調整股票分割（例如 NVDA 2024/6/10 起 1 股拆成 10 股），「沒有」調整股利。台股資料兩種都沒有調整。
- 日期是美國當地的交易日。美股收盤是台灣時間清晨 4～5 點，所以在台灣白天跑，最新只會到美國的前一個交易日。
- 被擋或連線失敗時，跟台股一樣會休息、重試、放慢速度。可以隨時中斷（Ctrl+C），重跑會整段重抓。
"""

import json
import sys
from datetime import date, datetime, timedelta

from fetch_history import (
    HEADERS,
    PRICES_DIR,
    STOCKS_ALL_FILE,
    FetchError,
    PoliteClient,
    http_get_json,
    taiwan_today,
)

START_DATE = date(2023, 12, 1)  # 跟台股一樣從 2023-12-01 開始
URL = ("https://api.nasdaq.com/api/quote/{ticker}/historical"
       "?assetclass=stocks&fromdate={start}&todate={end}&limit=9999")
US_HEADERS = {**HEADERS, "Accept": "application/json"}


class NotFound(Exception):
    """Nasdaq 說沒有這個代號，或是沒有任何資料。不是暫時的問題，所以不重試。"""


# ---------------------------------------------------------------------------
# 解析 Nasdaq 的回傳資料（純函式，有測試）
# ---------------------------------------------------------------------------


def to_price(text: object) -> float | None:
    """去掉錢字號和千分位逗號轉成數字：「$1,035.50」→ 1035.5；「N/A」或空白 → None。"""
    cleaned = str(text).replace("$", "").replace(",", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_history(payload: dict) -> list[dict]:
    """把 Nasdaq 的歷史股價轉成規範格式的 list，日期由舊到新。

    Nasdaq 的格式：{"data": {"tradesTable": {"rows": [{"date": "12/09/2026", "close": "$278.78",
    "volume": "41,120,112", "open": "$277.35", "high": "$279.92", "low": "$276.20"}, ...]}}, "status": {...}}
    代號不存在 → NotFound（不重試）；其他異常 → ValueError（交給 PoliteClient 重試）。
    """
    status = payload.get("status") or {}
    if status.get("rCode") != 200:
        messages = [str(item.get("errorMessage", "")) for item in (status.get("bCodeMessage") or [])]
        if any("not exist" in message.lower() for message in messages):
            raise NotFound("Nasdaq 找不到這個代號")
        raise ValueError(f"Nasdaq 回傳錯誤：{'、'.join(messages) or status}")

    rows: dict[str, dict] = {}
    for raw in ((payload.get("data") or {}).get("tradesTable") or {}).get("rows") or []:
        prices = [to_price(raw.get(key)) for key in ("open", "high", "low", "close")]
        volume = str(raw.get("volume", "")).replace(",", "").strip()
        if any(price is None for price in prices) or not volume.isdigit():
            continue  # 沒有成交的日子不存（跟台股一樣）
        open_, high, low, close = prices
        day = datetime.strptime(str(raw.get("date", "")).strip(), "%m/%d/%Y").date().isoformat()
        rows[day] = {"date": day, "open": open_, "high": high, "low": low, "close": close, "volume": int(volume)}
    if not rows:
        raise NotFound("Nasdaq 沒有回傳任何股價")
    return [rows[day] for day in sorted(rows)]


# ---------------------------------------------------------------------------
# 讀寫檔案
# ---------------------------------------------------------------------------


def load_us_stocks() -> list[dict]:
    """stocks_all.json 裡 market 是 "US" 的股票。"""
    if not STOCKS_ALL_FILE.exists():
        return []
    stocks = json.loads(STOCKS_ALL_FILE.read_text(encoding="utf-8"))
    return [stock for stock in stocks if stock.get("market") == "US"]


def merge_and_save(ticker: str, rows: list[dict]) -> list[dict]:
    """新抓到的日子蓋過舊檔的同一天，舊檔有、這次沒抓到的日子保留，存成日期由舊到新的 list。"""
    PRICES_DIR.mkdir(parents=True, exist_ok=True)
    path = PRICES_DIR / f"{ticker}.json"
    by_date = {row["date"]: row for row in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    by_date.update({row["date"]: row for row in rows})
    merged = [by_date[day] for day in sorted(by_date)]
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(merged, ensure_ascii=False, indent=0), encoding="utf-8")
    temporary.replace(path)
    return merged


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------


def run(client: PoliteClient | None = None, today: date | None = None) -> int:
    client = client or PoliteClient(get_json=lambda url: http_get_json(url, US_HEADERS), site="Nasdaq")
    today = today or taiwan_today()  # 台灣日期一定 ≥ 美國日期，當作查詢的結束日沒問題
    stocks = load_us_stocks()
    if not stocks:
        print('data/stocks_all.json 不存在，或裡面沒有美股（market 是 "US"），不用抓。')
        return 0
    print(f"要抓 {len(stocks)} 檔美股，{START_DATE} 到 {today}，一檔一個請求，"
          f"大約需要 {len(stocks) * 3.5 / 60:.0f} 分鐘以上。")
    print("每個點是一檔，x 是找不到。可以隨時按 Ctrl+C 中斷，重跑會整段重抓。\n")

    saved: dict[str, list[dict]] = {}
    not_found: list[str] = []
    try:
        for index, stock in enumerate(stocks, start=1):
            ticker = stock["code"]
            url = URL.format(ticker=ticker, start=START_DATE, end=today)
            try:
                rows = client.fetch(url, parse_history)
            except NotFound as error:
                not_found.append(f"{ticker} {stock['name']}（{error}）")
                print("x", end="", flush=True)
                continue
            saved[ticker] = merge_and_save(ticker, rows)
            print(".", end="", flush=True)
            if index % 20 == 0 or index == len(stocks):
                print(f" {index}/{len(stocks)}", flush=True)
    except KeyboardInterrupt:
        print(f"\n\n已中斷。已經抓完的 {len(saved)} 檔都存好了；重跑同一個指令會整段重抓。")
        return 130
    except FetchError as error:
        print(f"\n\n休息、重試好幾次還是失敗：{error}")
        print(f"已經抓完的 {len(saved)} 檔都存好了。請過 20～30 分鐘再執行同一個指令。"
              "如果錯誤訊息有 CERTIFICATE_VERIFY_FAILED，請把整段訊息貼給組員或助教。")
        return 1

    print_summary(saved, {stock["code"]: stock["name"] for stock in stocks}, not_found)
    return 0


def print_summary(saved: dict[str, list[dict]], names: dict[str, str], not_found: list[str]) -> None:
    """抓完之後檢查一下：最新日期、哪幾檔落後、哪幾檔比較晚上市、哪幾檔找不到。"""
    latest = max((rows[-1]["date"] for rows in saved.values()), default=None)
    behind = [ticker for ticker, rows in saved.items() if rows[-1]["date"] != latest]
    a_month_later = (START_DATE + timedelta(days=31)).isoformat()
    late_start = [ticker for ticker, rows in saved.items() if rows[0]["date"] > a_month_later]
    print(f"\n全部完成：{len(saved)} 檔有資料，最新資料日期 {latest}（美國時間）。")
    if behind:
        print("最新資料不是這天（可能暫停交易或下市）："
              + "、".join(f"{t} {names[t]}（到 {saved[t][-1]['date']}）" for t in behind))
    if late_start:
        print(f"{START_DATE} 之後才上市，資料從上市日開始："
              + "、".join(f"{t} {names[t]}（{saved[t][0]['date']} 起）" for t in late_start))
    if not_found:
        print("找不到（請檢查 stocks_all.json 的代號，例如波克夏要寫 BRK.B）：" + "、".join(not_found))


def main() -> int:
    return run()


if __name__ == "__main__":
    sys.exit(main())
