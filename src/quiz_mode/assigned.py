"""題目由程式決定：檢查股票與日期、產生固定的問題。

終端機（stock-advisor --quiz ... --stock）、批次測驗（quiz-batch）、網頁「開始測驗」按鈕、聊天中的 run_quiz 工具都用這裡，
所以股票、期間、問題都不會經過聊天的 LLM 改寫。測驗 Agent 只負責回答，計分用的股票與日期也來自這裡。
"""

from datetime import datetime, timedelta, timezone

from news_research.config import knowledge_cutoff
from quiz_mode.session import parse_range
from stock_screener import data as screener_data
from technical_analysis import data as pattern_data

TAIWAN = timezone(timedelta(hours=8))


def normalize_day(value: str) -> str:
    return str(value).strip().replace("-", "").replace("/", "").replace(".", "")


def resolve_stock(stock: str) -> tuple[str, str]:
    """回傳 (代號, 名稱)；找不到丟 ValueError。"""
    text = str(stock).strip()
    if not text:
        raise ValueError("stock 不能空白，請填股票代號或名稱，例如 2330、台積電、NVDA。")
    if text.isascii() and text.isalpha():
        code = text.upper()
        try:
            screener_data.load_prices(code)
        except FileNotFoundError:
            raise ValueError(f"找不到美股 {code} 的股價資料（只有 S&P 100）。") from None
        return code, code
    try:
        code = pattern_data.resolve(text)
    except pattern_data.DataError as error:
        raise ValueError(f"找不到股票「{text}」：{error}") from None
    return code, pattern_data.stock_name(code) or code


def validate(stock: str, start: str, end: str) -> dict:
    """檢查股票與日期；不對就丟 ValueError，訊息說明怎麼改。"""
    code, name = resolve_stock(stock)
    try:
        end_day = datetime.strptime(normalize_day(end), "%Y%m%d").date()
        datetime.strptime(normalize_day(start), "%Y%m%d")
    except ValueError:
        raise ValueError("日期格式不對。start、end 請填 YYYYMMDD，例如 start=20261020、end=20261030。") from None
    today = datetime.now(TAIWAN).date()
    if end_day >= today:
        raise ValueError(f"end 必須早於今天（{today}），測驗要能用之後的股價對答案。")
    range_text = f"{normalize_day(start)}~{normalize_day(end)}"
    try:
        parse_range(range_text)
    except ValueError as error:
        raise ValueError(f"期間不對（{error}）：start 要早於或等於 end，期間最長一年。") from None
    notes = []
    if end_day < knowledge_cutoff():
        notes.append(f"結束日早於模型知識截止參考日 {knowledge_cutoff()}：模型可能已經知道結果，這題不適合用來證明準確率。")
    return {"code": code, "name": name, "range": range_text, "notes": notes}


def standard_question(code: str, name: str) -> str:
    """批次測驗每一題都用同一句問題，結果才能互相比較。"""
    label = f"{name}（{code}）" if name and name != code else code
    return f"{label}接下來一個月會漲還是跌？請先用工具查新聞和技術面再預測。"


def question_for(checked: dict, question: str = "") -> str:
    """沒給問題就用標準問題；自訂問題一定要提到指定的股票。"""
    text = (question or "").strip()
    if not text:
        return standard_question(checked["code"], checked["name"])
    if checked["code"] not in text and checked["name"] not in text:
        text = f"{checked['name']}（{checked['code']}）：{text}"
    return text
