"""不用 API key：直接用真實資料呼叫 screen_stock，印出參數和結果。

    uv run stock-screener-try                                   跑下面 8 個範例
    uv run stock-screener-try codes=US rsi_max=30               用自己的參數跑一次（參數名稱見 tools_screen.py）
    uv run stock-screener-try codes=2330,NVDA sort_by=rsi       好幾檔用逗號隔開，不要空格
"""

import json
import sys

from pydantic import ValidationError

from stock_screener.show import print_tool_result
from stock_screener.tools_screen import screen_stock

EXAMPLES = [
    ("台股（沒指定就是 150 檔）：站上月線、今天量比 1.5 以上，量比大的排前面",
     {"above_ma": 20, "volume_ratio_min": 1.5, "sort_by": "volume_ratio", "top_n": 5}),
    ("0051：近一個月跌最多的 5 檔（排行，不設條件）", {"codes": "0051", "ascending": True, "top_n": 5}),
    ("美股：近一個月漲最多的 5 檔", {"codes": "US", "top_n": 5}),
    ("美股：一股 100 美元以內、站上季線", {"codes": "US", "price_max": 100, "above_ma": 60, "top_n": 5}),
    ("台股＋美股：創近 60 日新高", {"codes": "ALL", "new_high_days": 60, "top_n": 5}),
    ("自選股：代號、名稱、小寫英文都可以，依 RSI 排序",
     {"codes": ["2330", "鴻海", "nvda", "brk-b"], "sort_by": "rsi"}),
    ("台股：跌破年線（注意說明裡哪些股票因為除權、拆股被排除）", {"below_ma": 240, "top_n": 5}),
    ("錯誤示範：台股和美股一起比價格（工具應該要擋下來）", {"codes": "ALL", "price_max": 100}),
]


def run(title: str, args: dict) -> None:
    print(f"\n【{title}】")
    print(f"→ screen_stock({json.dumps(args, ensure_ascii=False)})")
    try:
        result = screen_stock.invoke(args)
    except ValidationError as error:  # 參數型別不對（Agent 裡這個錯誤會交回給模型，讓它自己修正）
        problems = "；".join(f"{'.'.join(map(str, item['loc']))}：{item['msg']}" for item in error.errors())
        print(f"   ✗ 參數不對：{problems}")
        return
    print_tool_result(result)


def parse_args(words: list[str]) -> dict:
    """把 codes=US rsi_max=30 轉成 {"codes": "US", "rsi_max": 30}。數字、true/false 會自動轉換，codes 一律當文字。"""
    args = {}
    for word in words:
        key, sep, value = word.partition("=")
        if not sep or not key:
            raise ValueError(f"「{word}」要寫成 名稱=值，例如 rsi_max=30")
        try:
            args[key] = value if key == "codes" else json.loads(value)
        except json.JSONDecodeError:
            args[key] = value  # 不是數字或 true/false，就當文字，例如 sort_by=rsi
    return args


def main() -> None:
    if len(sys.argv) > 1:
        try:
            args = parse_args(sys.argv[1:])
        except ValueError as error:
            print(f"參數格式不對：{error}")
            return
        run("自己的參數", args)
        return
    for number, (title, args) in enumerate(EXAMPLES, start=1):
        run(f"範例 {number}　{title}", args)


if __name__ == "__main__":
    main()
