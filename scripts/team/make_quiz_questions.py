"""產生批次測驗的題目表（題目在跑之前就由程式決定，不讓 LLM 挑）。

    uv run scripts/team/make_quiz_questions.py            # → data/quiz_questions/eval_2026.csv

設計：
- 12 檔不同產業的 0050 大型股 × 2026-05-08 到 2026-11-06 每週五（27 個結束日）＝ 324 題。
- 結束日都在模型知識截止參考日（2026-04-28）之後；最後一個結束日之後仍有 20 個交易日的股價可以對答案。
- 開始日＝結束日前 11 天（前一週的星期一），新聞約兩週。
- 順序用固定亂數打亂：中途停下來時，已跑的題目也會平均分散在各檔股票與各個日期。
"""

import csv
import random
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "quiz_questions" / "eval_2026.csv"

# 半導體、電子代工、IC 設計、電源、伺服器、封測、金融×3、電信、塑化、鋼鐵、航運
STOCKS = ["2330", "2317", "2454", "2308", "2382", "3711", "2881", "2882", "2891", "2412", "1301", "2603"]
FIRST_END = date(2026, 5, 8)
LAST_END = date(2026, 11, 6)
NEWS_DAYS_BEFORE = 11
SEED = 2026


def main() -> None:
    ends = []
    day = FIRST_END
    while day <= LAST_END:
        ends.append(day)
        day += timedelta(days=7)
    rows = [{"stock": s, "start": (e - timedelta(days=NEWS_DAYS_BEFORE)).strftime("%Y%m%d"),
             "end": e.strftime("%Y%m%d"), "question": ""} for e in ends for s in STOCKS]
    random.Random(SEED).shuffle(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stock", "start", "end", "question"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(STOCKS)} 檔 × {len(ends)} 個結束日 = {len(rows)} 題 → {OUT}")


if __name__ == "__main__":
    main()
