"""每一種不用模型的訊號各自猜 324 題，算命中率，和「永遠猜漲」、Agent 比較（只用價格檔，不呼叫任何 API）。

訊號：src/technical_analysis/signals.py 的 11 個教科書訊號，加上 backtest_baseline.py 算好的型態多數決與回測篩選。
每題只用截止日（含）以前的價格；計分用截止日後第 1、5、20 個交易日的實際漲跌（漲跌 0 不計）。

用法：uv run scripts/team/signal_baseline.py
輸出：data/quiz_results/signal_baseline.csv（每題每個訊號的讀法）和畫面上的表格。
"""

import csv
import math
import sys
from pathlib import Path

from quiz_mode.answer_key import actual_moves
from quiz_mode.batch import _finished, latest_rows
from technical_analysis import data as D
from technical_analysis.signals import DESCRIPTIONS, compute_signals

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data" / "quiz_questions" / "eval_2026.csv"
RESULTS = ROOT / "data" / "quiz_results"
PATTERN_CSV = RESULTS / "backtest_baseline.csv"
OUT_CSV = RESULTS / "signal_baseline.csv"
DAYS = (1, 5, 20)
AGENTS = {"agent_nvidia": "eval_2026_results.csv", "agent_gemini": "eval_2026_results_gemini.csv",
          "agent_newsonly": "eval_2026_results_gemini_newsonly.csv"}


def iso(day: str) -> str:
    """題目檔是 20260703、價格檔是 2026-07-03；不統一的話字串比較會讓之後的價格混進來。"""
    day = day.strip()
    return day if "-" in day else f"{day[:4]}-{day[4:6]}-{day[6:8]}"


def hit(pred: str, ch) -> bool | None:
    if pred not in ("偏多", "偏空") or ch in (None, "") or float(ch) == 0:
        return None
    return (pred == "偏多") == (float(ch) > 0)


def p_above_half(k: int, n: int) -> float:
    """單尾二項檢定：命中 k/n 以上只靠運氣（50%）的機率。"""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def p_paired(a_win: int, b_win: int) -> float:
    """配對比較（McNemar 精確檢定，雙尾）：只看兩邊一對一錯的題目。"""
    n = a_win + b_win
    if n == 0:
        return 1.0
    k = max(a_win, b_win)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


def load_agent(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        return {}
    rows = latest_rows(list(csv.DictReader(open(path, encoding="utf-8-sig"))))
    return {(r["input_stock"], r["input_end"]): r["direction"] for r in rows if _finished(r) and not r["error"]}


def main():
    qs = list(csv.DictReader(open(QUESTIONS, encoding="utf-8-sig")))
    pattern = {}
    if PATTERN_CSV.exists():
        for r in csv.DictReader(open(PATTERN_CSV, encoding="utf-8-sig")):
            pattern[(r["stock"], r["end"])] = r
    agents = {k: load_agent(v) for k, v in AGENTS.items()}

    rows = []
    for q in qs:
        code, cut = q["stock"], iso(q["end"])
        D.set_price_cutoff(cut)
        try:
            p = D.get_prices(code, refresh=False, log=lambda s: None)
        finally:
            D.set_price_cutoff(None)
        assert p[-1]["date"] <= cut, (code, cut, p[-1]["date"])  # 防洩漏檢查
        sig = compute_signals(p)
        moves = {m["days"]: m["change_pct"] for m in actual_moves(code, cut).get("moves", [])}
        row = {"stock": code, "end": cut, **{f"change_{d}d": moves.get(d) for d in DAYS}}
        row.update({k: v["direction"] for k, v in sig.items()})
        row["always_up"] = "偏多"
        pr = pattern.get((code, cut), {})
        row["pattern_vote"] = pr.get("pattern_vote", "")
        for d in DAYS:
            row[f"bt_loose_{d}d"] = pr.get(f"loose_{d}d", "")
            row[f"bt_strict_{d}d"] = pr.get(f"strict_{d}d", "")
        for k, a in agents.items():
            row[k] = a.get((code, q["end"]), "")
        rows.append(row)

    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    labels = {"always_up": "永遠猜漲（基準）", **{k: f"{k}：{v}" for k, v in DESCRIPTIONS.items()},
              "pattern_vote": "型態多數決（detect_pattern）", "bt_loose": "型態＋回測篩選（寬鬆）",
              "bt_strict": "型態＋回測篩選（嚴格）", "agent_nvidia": "Agent（NVIDIA 向量）",
              "agent_gemini": "Agent（Gemini 向量）", "agent_newsonly": "Agent 只有新聞（Gemini）"}

    def guess(r, key, d):
        return r[f"{key}_{d}d"] if key in ("bt_loose", "bt_strict") else r[key]

    print(f"{len(rows)} 題（每格：命中/有猜的題數、命中率、p＝只靠運氣達到的機率；"
          "vs 漲＝同一批題目和永遠猜漲比，正數表示比較好）\n")
    for d in DAYS:
        print(f"== {d} 個交易日後")
        for key, lab in labels.items():
            h = [(hit(guess(r, key, d), r[f"change_{d}d"]), hit("偏多", r[f"change_{d}d"])) for r in rows]
            h = [(a, b) for a, b in h if a is not None]
            if not h:
                continue
            k = sum(a for a, _ in h)
            n = len(h)
            a_win = sum(1 for a, b in h if a and not b)
            b_win = sum(1 for a, b in h if b and not a)
            base = sum(b for _, b in h) / n
            extra = "" if key == "always_up" else f"  vs 漲 {k / n - base:+.0%}（p={p_paired(a_win, b_win):.2f}）"
            print(f"  {lab:<44} {k:>3}/{n:<3} {k / n:5.0%}  p={p_above_half(k, n):.2f}{extra}")
        print()
    print(f"每題的讀法存在 {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
