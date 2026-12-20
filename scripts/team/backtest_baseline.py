"""不用模型的對照組：型態 + 回測篩選，跑完 324 題，跟 Agent 和簡單猜法比較。

做法（全部只用價格檔，不呼叫任何 API）：
1. 每個截止日，只用截止日以前的價格，算出 0050 成分股所有型態的回測結果
   （跟測驗模式裡的 backtest_pattern 相同），存成 data/backtest_by_cutoff/<日期>.json。
2. 每一題：在截止日用型態偵測找出這檔股票最近 120 個交易日的型態（跟 Agent 預設相同）。
3. 三種不用模型的猜法：
   - 型態多數決：偏多型態比偏空多就猜漲，反之猜跌，一樣多就不猜。
   - 回測篩選（嚴格）：只留下回測結論是「穩定」的型態（訓練期、驗證期都比基準多 1% 以上），再多數決。
   - 回測篩選（寬鬆）：只留下整段歷史 edge > 0 且樣本 ≥ 30 的型態，再多數決。
   另外加上「前 20 天漲就猜漲」（動能）和「永遠猜漲」。
4. 用截止日後第 1、5、20 個交易日的實際漲跌計分；有 Agent 結果的題目另外做同題比較。

用法：uv run scripts/team/backtest_baseline.py
輸出：data/quiz_results/backtest_baseline.csv（每題一列）和畫面上的摘要。
"""

import csv
import json
import sys
from pathlib import Path

from quiz_mode.answer_key import actual_moves
from technical_analysis import data as D
from technical_analysis import tools_pattern as T
from technical_analysis.backtest import HORIZONS as BT_HORIZONS
from technical_analysis.backtest import SPLIT, all_codes, events, stats
from technical_analysis.tools_backtest import MIN_N, _verdict

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data" / "quiz_questions" / "eval_2026.csv"
RESULTS = ROOT / "data" / "quiz_results" / "eval_2026_results.csv"
OUT_DIR = ROOT / "data" / "backtest_by_cutoff"
OUT_CSV = ROOT / "data" / "quiz_results" / "backtest_baseline.csv"
LOOKBACK = 120
SCORE_DAYS = (1, 5, 20)
VERDICT_H = {1: 5, 5: 5, 20: 20}  # 計 1 天的分數時用 5 天的回測（回測沒有 1 天）


def quiet(*_):
    pass


def full_history(codes):
    """每檔股票只算一次型態事件（每一天的偵測只看當天以前的資料，所以截到哪一天都一樣）。"""
    hist = {}
    for i, c in enumerate(codes, 1):
        p = D.get_prices(c, refresh=False, log=quiet)
        hist[c] = {"dates": [x["date"] for x in p], "close": [x["close"] for x in p], "events": events(p)}
        print(f"\r  型態事件 {i}/{len(codes)}", end="", flush=True)
    print()
    return hist


def table_at(hist, cutoff):
    """只用 cutoff 以前的資料：事件要在 cutoff 以前，結果要在 cutoff 以前就看得到（同 backtest_pattern 測驗模式）。"""
    assert len(cutoff) == 10 and cutoff[4] == "-", cutoff
    ev, base = [], {h: [] for h in BT_HORIZONS}
    for c, h_ in hist.items():
        n = sum(1 for d in h_["dates"] if d <= cutoff)
        close = h_["close"]
        for e in h_["events"]:
            if e["t"] >= n:
                continue
            row = {"name": e["name"], "date": e["date"], "dir": e["dir"]}
            for h in BT_HORIZONS:
                row[h] = None if e["t"] + h >= n else (close[e["t"] + h] / close[e["t"]] - 1) * 100 * e["dir"]
            ev.append(row)
        for t in range(60, n):
            for h in BT_HORIZONS:
                if t + h < n:
                    base[h].append((close[t + h] / close[t] - 1) * 100)
    base = {h: sum(v) / len(v) for h, v in base.items() if v}
    out = {}
    for name in sorted({e["name"] for e in ev}):
        sub = [e for e in ev if e["name"] == name]  # 跟 backtest_pattern 一樣按名稱分組，方向看每次事件
        out[name] = {}
        for h in BT_HORIZONS:
            tr = stats([e for e in sub if e["date"] < SPLIT], base, h)
            te = stats([e for e in sub if e["date"] >= SPLIT], base, h)
            al = stats(sub, base, h)
            strict = (tr.get("n", 0) + te.get("n", 0) >= MIN_N and tr.get("n", 0) >= 10 and te.get("n", 0) >= 10
                      and tr["edge"] > 1 and te["edge"] > 1)
            loose = al.get("n", 0) >= MIN_N and al["edge"] > 0
            out[name][h] = {"train": tr, "test": te, "all": al, "verdict": _verdict(tr, te, h),
                            "strict": strict, "loose": loose}
    return {"cutoff": cutoff, "split": SPLIT, "baseline_pct": base, "codes": len(hist), "patterns": out}


def iso(day: str) -> str:
    """題目檔的日期是 20260703，價格檔是 2026-07-03；不統一的話字串比較會讓之後的資料混進來。"""
    day = day.strip()
    return day if "-" in day else f"{day[:4]}-{day[4:6]}-{day[6:8]}"


def vote(sigs):
    up, dn = sigs.count(1), sigs.count(-1)
    return "偏多" if up > dn else "偏空" if dn > up else ""


def hit(pred, ch):
    if pred not in ("偏多", "偏空") or ch in (None, "") or float(ch) == 0:
        return None
    return (pred == "偏多") == (float(ch) > 0)


def main():
    qs = list(csv.DictReader(open(QUESTIONS, encoding="utf-8-sig")))
    cutoffs = sorted({iso(q["end"]) for q in qs})
    codes = all_codes()
    print(f"{len(qs)} 題、{len(cutoffs)} 個截止日、0050 成分股 {len(codes)} 檔")
    hist = full_history(codes)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tables = {}
    for c in cutoffs:
        tables[c] = table_at(hist, c)
        (OUT_DIR / f"{c}.json").write_text(json.dumps(tables[c], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  回測結果已存到 {OUT_DIR.relative_to(ROOT)}（{len(cutoffs)} 個檔）")

    agent = {}
    if RESULTS.exists():
        for r in csv.DictReader(open(RESULTS, encoding="utf-8-sig")):
            agent[(r["input_stock"], r["input_end"])] = r  # 每題只算最後一次
        agent = {k: r for k, r in agent.items() if not r["error"]}

    rows = []
    for q in qs:
        code, raw_end = q["stock"], q["end"]
        cut = iso(raw_end)
        D.set_price_cutoff(cut)
        try:
            p = D.get_prices(code, start=D.start_for(LOOKBACK), refresh=False, log=quiet)
            found = [f for f in T.find_patterns(p, LOOKBACK) if f["signal"] in ("偏多", "偏空")]
            past = D.get_prices(code, refresh=False, log=quiet)
        finally:
            D.set_price_cutoff(None)
        mom = (past[-1]["close"] / past[-21]["close"] - 1) * 100 if len(past) > 21 else None
        moves = {m["days"]: m["change_pct"] for m in actual_moves(code, cut).get("moves", [])}
        row = {"stock": code, "end": cut, "patterns": "；".join(
                   f["pattern_name"] + (f"（{f['subtype']}）" if f.get("subtype") else "") + f["signal"] for f in found),
               "prev20_pct": None if mom is None else round(mom, 2)}
        names = [(f["pattern_name"] + (f"（{f['subtype']}）" if f.get("subtype") else ""),
                  1 if f["signal"] == "偏多" else -1) for f in found]
        row["pattern_vote"] = vote([d for _, d in names])
        for d in SCORE_DAYS:
            pats = tables[cut]["patterns"]
            h = VERDICT_H[d]
            row[f"strict_{d}d"] = vote([s for n, s in names if pats.get(n, {}).get(h, {}).get("strict")])
            row[f"loose_{d}d"] = vote([s for n, s in names if pats.get(n, {}).get(h, {}).get("loose")])
            row[f"change_{d}d"] = moves.get(d)
        row["momentum"] = "" if mom is None or mom == 0 else ("偏多" if mom > 0 else "偏空")
        a = agent.get((code, raw_end))
        row["agent"] = a["direction"] if a else ""
        rows.append(row)

    with open(OUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  每題結果已存到 {OUT_CSV.relative_to(ROOT)}\n")

    def guess(r, rule, d):
        return {"always_up": "偏多", "pattern": r["pattern_vote"], "strict": r[f"strict_{d}d"],
                "loose": r[f"loose_{d}d"], "momentum": r["momentum"], "agent": r["agent"]}[rule]

    labels = {"agent": "Agent（模型）", "always_up": "永遠猜漲", "momentum": "前 20 天漲就猜漲",
              "pattern": "型態多數決", "loose": "回測篩選（寬鬆）", "strict": "回測篩選（嚴格）"}

    def report(title, subset):
        print(title)
        print(f"  {'猜法':<14}" + "".join(f"{f'{d} 天':>16}" for d in SCORE_DAYS) + "    有猜的題數（20 天）")
        for rule, lab in labels.items():
            cells = []
            for d in SCORE_DAYS:
                h = [hit(guess(r, rule, d), r[f"change_{d}d"]) for r in subset]
                h = [x for x in h if x is not None]
                cells.append(f"{sum(h)}/{len(h)} ({sum(h) / len(h):.0%})" if h else "—")
            n20 = sum(1 for r in subset if guess(r, rule, 20) in ("偏多", "偏空"))
            print(f"  {lab:<14}" + "".join(f"{c:>16}" for c in cells) + f"    {n20}/{len(subset)}")
        print()

    report(f"== 全部 {len(rows)} 題（Agent 只算已跑完的題）", rows)
    done = [r for r in rows if r["agent"]]
    report(f"== 同題比較：Agent 已跑完的 {len(done)} 題", done)


if __name__ == "__main__":
    sys.exit(main())
