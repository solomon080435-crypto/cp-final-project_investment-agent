import sys

from technical_analysis.backtest import SPLIT, all_codes, tune

GRID = {"K": [3, 5, 7], "TOL": [0.02, 0.03, 0.04, 0.06], "MIN_DEPTH": [0.03, 0.05, 0.08]}


def fmt(s):
    if not s or s.get("n", 0) == 0:
        return "   -"
    return f"{s['n']:>4} 筆 勝率 {s['win']:>5.1f}% 平均 {s['avg']:>+6.2f}% 超額 {s['edge']:>+6.2f}%"


def main():
    codes = sys.argv[1:] or all_codes()
    n = 1
    for v in GRID.values():
        n *= len(v)
    print(f"測試 {n} 組參數，每組都要重跑一次回測，大約需要幾分鐘……")
    rows = tune(codes, GRID)
    rows.sort(key=lambda r: (not r["ok"], -r["train"].get("edge", -99)))
    print(f"\n反轉型態確認後 20 天的表現，依「訓練期超額報酬」排序（訓練期：{SPLIT} 之前）")
    for r in rows:
        mark = "" if r["ok"] else "（樣本太少）"
        print(f"K={r['K']} TOL={r['TOL']:.2f} MIN_DEPTH={r['MIN_DEPTH']:.2f}{mark}")
        print(f"    訓練期 {fmt(r['train'])}")
        print(f"    驗證期 {fmt(r['test'])}")


if __name__ == "__main__":
    main()
