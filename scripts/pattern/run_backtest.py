import sys

from technical_analysis.backtest import HORIZONS, SPLIT, all_codes, collect, failure_study, table


def fmt(s):
    if not s or s.get("n", 0) == 0:
        return "    -        "
    return f"{s['n']:>4} {s['win']:>5.1f}% {s['avg']:>+6.2f}% {s['edge']:>+6.2f}%"


def main():
    codes = sys.argv[1:] or all_codes()
    print(f"回測 {len(codes)} 檔股票（訓練期：{SPLIT} 之前；驗證期：之後），大約需要 10～30 秒……\n")
    ev, base = collect(codes)
    print("所有交易日的平均報酬（基準）：" + "、".join(f"{h} 天 {v:+.2f}%" for h, v in base.items()))
    print("\n型態確認後 20 天的表現（次數、勝率、平均報酬、比基準多出）")
    print(f"{'型態':<16}{'訓練期':^28}{'驗證期':^28}")
    for r in table(ev, base):
        print(f"{r['name']:<16}{fmt(r['train20'])}    {fmt(r['test20'])}")
    print("\n失敗價緩衝的比較（W底、M頭、三重底、三重頂）")
    print(f"{'緩衝':>6}{'樣本':>6}{'判定失敗':>8}{'其中假跌破':>10}{'判定時平均報酬':>14}")
    for r in failure_study(ev):
        la = "-" if r["loss_at_fail"] is None else f"{r['loss_at_fail']:+.2f}%"
        print(f"{r['buffer'] * 100:>5.0f}%{r['n']:>6}{r['fails']:>8}{r['false_fails']:>10}{la:>14}")


if __name__ == "__main__":
    main()
