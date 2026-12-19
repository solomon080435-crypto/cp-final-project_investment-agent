import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from technical_analysis.data import get_prices, start_for, stock_name
from technical_analysis.tools_pattern import find_patterns

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

UP = "#e53935"
DOWN = "#2e7d32"
MAIN = "#1565c0"
BULL = "#c62828"
BEAR = "#2e7d32"


def candles(ax, q):
    for i, x in enumerate(q):
        c = UP if x["close"] >= x["open"] else DOWN
        ax.plot([i, i], [x["low"], x["high"]], color=c, lw=0.8, zorder=2)
        lo = min(x["open"], x["close"])
        h = max(abs(x["close"] - x["open"]), (x["high"] - x["low"]) * 0.02)
        ax.add_patch(Rectangle((i - 0.35, lo), 0.7, h, facecolor=c, edgecolor=c, zorder=3))


def price_of(x):
    return x.get("price", x.get("close", x.get("high")))


ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data" / "plots"


def draw(code: str, days: int = 120, pattern: str | None = None, show: bool = True, log=print) -> dict:
    p = get_prices(code, start=start_for(days), log=log)
    found = find_patterns(p, days)
    if pattern:
        pool = [x for x in found if x["pattern"] == pattern]
    else:
        pool = [x for x in found if x["pattern"] not in ("engulfing", "gap")] or found
    r = min(pool, key=lambda x: x["days_since_end"]) if pool else None
    pos = {x["date"]: i for i, x in enumerate(p)}

    if r:
        first = min(pos[x["date"]] for x in r["points"] if x["date"] in pos)
        start = max(0, min(first - 15, len(p) - 60))
    else:
        start = max(0, len(p) - days)
    q = p[start:]
    n = len(q)

    fig, ax = plt.subplots(figsize=(15, 7))
    candles(ax, q)

    if r:
        pts = [x for x in r["points"] if x["date"] in pos and pos[x["date"]] >= start]
        px = [pos[x["date"]] - start for x in pts]
        py = [price_of(x) for x in pts]
        roles = [x["role"] for x in pts]
        k = r["pattern"]

        if k in ("triangle", "box"):
            for keys in (("高點", "箱頂"), ("低點", "箱底")):
                g = [(a, b) for a, b, ro in zip(px, py, roles) if ro in keys]
                if len(g) >= 2:
                    (x0, y0), (x1, y1) = g[0], g[-1]
                    if k == "box":
                        y0 = y1 = max(b for a, b in g) if keys[0] == "高點" else min(b for a, b in g)
                    s = (y1 - y0) / (x1 - x0) if x1 != x0 else 0
                    ax.plot([x0, n - 1], [y0, y0 + s * (n - 1 - x0)], color=MAIN, lw=2)
        elif k in ("head_shoulders_top", "head_shoulders_bottom"):
            ax.plot(px, py, "-", color=MAIN, lw=1.5, alpha=0.6)
            nk = [(a, b) for a, b, ro in zip(px, py, roles) if ro in ("左頸", "右頸")]
            if len(nk) == 2:
                (x0, y0), (x1, y1) = nk
                s = (y1 - y0) / (x1 - x0)
                ax.plot([x0, n - 1], [y0, y0 + s * (n - 1 - x0)], color=MAIN, lw=2)
        elif k == "gap":
            lo, hi = r["gap_range"]
            ax.axhspan(lo, hi, xmin=px[0] / n, color=MAIN, alpha=0.15)
        elif k == "engulfing":
            for a in px:
                ax.axvspan(a - 0.5, a + 0.5, color=MAIN, alpha=0.12)
        else:
            ax.plot(px, py, "-", color=MAIN, lw=1.5, alpha=0.6)
            ax.plot([px[0], n - 1], [r["neckline"], r["neckline"]], color=MAIN, lw=2)

        if k not in ("gap", "engulfing"):
            ax.scatter(px, py, color=MAIN, s=40, zorder=5)
        order = sorted(range(len(px)), key=lambda i: px[i])
        lows = set()
        for j, i in enumerate(order):
            nb = [py[order[j - 1]]] if j > 0 else []
            nb += [py[order[j + 1]]] if j + 1 < len(order) else []
            if nb and py[i] < min(nb):
                lows.add(i)
        for i, (a, b, ro, x) in enumerate(zip(px, py, roles, pts)):
            low = i in lows
            ax.annotate(f"{ro}\n{x['date'][5:]}  {b}", (a, b), textcoords="offset points",
                        xytext=(0, -30 if low else 10), ha="center", fontsize=9, color=MAIN, zorder=6)

        for t in r.get("triggers", []):
            up = t["direction"] == "up"
            v = t["close_above"] if up else t["close_below"]
            c = BULL if up else BEAR
            ax.axhline(v, color=c, ls="--", lw=1.2)
            ax.text(n + 0.5, v, f"{'站上' if up else '跌破'} {v}\n{t['meaning']}", color=c, fontsize=9, va="center")

        name = r["pattern_name"] + (f"（{r['subtype']}）" if r.get("subtype") else "")
        title = f"{code} {stock_name(code)}　{name}：{r['status']}"
    else:
        title = f"{code} {stock_name(code)}　最近 {days} 個交易日沒有找到型態"

    step = max(1, n // 10)
    ax.set_xticks(list(range(0, n, step)))
    ax.set_xticklabels([q[i]["date"] for i in range(0, n, step)], rotation=30, fontsize=8)
    ax.set_xlim(-1, n + n * 0.28)
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(lo_ - (hi_ - lo_) * 0.05, hi_ + (hi_ - lo_) * 0.08)
    ax.set_title(title, fontsize=14)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{code}.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    if show and hasattr(os, "startfile"):
        os.startfile(path)
    res = {"code": code, "name": stock_name(code), "image": str(path), "last_close": round(p[-1]["close"], 2),
           "date": p[-1]["date"]}
    if r:
        res["pattern"] = r["pattern_name"] + (f"（{r['subtype']}）" if r.get("subtype") else "")
        res["status"] = r["status"]
        res["points"] = [{"role": x["role"], "date": x["date"], "price": price_of(x)} for x in r["points"]]
        res["triggers"] = r.get("triggers", [])
        res["other_patterns"] = [x["pattern_name"] for x in found if x is not r]
    else:
        res["pattern"] = None
        res["note"] = f"最近 {days} 個交易日沒有找到{'這個' if pattern else ''}型態，只畫出 K 線。"
    return res
