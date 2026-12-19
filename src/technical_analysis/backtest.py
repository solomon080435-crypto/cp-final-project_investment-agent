import json
import time
from pathlib import Path

import technical_analysis.tools_pattern as T
from technical_analysis.data import get_prices, load_stocks, tw_date

HORIZONS = (5, 10, 20)
SPLIT = "2025-07-01"
MULTI = ("double_bottom", "double_top", "triple_bottom", "triple_top")


def events(p: list[dict], lookback: int = 120) -> list[dict]:
    res = []
    seen = set()
    for t in range(60, len(p)):
        q = p[max(0, t + 1 - lookback - 30):t + 1]
        d = p[t]["date"]
        for r in T.find_patterns(q, lookback):
            if r["pattern"] in ("engulfing", "gap"):
                hit = r["days_since_end"] == 0
            else:
                hit = r["breakout_date"] == d
            if not hit or (r["pattern"], d) in seen:
                continue
            if r["signal"] not in ("偏多", "偏空"):
                continue
            seen.add((r["pattern"], d))
            name = r["pattern_name"] + (f"（{r['subtype']}）" if r.get("subtype") else "")
            res.append({"t": t, "date": d, "pattern": r["pattern"], "name": name,
                        "dir": 1 if r["signal"] == "偏多" else -1, "r": r})
    return res


def fwd(p, t, h, d=1):
    if t + h >= len(p):
        return None
    return (p[t + h]["close"] / p[t]["close"] - 1) * 100 * d


def collect(codes: list[str], lookback: int = 120) -> tuple[list[dict], dict]:
    ev = []
    base = {h: [] for h in HORIZONS}
    for c in codes:
        p = get_prices(c, refresh=False, log=lambda s: None)
        for e in events(p, lookback):
            e["code"] = c
            for h in HORIZONS:
                e[h] = fwd(p, e["t"], h, e["dir"])
            e["p"] = p
            ev.append(e)
        for t in range(60, len(p)):
            for h in HORIZONS:
                v = fwd(p, t, h)
                if v is not None:
                    base[h].append(v)
    return ev, {h: sum(v) / len(v) for h, v in base.items() if v}


def stats(ev: list[dict], base: dict, h: int = 20) -> dict:
    xs = [e[h] for e in ev if e[h] is not None]
    if not xs:
        return {"n": 0}
    b = [base[h] * e["dir"] for e in ev if e[h] is not None]
    avg = sum(xs) / len(xs)
    return {"n": len(xs), "win": round(sum(1 for x in xs if x > 0) / len(xs) * 100, 1),
            "avg": round(avg, 2), "edge": round(avg - sum(b) / len(b), 2)}


def table(ev: list[dict], base: dict) -> list[dict]:
    rows = []
    for name in sorted({e["name"] for e in ev}):
        sub = [e for e in ev if e["name"] == name]
        row = {"name": name}
        for part, ss in (("train", [e for e in sub if e["date"] < SPLIT]), ("test", [e for e in sub if e["date"] >= SPLIT])):
            for h in HORIZONS:
                row[f"{part}{h}"] = stats(ss, base, h)
        rows.append(row)
    return rows


def failure_study(ev: list[dict], buffers=(0.0, 0.01, 0.02, 0.03, 0.04), wait: int = 40, back: int = 20) -> list[dict]:
    out = []
    multi = [e for e in ev if e["pattern"] in MULTI]
    for b in buffers:
        n = fails = false = 0
        loss = []
        for e in multi:
            p, t, r = e["p"], e["t"], e["r"]
            bottom = e["dir"] == 1
            xs = [x["price"] for x in r["points"] if ("底" in x["role"] if bottom else ("頂" in x["role"] or "頭" in x["role"]))]
            if not xs or t + wait >= len(p):
                continue
            n += 1
            lvl = min(xs) * (1 - b) if bottom else max(xs) * (1 + b)
            for j in range(t + 1, t + wait + 1):
                c = p[j]["close"]
                if (bottom and c < lvl) or (not bottom and c > lvl):
                    fails += 1
                    loss.append(fwd(p, t, j - t, e["dir"]))
                    later = p[j + 1:j + 1 + back]
                    if any((x["close"] > r["neckline"]) if bottom else (x["close"] < r["neckline"]) for x in later):
                        false += 1
                    break
        out.append({"buffer": b, "n": n, "fails": fails, "false_fails": false,
                    "loss_at_fail": round(sum(loss) / len(loss), 2) if loss else None})
    return out


def all_codes() -> list[str]:
    return [s["code"] for s in load_stocks()]


REVERSAL = MULTI + ("head_shoulders_bottom", "head_shoulders_top")


def tune(codes: list[str], grid: dict, h: int = 20, min_n: int = 30, lookback: int = 120) -> list[dict]:
    keys = list(grid)
    combos = [[]]
    for k in keys:
        combos = [c + [v] for c in combos for v in grid[k]]
    old = {k: getattr(T, k) for k in keys}
    out = []
    try:
        for c in combos:
            for k, v in zip(keys, c):
                setattr(T, k, v)
            ev, base = collect(codes, lookback)
            ev = [e for e in ev if e["pattern"] in REVERSAL]
            tr = stats([e for e in ev if e["date"] < SPLIT], base, h)
            te = stats([e for e in ev if e["date"] >= SPLIT], base, h)
            out.append({**dict(zip(keys, c)), "train": tr, "test": te, "ok": tr.get("n", 0) >= min_n})
    finally:
        for k, v in old.items():
            setattr(T, k, v)
    return out


CACHE = Path(__file__).resolve().parent.parent.parent / "data" / "backtest.json"


def _params():
    return {"K": T.K, "TOL": T.TOL, "MIN_DEPTH": T.MIN_DEPTH, "FAIL_BUF": T.FAIL_BUF, "HS_TOL": T.HS_TOL}


def _compact(ev):
    return [{k: e[k] for k in ("code", "date", "pattern", "name", "dir", *HORIZONS)} for e in ev]


def build_cache(codes: list[str] | None = None) -> dict:
    codes = codes or all_codes()
    ev, base = collect(codes)
    c = {"built": tw_date(), "params": _params(), "codes": codes,
         "base": base, "events": _compact(ev)}
    with open(CACHE, "w", encoding="utf-8") as f:
        json.dump(c, f, ensure_ascii=False)
    return c


def load_cache() -> dict:
    if CACHE.exists():
        with open(CACHE, encoding="utf-8") as f:
            c = json.load(f)
        if c.get("built") == tw_date() and c.get("params") == _params():
            c["base"] = {int(k): v for k, v in c["base"].items()}
            for e in c["events"]:
                for h in HORIZONS:
                    e[h] = e.pop(str(h), e.get(h))
            return c
    return build_cache()
