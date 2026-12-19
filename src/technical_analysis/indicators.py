def _r(x):
    return None if x is None else round(x, 2)


def ma(xs: list[float], n: int) -> list[float | None]:
    res = []
    s = 0.0
    for i, x in enumerate(xs):
        s += x
        if i >= n:
            s -= xs[i - n]
        res.append(s / n if i >= n - 1 else None)
    return res


def ema(xs: list[float], n: int) -> list[float | None]:
    res = [None] * len(xs)
    if len(xs) < n:
        return res
    a = 2 / (n + 1)
    v = sum(xs[:n]) / n
    res[n - 1] = v
    for i in range(n, len(xs)):
        v = a * xs[i] + (1 - a) * v
        res[i] = v
    return res


def kd(p: list[dict], n: int = 9) -> tuple[list, list]:
    ks, ds = [], []
    k = d = 50.0
    for i in range(len(p)):
        if i < n - 1:
            ks.append(None)
            ds.append(None)
            continue
        w = p[i - n + 1:i + 1]
        hi = max(x["high"] for x in w)
        lo = min(x["low"] for x in w)
        rsv = 50.0 if hi == lo else (p[i]["close"] - lo) / (hi - lo) * 100
        k = k * 2 / 3 + rsv / 3
        d = d * 2 / 3 + k / 3
        ks.append(k)
        ds.append(d)
    return ks, ds


def rsi(xs: list[float], n: int = 14) -> list[float | None]:
    res = [None] * len(xs)
    if len(xs) <= n:
        return res
    up = dn = 0.0
    for i in range(1, n + 1):
        c = xs[i] - xs[i - 1]
        up += max(c, 0)
        dn += max(-c, 0)
    up /= n
    dn /= n
    res[n] = 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)
    for i in range(n + 1, len(xs)):
        c = xs[i] - xs[i - 1]
        up = (up * (n - 1) + max(c, 0)) / n
        dn = (dn * (n - 1) + max(-c, 0)) / n
        res[i] = 100.0 if dn == 0 else 100 - 100 / (1 + up / dn)
    return res


def macd(xs: list[float], fast: int = 12, slow: int = 26, sig: int = 9) -> tuple[list, list, list]:
    f, s = ema(xs, fast), ema(xs, slow)
    dif = [None if a is None or b is None else a - b for a, b in zip(f, s)]
    start = next((i for i, x in enumerate(dif) if x is not None), len(dif))
    tail = ema(dif[start:], sig)
    dea = [None] * start + tail
    osc = [None if a is None or b is None else a - b for a, b in zip(dif, dea)]
    return dif, dea, osc


def bollinger(xs: list[float], n: int = 20, k: float = 2) -> tuple[list, list, list]:
    mid = ma(xs, n)
    up, lo = [], []
    for i in range(len(xs)):
        if mid[i] is None:
            up.append(None)
            lo.append(None)
            continue
        w = xs[i - n + 1:i + 1]
        sd = (sum((x - mid[i]) ** 2 for x in w) / n) ** 0.5
        up.append(mid[i] + k * sd)
        lo.append(mid[i] - k * sd)
    return mid, up, lo


def crosses(a: list, b: list) -> list[tuple[int, str]]:
    res = []
    for i in range(1, len(a)):
        if None in (a[i - 1], b[i - 1], a[i], b[i]):
            continue
        if a[i - 1] <= b[i - 1] and a[i] > b[i]:
            res.append((i, "up"))
        elif a[i - 1] >= b[i - 1] and a[i] < b[i]:
            res.append((i, "down"))
    return res


def add_indicators(p: list[dict]) -> list[dict]:
    c = [x["close"] for x in p]
    v = [x["volume"] for x in p]
    m5, m20, m60 = ma(c, 5), ma(c, 20), ma(c, 60)
    k, d = kd(p)
    r = rsi(c)
    dif, dea, osc = macd(c)
    bm, bu, bl = bollinger(c)
    v5 = ma(v, 5)
    res = []
    for i, x in enumerate(p):
        y = dict(x)
        y.update({
            "ma5": _r(m5[i]), "ma20": _r(m20[i]), "ma60": _r(m60[i]),
            "k": _r(k[i]), "d": _r(d[i]), "rsi14": _r(r[i]),
            "dif": _r(dif[i]), "dea": _r(dea[i]), "osc": _r(osc[i]),
            "bb_up": _r(bu[i]), "bb_mid": _r(bm[i]), "bb_low": _r(bl[i]),
            "vol_ma5": None if v5[i] is None else int(v5[i]),
        })
        res.append(y)
    return res
