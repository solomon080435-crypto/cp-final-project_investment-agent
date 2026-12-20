"""把測驗評估的最新數字填進海報（方案2.html）。

用法（在 team_agent_merged 資料夾）：
    uv run scripts/team/signal_baseline.py      # 先把最新的批次結果整理進 signal_baseline.csv
    uv run poster/update_poster_numbers.py      # 再更新海報上的數字

海報裡要更新的數字都包在 <span data-k="名稱">…</span> 裡；這支程式只改這些 span 的內容，
其他文字和版面不動。某一組還沒有結果時，會顯示「測試中」。
本機有 poster/student_ids.json 時，會另外產生含學號的列印版（方案2_列印版.html，不上傳 GitHub）。
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POSTER = ROOT / "poster" / "方案2.html"
PRINT_COPY = ROOT / "poster" / "方案2_列印版.html"  # 含學號，已列在 .gitignore
RESULTS = ROOT / "data" / "quiz_results"
HORIZONS = ("1d", "5d", "20d")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def hit(direction: str, change: str) -> bool | None:
    """方向猜對回傳 True、猜錯 False；沒猜方向或沒有漲跌（0 或缺資料）回傳 None。"""
    if direction not in ("偏多", "偏空") or change in ("", None):
        return None
    c = float(change)
    if c == 0:
        return None
    return (c > 0) == (direction == "偏多")


def rate(rows: list[dict], col: str, h: str) -> tuple[int, int]:
    res = [hit(r[col], r[f"change_{h}"]) for r in rows]
    res = [x for x in res if x is not None]
    return sum(res), len(res)


def pct(k: int, n: int) -> str:
    return f"{k / n:.0%}" if n else "測試中"


def write_print_copy(html: str) -> None:
    """有 poster/student_ids.json（不上傳 GitHub）時，另存一份在組員姓名後加上學號的列印版。"""
    ids_file = ROOT / "poster" / "student_ids.json"
    if not ids_file.exists():
        return
    ids = json.loads(ids_file.read_text(encoding="utf-8"))
    start = html.index('<div class="team-line">')
    end = html.index("</div>", start)
    line = html[start:end]
    for name, sid in ids.items():
        line = line.replace(name, f"{name} {sid}", 1)
    PRINT_COPY.write_text(html[:start] + line + html[end:], encoding="utf-8")
    print(f"列印版（含學號，不上傳）：{PRINT_COPY.relative_to(ROOT)}")


def main() -> int:
    rows = read(RESULTS / "signal_baseline.csv")
    if not rows:
        print("找不到 data/quiz_results/signal_baseline.csv，請先執行 scripts/team/signal_baseline.py")
        return 1

    values: dict[str, str] = {}

    # 各組命中率
    groups = {
        "up": "always_up",
        "gem": "agent_gemini",
        "news": "agent_newsonly",
        "pat": "pattern_vote",
        "bias": "bias_rev",
    }
    for key, col in groups.items():
        # 題數＝給出方向的題數／已測題數。規則類（永遠猜漲、型態、指標）每題都算過，已測＝324；
        # Agent 只算目前跑完的題目，「無法判斷」算已測但沒給方向。
        tested = [r for r in rows if r.get(col)] if key in ("gem", "news") else rows
        directed = sum(1 for r in tested if r[col] in ("偏多", "偏空"))
        values[f"{key}_n"] = f"{directed}／{len(tested)}" if tested else "測試中"
        for h in HORIZONS:
            values[f"{key}_{h}"] = pct(*rate(rows, col, h))

    # Agent（Gemini）答過的同一批題目上，永遠猜漲的命中率
    gem_rows = [r for r in rows if r.get("agent_gemini")]
    for h in HORIZONS:
        values[f"gemup_{h}"] = pct(*rate(gem_rows, "always_up", h))

    # 跟著前 20 日趨勢走的比例（有猜方向的題目中，方向和 20 日動能相同）
    both = [r for r in gem_rows if r["agent_gemini"] in ("偏多", "偏空") and r["mom_20"] in ("偏多", "偏空")]
    values["trend"] = pct(sum(r["agent_gemini"] == r["mom_20"] for r in both), len(both))

    # 數字核查（Gemini 版本，只算沒有出錯的題目）
    res = [r for r in read(RESULTS / "eval_2026_results_gemini.csv") if not r.get("error")]
    checked = sum(int(r["numbers_checked"] or 0) for r in res)
    verified = sum(int(r["numbers_verified"] or 0) for r in res)
    values["num_checked"] = f"{checked:,}"
    values["num_rate"] = f"{verified / checked:.1%}" if checked else "測試中"

    html = POSTER.read_text(encoding="utf-8")
    missing = []
    for key, val in values.items():
        pattern = re.compile(rf'(<span data-k="{key}">)(.*?)(</span>)', re.S)
        if not pattern.search(html):
            missing.append(key)
            continue
        html = pattern.sub(lambda m: m.group(1) + val + m.group(3), html)
    POSTER.write_text(html, encoding="utf-8")
    write_print_copy(html)

    for key in sorted(values):
        print(f"{key:12s} {values[key]}")
    if missing:
        print("（海報上沒有這些欄位，略過：" + "、".join(missing) + "）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
