"""批次測驗：題目表（CSV）→ 每題一個全新的 Agent → 程式讀預測、對答案 → 結果 CSV＋命中率摘要。

    uv run quiz-batch docs/quiz_batch_example.csv                      # 結果寫到 data/quiz_results/<題目表檔名>_results.csv
    uv run quiz-batch 題目.csv --out data/quiz_results/my_run.csv --no-thinking

題目表欄位：stock,start,end[,question]（question 空白就用標準問題，每題都一樣，結果才能比較）。
- 題目、股票、日期都由題目表決定，聊天的 LLM 完全不參與；測驗 Agent 只負責回答。
- 每跑完一題就寫進結果 CSV；中斷後再執行同一個指令，已經跑過的題目會跳過（可以分好幾次跑完）。
  網路或伺服器錯誤、新聞工具出錯的題目不算跑過，重跑時會再試，也不計分；摘要每題只算最後一次。
- 連續 3 題出錯就停下來（多半是額度用完或被暫時封鎖），不會把剩下的題目全部浪費掉。
- 摘要只先算基本的命中率與「永遠猜漲／永遠猜跌」的對照；其他指標之後再加（見 docs/worklog_劉碩文.md）。
"""

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "data" / "quiz_results"
HORIZONS = (1, 5, 20)
MAX_FAILURES_IN_A_ROW = 3
FIELDS = [
    "stock", "name", "start", "end", "question", "direction", "confidence", "reason",
    *[f"change_{d}d" for d in HORIZONS], *[f"correct_{d}d" for d in HORIZONS],
    "format_errors", "tools_used", "tool_args", "numbers_checked", "numbers_verified", "number_issues",
    "news_strength", "notes", "error", "seconds",
]


def read_questions(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(handle)]
    missing = {"stock", "start", "end"} - set(rows[0] if rows else {})
    if missing:
        raise SystemExit(f"題目表缺少欄位：{', '.join(sorted(missing))}（需要 stock,start,end，question 可省略）")
    return [r for r in rows if r.get("stock")]


def _key(row: dict) -> tuple:
    from quiz_mode.assigned import normalize_day

    return (row["stock"].upper(), normalize_day(row["start"]), normalize_day(row["end"]), row.get("question", ""))


def _row_key(r: dict) -> tuple:
    return _key({"stock": r["input_stock"], "start": r["input_start"], "end": r["input_end"],
                 "question": r.get("input_question", "")})


def _finished(r: dict) -> bool:
    """跑完的題目（包括題目本身有問題、讀不到預測）；網路或伺服器錯誤不算，重跑時會再試一次。"""
    error = r.get("error", "")
    return not error or error.startswith(("ValueError", "讀不到預測"))


def latest_rows(rows: list[dict]) -> list[dict]:
    """同一題重跑過時只留最後一次，摘要才不會重複計算。"""
    if not rows or "input_stock" not in rows[0]:
        return rows
    latest = {}
    for r in rows:
        latest[_row_key(r)] = r
    return list(latest.values())


def _done_keys(out: Path) -> set:
    if not out.exists():
        return set()
    with out.open(encoding="utf-8-sig", newline="") as handle:
        return {_row_key(r) for r in csv.DictReader(handle) if _finished(r)}


def _flat(value: bool | None) -> str:
    return "" if value is None else ("1" if value else "0")


async def run_one(row: dict, thinking: bool | None) -> dict:
    from quiz_mode.assigned import question_for, validate
    from quiz_mode.runner import run_quiz_once

    record = {f: "" for f in FIELDS}
    record.update(stock=row["stock"], start=row["start"], end=row["end"], input_stock=row["stock"],
                  input_start=row["start"], input_end=row["end"], input_question=row.get("question", ""))
    began = time.time()
    try:
        checked = validate(row["stock"], row["start"], row["end"])
        question = question_for(checked, row.get("question", ""))
        record.update(stock=checked["code"], name=checked["name"], question=question)
        result = await run_quiz_once(checked["range"], question, thinking, stock=checked["code"])
        prediction = result["prediction"] or {}
        record.update(
            start=result["period"]["start"], end=result["period"]["end"],
            direction=prediction.get("direction", ""), confidence=prediction.get("confidence", ""),
            reason=prediction.get("reason", ""),
            format_errors=" | ".join(result["format_errors"]),
            tools_used=" ".join(c["name"] for c in result["tool_calls"]),
            tool_args=json.dumps(result["tool_calls"], ensure_ascii=False),
            numbers_checked=result["number_check"]["checked"],
            numbers_verified=result["number_check"]["verified"],
            number_issues=" | ".join(result["number_check"]["issues"]),
            news_strength=(result.get("evidence_strength") or {}).get("summary", ""),
            notes=" | ".join(checked["notes"] + result["warnings"]),
        )
        for item in (result["score"] or {}).get("results", []):
            record[f"change_{item['days']}d"] = item["change_pct"]
            record[f"correct_{item['days']}d"] = _flat(item["correct"])
        if not prediction:
            record["error"] = "讀不到預測（格式錯誤）"
        elif result.get("news_errors"):  # 新聞工具出錯，預測只靠技術面：不計分，下次重跑
            record["error"] = "新聞查詢失敗：" + " | ".join(result["news_errors"])
    except Exception as error:  # noqa: BLE001  一題失敗不影響其他題
        record["error"] = f"{type(error).__name__}: {error}"
    record["seconds"] = round(time.time() - began)
    return record


def summarize(rows: list[dict]) -> str:
    """基本摘要：每個期間的命中率，對照「永遠猜漲」「永遠猜跌」（同一批題目）。"""
    lines = [f"題數 {len(rows)}；讀到預測 {sum(1 for r in rows if r.get('direction'))}；"
             f"無法判斷 {sum(1 for r in rows if r.get('direction') == '無法判斷')}；出錯 {sum(1 for r in rows if r.get('error'))}"]
    for d in HORIZONS:
        valid = [r for r in rows if not r.get("error")]  # 出錯的題目（例如新聞查詢失敗）Agent 和對照組都不算
        scored = [r for r in valid if r.get(f"correct_{d}d") in ("0", "1")]
        moves = [float(r[f"change_{d}d"]) for r in valid if r.get(f"change_{d}d") not in ("", None)]
        moves = [m for m in moves if m != 0]
        if not scored:
            lines.append(f"{d:>2} 日後：沒有可計分的題目")
            continue
        hits = sum(r[f"correct_{d}d"] == "1" for r in scored)
        up = sum(m > 0 for m in moves)
        lines.append(
            f"{d:>2} 日後：Agent 命中 {hits}/{len(scored)}＝{hits / len(scored):.0%}｜"
            f"永遠猜漲 {up}/{len(moves)}＝{up / len(moves):.0%}｜永遠猜跌 {len(moves) - up}/{len(moves)}＝{(len(moves) - up) / len(moves):.0%}"
        )
    checked = sum(int(r.get("numbers_checked") or 0) for r in rows)
    verified = sum(int(r.get("numbers_verified") or 0) for r in rows)
    if checked:
        lines.append(f"數字核查：回答裡 {checked} 個數字，{verified} 個在工具回傳裡找得到（{verified / checked:.0%}）")
    lines.append("（題數少時差距可能只是運氣；要比較就看同一批題目，並注意結束日早於模型知識截止日的題目。）")
    return "\n".join(lines)


async def run_batch(questions: list[dict], out: Path, thinking: bool | None, limit: int | None = None) -> list[dict]:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _done_keys(out)
    fields = FIELDS + ["input_stock", "input_start", "input_end", "input_question"]
    new_file = not out.exists()
    if not new_file:
        with out.open(encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
        if header != fields:
            raise SystemExit(f"{out} 是舊版欄位的結果檔，不能接著寫。請改用 --out 指定新的檔名，或把舊檔改名。")
    with out.open("a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        ran = 0
        failures_in_a_row = 0
        for index, row in enumerate(questions, 1):
            if _key(row) in done:
                print(f"[{index}/{len(questions)}] {row['stock']} {row['start']}~{row['end']}：已經跑過，跳過")
                continue
            if limit is not None and ran >= limit:
                print(f"已跑完這次的 {limit} 題（--limit），下次執行同一個指令會從這裡繼續。")
                break
            ran += 1
            print(f"[{index}/{len(questions)}] {row['stock']} {row['start']}~{row['end']} …", flush=True)
            record = await run_one(row, thinking)
            writer.writerow(record)
            handle.flush()
            marks = " ".join(f"{d}日{'✓' if record[f'correct_{d}d'] == '1' else '✗' if record[f'correct_{d}d'] == '0' else '—'}"
                             for d in HORIZONS)
            print(f"    → {record['direction'] or '（沒有預測）'} {record['confidence']}｜{marks}｜{record['seconds']} 秒"
                  + (f"｜錯誤：{record['error']}" if record["error"] else ""))
            failures_in_a_row = 0 if _finished(record) else failures_in_a_row + 1
            if failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                print(f"連續 {MAX_FAILURES_IN_A_ROW} 題出錯，先停下來：可能是 NVIDIA 額度用完、請求太頻繁或新聞網站暫時封鎖。"
                      "等一段時間再執行同一個指令，出錯的題目會重跑。")
                break
    with out.open(encoding="utf-8-sig", newline="") as handle:
        return latest_rows(list(csv.DictReader(handle)))


def default_out(questions: Path) -> Path:
    """預設結果檔：每種新聞向量模型各用一個檔（2026-12-20，劉碩文）。

    新聞搜尋（RAG）用哪個向量模型會影響 Agent 找到哪些文章，等於是不同版本的 Agent，
    結果不能混在同一個檔裡算命中率。NVIDIA 沿用原本的檔名（之前跑的 131 題都在裡面），
    其他模型加上後綴，例如 eval_2026_results_gemini.csv。向量庫也是分開的（data/chroma/<模型>/）。
    """
    from news_research.embeddings import embed_provider

    from quiz_mode.runner import quiz_tool_names

    provider = embed_provider()
    suffix = "" if provider == "nvidia" else f"_{provider}"
    tools = quiz_tool_names()  # 只用部分工具（消融實驗）也是另一個版本，另開結果檔
    if tools:
        suffix += "_newsonly" if tools == {"research_news"} else "_only-" + "-".join(sorted(tools))
    return RESULTS_DIR / f"{questions.stem}_results{suffix}.csv"


def main() -> None:
    load_dotenv()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="quiz-batch", description="測驗模式批次：題目表 CSV → 結果 CSV＋命中率")
    parser.add_argument("questions", type=Path, help="題目表 CSV（欄位 stock,start,end[,question]）")
    parser.add_argument("--out", type=Path,
                        help="結果 CSV（預設 data/quiz_results/<題目表檔名>_results.csv；新聞向量模型不是 NVIDIA 時加後綴，例如 _gemini）")
    parser.add_argument("--limit", type=int, help="這次最多跑幾題新題目（例如 --limit 50），之後再執行會繼續")
    parser.add_argument("--summary-only", action="store_true", help="不跑測驗，只重算結果 CSV 的摘要")
    parser.add_argument("--tools", metavar="名稱,名稱",
                        help="消融實驗：測驗 Agent 只能用這些工具，例如 --tools research_news（只有新聞）；結果另開檔案")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thinking", dest="thinking", action="store_const", const=True, default=None)
    group.add_argument("--no-thinking", dest="thinking", action="store_const", const=False)
    args = parser.parse_args()
    if args.tools:
        os.environ["QUIZ_TOOLS"] = args.tools
    out = args.out or default_out(args.questions)
    if args.summary_only:
        with out.open(encoding="utf-8-sig", newline="") as handle:
            rows = latest_rows(list(csv.DictReader(handle)))
    else:
        questions = read_questions(args.questions)
        from news_research.embeddings import embed_model_name, embed_provider

        from quiz_mode.runner import quiz_tool_names

        tools = quiz_tool_names()
        print(f"題目 {len(questions)} 題，結果寫到 {out}（新聞向量模型：{embed_provider()} / {embed_model_name()}；"
              f"工具：{'、'.join(sorted(tools)) if tools else '全部'}）")
        rows = asyncio.run(run_batch(questions, out, args.thinking, args.limit))
    print("\n" + summarize(rows))


if __name__ == "__main__":
    main()
