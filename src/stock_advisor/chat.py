"""整合 Agent 的終端機聊天。執行：uv run stock-advisor        （思考模式預設開啟；加 --no-thinking 關閉，較快但較容易填錯工具參數）
測驗模式：uv run stock-advisor --quiz 20260917~20260929 "問題"   （見 src/quiz_mode/）

自動重試與「沒產生回答時再問一次」沿用 src/technical_analysis/chat.py（王鎌禕）的 ask()、text_of()。
"""

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

load_dotenv()

from technical_analysis.chat import ask, text_of  # noqa: E402
from stock_advisor.agent import build_agent, thinking_enabled  # noqa: E402
from stock_advisor.memory import count_memories, format_context_summary, get_store  # noqa: E402
from stock_advisor.verify import extract_turn_artifacts, verify_turn_numbers  # noqa: E402

EMPTY_RETRY = "你剛剛沒有產生回答。請用繁體中文回答我上一個問題，需要資料就呼叫工具。"


async def chat(thinking: bool | None = None) -> None:
    agent = await build_agent(thinking)
    cfg = {"configurable": {"thread_id": "team"}}
    seen = 0
    mode = "開啟（要更快可以加 --no-thinking）" if thinking_enabled(thinking) else "關閉（較容易填錯工具參數；要開啟請拿掉 --no-thinking）"
    mem_count = count_memories(get_store())
    print(f"整合版 StockAgent 已啟動（思考模式：{mode}；已載入 {mem_count} 筆跨對話長期記憶），輸入 exit 離開。")
    while True:
        try:
            q = (await asyncio.to_thread(input, "你：")).strip()
        except EOFError:
            break
        if q.lower() in ("exit", "quit") or q == "離開":
            break
        if not q:
            continue
        try:
            r = await ask(agent, q, cfg)
            if not text_of(r["messages"][-1]).strip():
                r = await ask(agent, EMPTY_RETRY, cfg)
        except Exception as e:  # noqa: BLE001  這一輪失敗就印出來，可以再問一次
            print(f"✗ 錯誤：{e}")
            continue
        msgs = r["messages"]
        turn_msgs = msgs[seen:]
        artifacts = extract_turn_artifacts(turn_msgs)
        for c in artifacts["tool_calls"]:
            print(f"  → 呼叫 {c['name']}({json.dumps(c['args'], ensure_ascii=False)})")
            for sub in c.get("sub_tools") or []:
                status_tag = f" [{sub['status']}]" if sub.get("status") else ""
                detail_tag = f"：{sub['detail']}" if sub.get("detail") else ""
                print(f"      ↳ {sub['name']}{status_tag}{detail_tag}")
        seen = len(msgs)
        ans = text_of(msgs[-1]).strip()
        print("StockAgent：" + (ans or "（模型還是沒有產生回答，請換個說法再問一次）"))
        if artifacts["evidence_strength"]:
            print(f"  [{artifacts['evidence_strength']['summary']}]")
        if ans and artifacts["tool_texts"]:
            check = verify_turn_numbers(ans, q, artifacts["tool_texts"], format_context_summary(get_store()))
            print(f"  [{check['summary']}]")
            for issue in check["issues"][:5]:
                print(f"    ⚠ {issue}")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(prog="stock-advisor", description="整合版 StockAgent（新聞＋型態＋選股）")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thinking", dest="thinking", action="store_const", const=True, default=None,
                       help="開啟思考模式（預設就是開啟；可用 .env 的 TEAM_AGENT_THINKING 改預設）")
    group.add_argument("--no-thinking", dest="thinking", action="store_const", const=False,
                       help="關閉思考模式：快 2～5 倍，但實測較容易填錯工具參數")
    parser.add_argument("--quiz", metavar="YYYYMMDD~YYYYMMDD",
                        help="測驗模式：只看這段期間的新聞與截止日以前的股價，最後自動對答案（程式在 src/quiz_mode/）")
    parser.add_argument("--stock", help="測驗模式指定股票（代號或名稱）：問題可省略，計分只用這一檔")
    parser.add_argument("question", nargs="?", help="測驗模式要問的問題（有 --stock 時可省略）")
    args = parser.parse_args()
    if args.stock and not args.quiz:
        parser.error("--stock 要和 --quiz 一起用，例如：stock-advisor --quiz 20261020~20261030 --stock 2330")
    if args.quiz:
        if not args.question and not args.stock:
            parser.error("測驗模式要加 --stock 或問題，例如：stock-advisor --quiz 20261020~20261030 --stock 2330")
        from quiz_mode.cli import run

        try:
            run(args.quiz, args.question, args.thinking, args.stock)
        except ValueError as error:
            parser.error(str(error))
        return
    if args.question:
        parser.error("一般聊天不用在指令後面加問題；直接執行 stock-advisor，再輸入問題。")
    asyncio.run(chat(args.thinking))


if __name__ == "__main__":
    main()
