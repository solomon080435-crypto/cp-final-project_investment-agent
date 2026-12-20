"""在獨立的程式裡跑一題測驗，結果印成一行 JSON（給 run_quiz 工具用）。

    python -m quiz_mode.json_cli 20261020~20261030 "台積電之後一個月會漲嗎？" --stock 2330 [--no-thinking]

為什麼要另開程式：測驗模式的截止日是整個程式共用的設定。在聊天中途打開，同一輪其他工具也會被影響；
另開一個程式就完全隔開，而且裡面是全新的 Agent，看不到原本對話裡「現在」的資料。
"""

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

MARKER = "QUIZ_RESULT_JSON:"


def main() -> None:
    load_dotenv()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="quiz_mode.json_cli")
    parser.add_argument("range")
    parser.add_argument("question")
    parser.add_argument("--stock")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--thinking", dest="thinking", action="store_const", const=True, default=None)
    group.add_argument("--no-thinking", dest="thinking", action="store_const", const=False)
    args = parser.parse_args()

    from quiz_mode.runner import run_quiz_once

    try:
        result = asyncio.run(run_quiz_once(args.range, args.question, args.thinking, stock=args.stock))
    except Exception as error:  # noqa: BLE001
        result = {"error": f"{type(error).__name__}: {error}"}
    print(MARKER + json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
