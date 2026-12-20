import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from news_research.models import SourceDocument
from news_research.rag import RAGStore


def read_source(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in {".txt", ".md", ".json"}:
        raise ValueError("Supported file types are .txt, .md, and .json.")
    text = path.read_text(encoding="utf-8")
    if suffix == ".json":
        return json.dumps(json.loads(text), ensure_ascii=False, indent=2)
    return text


TAIWAN = timezone(timedelta(hours=8))


def index_file(
    path: Path,
    published: str | None = None,
    title: str | None = None,
    company: str | None = None,
) -> None:
    """Add a local document (e.g. an annual report) to the RAG store.

    Fix (2026-12-19): files used to be saved without a date, and undated sources are always filtered out,
    so an indexed file could never be found. Now every file gets a date (--date, or the file's modified
    date), and the title (--title) should name the company, because relevance checks the title.
    """
    resolved = path.resolve()
    text = read_source(resolved)
    if published:
        day = date.fromisoformat(published)
    else:
        day = datetime.fromtimestamp(resolved.stat().st_mtime, TAIWAN).date()
        print(f"No --date given: using the file's modified date {day}. Pass --date YYYY-MM-DD for the real publish date.")
    aliases = tuple(a.strip() for a in (company or "").replace("，", ",").split(",") if a.strip())
    count = RAGStore().add_sources(
        [
            SourceDocument(
                title=title or resolved.stem,
                text=text,
                source=resolved.as_uri(),
                published_at=datetime(day.year, day.month, day.day, tzinfo=TAIWAN).isoformat(),
                aliases=aliases,
            )
        ]
    )
    print(f"Indexed {count} text chunks from {resolved} (date {day}).")
    if company and not any(a.casefold() in (title or resolved.stem).casefold() for a in aliases):
        print("Note: the title does not contain the company name, so questions about the company may not find this file. Use --title.")


def thinking_text(thinking: bool | None) -> str:
    from news_research.agent import InvestmentAgent

    return "開啟" if InvestmentAgent.thinking_used(thinking) else "關閉（要開啟請加 --thinking）"


def chat(thinking: bool | None = None) -> None:
    from news_research.agent import InvestmentAgent

    agent = InvestmentAgent()
    print(f"Investment Agent ready. 思考模式：{thinking_text(thinking)}。Type 'exit' to quit.")
    while True:
        try:
            idea = input("You: ").strip()
        except EOFError:
            break
        if idea.lower() in {"exit", "quit"}:
            break
        if not idea:
            continue
        try:
            result = agent.analyze(idea, thinking=thinking)
            print_result(result)
        except Exception as error:
            print(f"Error: {error}", file=sys.stderr)


def print_result(result: dict) -> None:
    print(f"\n{result['answer']}\n")
    print(result["evidence_strength"]["summary"])
    print(result["verification"]["summary"])
    for issue in result["verification"]["issues"]:
        print(f"  ⚠ {issue}")
    if result["verification"].get("hint"):
        print(f"  提示：{result['verification']['hint']}")
    print("來源：")
    for source in result["sources"]:
        date = (source["published_at"] or "日期未提供")[:10]
        print(f"  [{source['index']}] {date} {source['title']} — {source['source']}")
    print()


def quiz(range_text: str, question: str, thinking: bool | None = None) -> None:
    """Back-test: the agent may only see news published inside the range."""
    from news_research.agent import InvestmentAgent
    from news_research.config import knowledge_cutoff
    from news_research.freshness import parse_quiz_range

    window = parse_quiz_range(range_text)
    print(f"測驗模式：只使用 {window.label().split(' ', 1)[1]} 發布的新聞（UTC+{quiz_utc_offset_text()}）。")
    print(f"思考模式：{thinking_text(thinking)}")
    if window.end.date() < knowledge_cutoff():
        print(
            f"⚠ 注意：結束日早於模型知識截止參考日 {knowledge_cutoff()}，"
            "模型可能已經從訓練資料知道之後的結果，測驗會失真。"
        )
    result = InvestmentAgent().analyze(question, quiz_window=window, thinking=thinking)
    print_result(result)
    print(
        f"對答案：請查詢 {window.label().split('~')[-1].strip()} 之後的實際股價走勢，"
        "與上方「預測（測驗模式）」比較。"
    )


def quiz_utc_offset_text() -> str:
    from news_research.freshness import quiz_utc_offset_hours

    hours = quiz_utc_offset_hours()
    return f"{hours:g}"


def add_thinking_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--thinking", dest="thinking", action="store_const", const=True, default=None,
        help="Turn the model's thinking on for this run (slower; default follows LLM_THINKING, off).",
    )
    group.add_argument(
        "--no-thinking", dest="thinking", action="store_const", const=False,
        help="Turn thinking off for this run, even if LLM_THINKING=on.",
    )


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    # Quiz mode: news-research --quiz 20260917~20260929 "question"
    if "--quiz" in sys.argv[1:]:
        quiz_parser = argparse.ArgumentParser(
            prog="news-research --quiz",
            description="Back-test: only news published inside the period is used.",
        )
        quiz_parser.add_argument("--quiz", required=True, metavar="YYYYMMDD~YYYYMMDD")
        quiz_parser.add_argument("question")
        add_thinking_flags(quiz_parser)
        args = quiz_parser.parse_args()
        try:
            quiz(args.quiz, args.question, args.thinking)
        except Exception as error:
            print(f"Error: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        return

    parser = argparse.ArgumentParser(
        prog="news-research",
        epilog='Quiz mode: news-research --quiz 20260917~20260929 [--thinking] "question"',
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index_parser = commands.add_parser("index", help="Embed a local source file into Chroma.")
    index_parser.add_argument("path", type=Path)
    index_parser.add_argument("--date", dest="published", metavar="YYYY-MM-DD",
                              help="Publish date of the document (default: the file's modified date).")
    index_parser.add_argument("--title", help='Title to store; include the company, e.g. "台積電 2025 年報".')
    index_parser.add_argument("--company", help='Company names, comma separated, e.g. "台積電,TSMC,2330".')
    chat_parser = commands.add_parser("chat", help="Start an interactive investment research chat.")
    add_thinking_flags(chat_parser)

    args = parser.parse_args()
    try:
        if args.command == "index":
            index_file(args.path, args.published, args.title, args.company)
        else:
            chat(args.thinking)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
