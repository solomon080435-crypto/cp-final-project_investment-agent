import sys

from dotenv import load_dotenv

load_dotenv()

from technical_analysis.data import DataError, load_stocks, resolve, stock_name
from technical_analysis.tools_news import research


def main():
    names = sys.argv[1:] or ["2330", "2454", "2317"]
    if "0050" in names:
        names = [x["code"] for x in load_stocks()]
        print(f"抓取 0050 成分股共 {len(names)} 檔的新聞，大約需要 {len(names) // 2}～{len(names)} 分鐘……")
    for s in names:
        try:
            c = resolve(s)
        except DataError as e:
            print(e)
            continue
        print(f"抓取 {c} {stock_name(c)} 的新聞……")
        r = research(c, "最近的重大新聞")
        if "error" in r:
            print(f"  {r['error']}")
            continue
        print(f"  找到 {len(r['news'])} 則：")
        for x in r["news"]:
            print(f"    {x['published_at'][:10]}  {x['title']}")


if __name__ == "__main__":
    main()
