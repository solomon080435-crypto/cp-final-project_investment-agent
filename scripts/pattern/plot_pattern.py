import sys

from technical_analysis.chart import draw
from technical_analysis.data import DataError


def main():
    code = sys.argv[1] if len(sys.argv) > 1 else "2330"
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    try:
        r = draw(code, days)
    except DataError as e:
        print(e)
        return
    print(f"已存成 {r['image']}")
    if not r["pattern"]:
        print(r["note"])
        return
    print(f"最近的型態：{r['pattern']}，{r['status']}")
    for x in r["points"]:
        print(f"    {x['role']}  {x['date']}  {x['price']}")
    if r["other_patterns"]:
        print(f"其他型態（沒有畫）：{'、'.join(r['other_patterns'])}")


if __name__ == "__main__":
    main()
