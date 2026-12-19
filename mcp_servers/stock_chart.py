import json
import os
import sys
from typing import Literal

from mcp.server.fastmcp import FastMCP

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from technical_analysis.chart import draw
from technical_analysis.data import DataError, resolve

mcp = FastMCP("stock-chart", log_level="WARNING")

Pattern = Literal["double_bottom", "double_top", "triple_bottom", "triple_top", "head_shoulders_bottom",
                  "head_shoulders_top", "triangle", "box", "engulfing", "gap"]


def _err(s):
    print(s, file=sys.stderr)


@mcp.tool()
def show_chart(code: str, days: int = 120, pattern: Pattern | None = None) -> str:
    """Draw a candlestick chart of one Taiwan listed stock and open it on the user's screen, with the most recent
    chart pattern marked: its turning points, its neckline or boundary lines, and dashed lines at the closing
    prices that would confirm or break it. Use it when the user wants to see a chart or see where a pattern is.

    Args:
        code: One stock code or name, such as "2330" or "台積電".
        days: How many recent trading days to search for patterns, 40 to 500.
        pattern: Draw this pattern instead of the most recent one; leave empty for the most recent.
    """
    days = max(40, min(500, days))
    try:
        code = resolve(code)
        r = draw(code, days, pattern, show=True, log=_err)
    except DataError as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"畫圖失敗：{e}"}, ensure_ascii=False)
    r["shown"] = "圖已經存檔並在使用者的電腦上打開。"
    return json.dumps(r, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run()
