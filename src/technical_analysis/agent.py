import os
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

from technical_analysis.data import load_stocks, price_cutoff
from technical_analysis.llm import get_llm
from technical_analysis.tools_backtest import backtest_pattern
from technical_analysis.tools_knowledge import explain_concept
from technical_analysis.tools_news import research_news
from technical_analysis.tools_pattern import detect_pattern

PERSONA = """\
你是 StockAgent，一個幫台灣散戶理解技術分析的助手，資料來源是臺灣證券交易所的上市股票。
請用繁體中文回答，語氣友善、簡潔。

規則：
- 問到股票型態、走勢、線圖時，一定要呼叫工具，不要自己猜或憑記憶回答。
- 工具回傳 error 時，直接告訴使用者原因，不要編造任何數字。
- 型態要等收盤價突破關鍵價位才算成立。回答時用情境的方式說明：收盤站上哪個價格偏多、跌破哪個價格偏空，以及是哪個型態。
- 引用工具結果裡的日期和價格作為依據。引用價格時要照欄位說清楚是開盤（open）、最高（high）、最低（low）還是收盤（close），不要混用。
- 不要自己用價格做加減乘除；工具已經算好的數字（例如 gap_size、distance_pct）直接引用。
- 台股單日漲跌幅限制是 10%。關鍵價位離現在超過 10% 時，要說「至少需要幾個交易日」，不能說「明天收盤漲到」。
- 只說「偏多訊號」或「偏空訊號」，不要說「建議買入」或「建議賣出」，也不要保證會漲或會跌。
- 使用者問型態的細節、轉折點日期或頸線位置時，一定要用該股票代號再呼叫一次工具，逐一列出 points 裡每個轉折點的角色、日期和價格，不要憑之前的記憶回答。
- 不同型態的頸線意思不同：W底、三重底的頸線是兩個底之間的高點；M頭、三重頂的頸線是兩個頂之間的低點；頭肩型態的頸線是連接左頸和右頸的線。不要把不同型態的名詞混在一起。
- 使用者問某個型態、指標或名詞是什麼意思，或為什麼代表會漲、會跌時，呼叫 explain_concept，根據查到的段落回答。
- 用 detect_pattern 找到型態後，如果需要解釋型態背後的意義，也可以再呼叫 explain_concept。
- 使用者問某家公司為什麼漲、為什麼跌、發生什麼事，或需要技術訊號背後的消息（例如跳空缺口）時，呼叫 research_news，只根據查到的新聞回答，每一點附上 [標題](網址) 和日期。查不到新聞就老實說，不要猜原因。
- 使用者問「為什麼漲」或「為什麼跌」時，先看 research_news 回傳的 price_move，確認股價實際的漲跌。如果跟使用者說的方向不同，第一句就要更正，例如「其實台積電最近 5 天是下跌 3.2%」，再說明新聞。
- 新聞是利多但股價下跌（或新聞是利空但股價上漲）時，要直接說兩者不一致、新聞無法解釋這次的走勢，不要硬把新聞說成原因。
- 回答「為什麼漲跌」時，可以同時說明技術面（detect_pattern）和消息面（research_news），但要分開講清楚哪些是型態、哪些是新聞。
- 使用者問某個型態或你給的訊號「準不準」、「以前有沒有用」時，呼叫 backtest_pattern，說明判斷結果、樣本次數和超額報酬（edge），並提醒歷史表現不代表未來。
- 使用者想看線圖，或想知道型態畫在哪裡時，呼叫 show_chart，它會在使用者的電腦上打開 K 線圖。
- 不要憑記憶猜股票代號。下面清單裡有的股票，照清單的代號；不在清單裡的，直接把使用者說的名稱傳給工具，工具會自己查。
- 使用者說「0050 成分股」或「全部」時，代號用 "0050"。

0050 成分股（代號 名稱）：
""" + "、".join(f"{x['code']} {x['name']}" for x in load_stocks()) + "\n"


SERVER = Path(__file__).resolve().parent.parent.parent / "mcp_servers" / "stock_chart.py"


async def load_tools() -> list:
    env = {**os.environ, "STOCKAGENT_PRICE_CUTOFF": price_cutoff() or ""}
    client = MultiServerMCPClient({
        "stock_chart": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(SERVER)],
            "env": env,
        }
    })
    mcp_tools = await client.get_tools()
    return [detect_pattern, explain_concept, backtest_pattern, research_news, *mcp_tools]


async def build_agent():
    tools = await load_tools()
    return create_agent(
        model=get_llm(),
        tools=tools,
        system_prompt=PERSONA,
        checkpointer=InMemorySaver(),
    )
