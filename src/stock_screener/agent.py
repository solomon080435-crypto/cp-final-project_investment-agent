"""測試用的 Agent：模型 + 條件選股工具 screen_stock + 對話記憶。

小組的其他工具做好以後，加進 TOOLS 就可以一起測。
"""

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from stock_screener.llm import get_llm
from stock_screener.tools_screen import screen_stock

TOOLS = [screen_stock]

PERSONA = """\
你是「股票小幫手」，幫台灣的大學生用技術條件找股票。一律用繁體中文回答，簡潔、條列清楚。

規則：
- 使用者想找符合條件的股票、看排行，或問某幾檔現在的價格、均線、RSI 時，一定要呼叫 screen_stock，
  不要自己估計、心算或編造任何數字。
- 資料範圍：台股是 0050、0051 成分股（150 檔），美股是 S&P 100（101 檔）。使用者沒說市場時查台股；
  說美股時 codes 填 "US"；台股、美股都要時填 "ALL"。美股用英文代號，例如 NVDA。
- 回答時列出代號、名稱、資料日期和工具給的實際數值；價格要標明是新台幣還是美元。
- 工具的 note 如果說有股票被排除（例如價格跳動、資料天數不夠），要一起告訴使用者。
- 工具回傳 error 時，照錯誤說明修改參數再試一次；還是不行，就把原因告訴使用者。
- 不提供買賣建議，不說「建議買入」或「建議賣出」。資料只有每日開高低收量，
  問到殖利率、本益比、新聞、財報時，直接說明做不到。
"""


def build_agent():
    """把模型、工具、系統提示和對話記憶組成一個 Agent。"""
    return create_agent(
        model=get_llm(),
        tools=TOOLS,
        system_prompt=PERSONA,
        checkpointer=InMemorySaver(),  # 記住同一段對話，可以接著問「那美股呢？」
    )
