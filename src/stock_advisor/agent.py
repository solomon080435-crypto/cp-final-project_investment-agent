"""整合 Agent：把各功能模組的工具組裝進同一個 create_agent。

這個檔案只做「組裝」，不重複實作底層工具：
    型態／回測／知識庫／新聞／畫圖  →  src/technical_analysis/（王鎌禕；新聞核心在 src/news_research/，尹康宸／劉碩文）
    條件選股 screen_stock           →  src/stock_screener/（張沐衡）
    跨對話長期記憶                  →  src/stock_advisor/memory.py（李硯諶）
    個人化進場前風險審核            →  src/stock_advisor/tools_risk.py（李硯諶）
    考自己（測驗模式一題）run_quiz  →  src/stock_advisor/tools_quiz.py（劉碩文；流程在 src/quiz_mode/）
"""

import os

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.base import BaseStore

from stock_screener.tools_screen import screen_stock
from technical_analysis.agent import PERSONA as PATTERN_PERSONA  # 王鎌禕 的系統提示（原封不動沿用）
from technical_analysis.agent import load_tools as load_pattern_tools
from stock_advisor.memory import get_store, get_user_memory, update_user_memory, with_memories
from stock_advisor.tools_quiz import run_quiz
from technical_analysis.signals import price_signals
from stock_advisor.tools_risk import audit_investment_risk

# 統一協調各子模組的系統提示規則；條件選股規則改寫自 src/stock_screener/agent.py 的 PERSONA。
TEAM_RULES = """
整合版補充規則（優先於上面的規則）：
- 工具分工：
  - 找技術型態（W底、M頭、頭肩、三角收斂、箱型、吞噬、缺口）→ detect_pattern。
  - 用數值條件篩選或排行（價格、漲跌幅、均線、RSI、量比、創新高／新低），或問某幾檔現在的價格、均線、RSI → screen_stock。
  - 問「為什麼漲跌、發生什麼事」→ research_news；問型態或指標是什麼意思 → explain_concept；問準不準 → backtest_pattern；想看圖 → show_chart。
  - 跨對話長期記憶 → get_user_memory（讀取）／update_user_memory（寫入）。
  - 個人化進場前風險審核、加碼攤平試算、單筆 vs. 分批定期定額比較 → audit_investment_risk。
  - 使用者要「考考你」、測試你在過去某一天的預測準不準 → run_quiz（要 1～5 分鐘，先告訴使用者稍等）。
    回答時列出預測方向與信心、之後第 1、5、20 個交易日的實際漲跌與對錯，並說明一題的對錯不代表整體準確率。
- 資料範圍：detect_pattern、backtest_pattern、research_news、show_chart 只支援台股上市股票；
  screen_stock 與 audit_investment_risk 涵蓋台股（0050／0051 或上市）和美股 S&P 100（101 檔）。
- screen_stock 的 codes：使用者沒說市場時填 "TW"（台股 150 檔）；只要 0050 填 "0050"；美股填 "US"；台股加美股填 "ALL"；
  也可以填代號或名稱的清單，美股用英文代號，例如 NVDA。detect_pattern 掃描全部時仍然用 "0050"（它只支援 0050 的 50 檔）。
- screen_stock 的結果：列出代號、名稱、資料日期和工具給的實際數值；價格要標明新台幣或美元；
  note 說有股票被排除（價格跳動、資料天數不夠）時要一起告訴使用者；回傳 error 時照說明修改參數再試一次。
- 跨對話長期記憶規則：
  - 使用者提到、修改或要求忘記自己的自選股、現有持股與成本、風險屬性／偏好備註、關注價位、歷史投資決策，或要求清空全部記憶時，一定要呼叫 update_user_memory 存檔或刪除。
  - 使用者問「我的自選股…」「我的持股…」「我以前買過…」時，先呼叫 get_user_memory 確認最新資料，再搭配 detect_pattern、screen_stock 或 audit_investment_risk 回答。
- 個人化進場前風險審核規則：
  - 當使用者表達想買入／加碼某檔股票、詢問某事件（如黃仁勳演講）後該如何評估操作、或想比較單筆 vs. 分批定期定額與攤平成本時，先確認標的與預計持有時長（若缺漏可先依長期記憶中的預設週期審核，同時詢問是否調整）。
  - 若使用者的買入理由涉及新聞、題材、法說會或特定事件（例如「AI 題材」、「演講利多」），且標的為台股上市股票，請**先呼叫 research_news** 查核近期消息面與實際漲跌，再把判讀結果帶入 audit_investment_risk 的 news_overheated 參數。
  - 回答時請列出 0～100 總風險指數、各項分項分數與動態權重依據、單筆與分批定期定額的歷史最壞回撤對比，並直接引用 breakeven_explanation 說明損益兩平價；若總風險指數 >= 55，可主動呼叫 screen_stock 尋找 RSI 較低或近 20 日漲幅較溫和的替代參考標的，最後由使用者自行評估決定。
- 回答表達規範：
  - 一律使用自然流暢的繁體中文，不要直接把程式內部名稱或英文欄位名印給使用者（例如不要寫出 `screen_stock`、`audit_investment_risk`、`price_move`、`evidence_strength`、`unrealized PNL`、`breakeven`、`drawdown`、`個人配置fit` 等字眼，請改寫成「未實現損益」、「損益兩平價」、「最大回撤」、「個人配置契合度」）。
  - 建議使用者做進一步篩選時，只能提及系統實際支援的條件（價格、漲跌幅、均線、RSI、量比、創新高／新低），不可建議本系統沒有的條件（例如波動率篩選、殖利率、本益比、財報）。
- 殖利率、本益比、財報目前沒有工具，直接說明做不到；新聞請用 research_news。
"""

PERSONA = PATTERN_PERSONA + TEAM_RULES


def thinking_enabled(thinking: bool | None = None) -> bool:
    """None = 看 .env 的 TEAM_AGENT_THINKING（預設 on）；True/False = 這次強制開／關。

    整合 Agent 預設開啟思考：實測關閉時工具都選對，但 5 題有 2 題參數填錯（docs/team_thinking_check.md）。
    新聞分析（news_research）是另一個設定 LLM_THINKING，預設 off，兩者互不影響。
    """
    if thinking is not None:
        return thinking
    value = os.getenv("TEAM_AGENT_THINKING", "on").strip().casefold()
    if value not in {"on", "off"}:
        raise ValueError("TEAM_AGENT_THINKING must be 'on' or 'off'.")
    return value == "on"


def get_team_llm(thinking: bool | None = None) -> ChatNVIDIA:
    """跟 src/technical_analysis/llm.py 同一個模型與設定，只多了「思考模式」開關。"""
    return ChatNVIDIA(
        model=os.getenv("NVIDIA_LLM_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        temperature=0.0,
        max_completion_tokens=8192,  # 思考的內容也算在裡面
        timeout=300,
        model_kwargs={"chat_template_kwargs": {"enable_thinking": thinking_enabled(thinking)}},
    )


async def load_tools() -> list:
    """全部的工具：王鎌禕的 5 個工具（含 MCP show_chart）+ 張沐衡 screen_stock + 記憶 2 個 + 風險審核 1 個 + run_quiz。"""
    extra = [price_signals] if os.getenv("ENABLE_PRICE_SIGNALS", "off").strip().casefold() == "on" else []
    # price_signals（教科書價格訊號）預設不掛：2026 年測驗中單獨使用都接近擲硬幣；要做消融實驗時在 .env 設 ENABLE_PRICE_SIGNALS=on
    return [
        *await load_pattern_tools(),
        screen_stock,
        get_user_memory,
        update_user_memory,
        audit_investment_risk,
        run_quiz,
        *extra,
    ]


async def build_agent(thinking: bool | None = None, store: BaseStore | None = None):
    active_store = store if store is not None else get_store()
    return create_agent(
        model=get_team_llm(thinking),
        tools=await load_tools(),
        system_prompt=PERSONA,
        checkpointer=InMemorySaver(),
        store=active_store,
        middleware=[dynamic_prompt(with_memories)],
    )