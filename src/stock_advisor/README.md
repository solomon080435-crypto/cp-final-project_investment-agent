# `stock_advisor` — 整合版個人化投資風險審核 Agent（主系統與網頁介面）

本模組是整個專案的**整合中樞與主要對外入口**。它直接複用 `technical_analysis`、`stock_screener`、`news_research` 與 `quiz_mode` 的現有能力（不重複造輪子），並在此之上補齊**跨對話長期記憶**、**個人化進場前風險審核與策略模擬**、**全工具確定性數字核查**，以及**終端機／FastAPI 網頁雙介面**，將全部 **10 個工具**整合進同一個智慧 Agent 中。

> 本系統僅提供進場前風險檢視、數據試算與資訊整理，不構成任何投資或買賣建議。

---

## 模組整合能完成的任務

將本資料夾內各支 Python 程式與前端網頁結合後，可實現以下完整體驗：

1. **10 個工具統一調度（`agent.py`）**
   - 一次掛載：
     - 來自 `technical_analysis` 與 MCP：`detect_pattern`、`backtest_pattern`、`explain_concept`、`research_news`、`show_chart`
     - 來自 `stock_screener`：`screen_stock`
     - 本模組新增：`get_user_memory`、`update_user_memory`、`audit_investment_risk`、`run_quiz`（測驗模式一題，流程在 `src/quiz_mode/`）
   - 內建跨工具協作規則：例如使用者因為某新聞／題材想買進時，會先自動查核近期新聞與實際漲跌，再將消息面熱度帶入風險審核；若風險指數偏高（≥ 55），可再自動連動條件選股尋找較溫和的替代參考標的。
2. **跨對話持久化長期記憶（`memory.py`，對齊 W15 課堂架構）**
   - 採用 **LangGraph `SqliteStore`**（`data/memory.db`）依 5 組 namespace 儲存，搭配 LangChain 1.x **`ToolRuntime`** 與 **`@dynamic_prompt(with_memories)`**，每次呼叫 LLM 前即時重讀最新記憶注入系統提示，程式重啟後仍完整保留：
     - 自選股清單（`("investor", "watchlist")`）
     - 現有持股與平均成本（`("investor", "holdings")`）
     - 風險屬性（保守／穩健／積極）、預設持有週期、特別關注訊號與備註（`("investor", "preferences")`）
     - 關注價位提醒（`("investor", "price_alerts")`）
     - 歷史投資決策與覆盤日誌（`("investor", "decisions")`，支援關鍵字與標的檢索）
   - 全部 5 類記憶皆支援完整的 **新增、更新（回報舊值）、刪除單筆與 `clear_all` 清空**。
3. **個人化進場前風險審核與策略模擬（`tools_risk.py`）**
   - 支援台股上市與美股 S&P 100，完全相容測驗模式截止日。
   - **動態權重 0～100 總風險指數**：依據預計持有時長（短線 ≤20 日／波段 ≤90 日／中長線 >90 日）自動調整技術過熱、歷史波動回撤、個人配置契合度與消息面情緒的權重。
   - **個人化部位與攤平數學試算**：自動結合長期記憶中的現有持股，精算加碼後的新平均成本、明確損益兩平價（`breakeven_explanation`）與單一標的持股集中度變化。
   - **多元策略歷史壓力測試**：以滾動歷史視窗比較「單筆 All-in 投入 vs. 分批定期定額（DCA）vs. 半倉防禦配置」的勝率、平均報酬與最壞最大回撤（MDD）。
4. **全工具確定性數字核查（`verify.py`）**
   - 不呼叫 LLM，自動把本輪「使用者提問＋記憶摘要＋所有工具回傳 JSON」組合成依據池，逐一比對回答中的百分比、小數與關鍵數字是否真有依據（允許合理四捨五入與正負號轉換），防止模型編造數字。
   - 同時負責從工具回傳（含 MCP content blocks 清單）中擷取 K 線圖檔名與新聞資料廣度。
5. **終端機與整合網頁雙介面（`chat.py`、`web.py`、`static/index.html`）**
   - **終端機版**：支援即時工具呼叫追蹤、資料廣度、自動數字核查與 `--quiz` 測驗模式。
   - **FastAPI 網頁版**：左側即時同步顯示長期記憶面板（偏好、自選股、持股、近期決策），右側提供完整對話視窗，內嵌顯示 MCP 產生的 K 線圖、資料廣度與核查燈號、工具呼叫明細，以及思考模式與測驗模式開關。

---

## 資料夾與檔案結構

```text
src/stock_advisor/
├── __init__.py          套件說明與入口
├── agent.py             整合 10 個工具與系統規則（PERSONA + TEAM_RULES）、掛載 SqliteStore 與 @dynamic_prompt(with_memories)
├── memory.py            ★ 跨對話長期記憶（SqliteStore + ToolRuntime + with_memories + 完整增刪改查與清空）
├── tools_quiz.py        run_quiz：在子行程用全新 Agent 跑一題測驗（股票與日期由程式檢查，結果由程式計分）
├── tools_risk.py        ★ 個人化進場前風險審核與單筆／定期定額策略模擬（audit_investment_risk，經 ToolRuntime 讀取記憶）
├── verify.py            全工具確定性數字核查、新聞資料廣度與 MCP K 線圖路徑擷取
├── chat.py              整合版終端機互動入口（uv run stock-advisor，亦轉接 --quiz 測驗模式）
├── inspect_cli.py       免 LLM 輕量檢查指令（stock-advisor-tools / stock-advisor-memory / stock-advisor-prompt）
├── web.py               整合版 FastAPI 後端伺服器（提供 /、/api/chat、GET/DELETE /api/memory、/api/plots/{filename}）
└── static/
    └── index.html       整合版前端網頁介面（須透過 web.py 啟動後經由瀏覽器開啟，不可直接雙擊開啟）
```

---

## 啟動與使用方式

請在專案根目錄執行（需先完成 `uv sync` 並設定 `.env`）：

### 方式一：啟動整合版網頁介面（推薦）

> **注意**：`static/index.html` 需要呼叫 Python 後端 API 才能執行工具與讀取記憶，**不能直接雙擊 HTML 檔開啟**，請先啟動 FastAPI 伺服器：

```bash
uv run uvicorn stock_advisor.web:app --reload
```

看到伺服器啟動後，用瀏覽器打開 **http://127.0.0.1:8000/** 即可使用所有功能。

### 方式二：啟動終端機互動模式

```bash
# 一般對話（思考模式預設開啟，工具參數較準確）
uv run stock-advisor

# 關閉思考模式（回應快 2～5 倍，但較容易填錯複雜工具參數）
uv run stock-advisor --no-thinking

# 啟動歷史回測測驗模式（僅看指定期間新聞與截止日前股價，回答完自動對答案）
uv run stock-advisor --quiz 20261020~20261030 "台積電最近的新聞和技術面看起來如何？之後一個月會漲嗎？"
```

### 方式三：免 LLM 輕量檢查指令（不呼叫模型、不耗 Token）

```bash
# 1. 查看整合版載入的所有工具（含 Python 工具與 MCP Server 工具）與參數
uv run stock-advisor-tools
uv run stock-advisor-tools --brief

# 2. 查看或清空 data/memory.db（SqliteStore）中的跨對話長期記憶
uv run stock-advisor-memory
uv run stock-advisor-memory --json
uv run stock-advisor-memory --clear

# 3. 檢視整合版啟動時組裝的動態 System Prompt（含長期記憶摘要）
uv run stock-advisor-prompt
uv run stock-advisor-prompt --memory-only
uv run stock-advisor-prompt --raw
```

### 相關環境變數（`.env`）

- `TEAM_AGENT_THINKING`：整合版預設思考模式（`on` 或 `off`，預設 `on`），可被指令列 `--thinking` / `--no-thinking` 或網頁勾選框單次覆蓋。
