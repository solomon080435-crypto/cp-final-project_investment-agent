# 貢獻與檔案負責人（CONTRIBUTION）

本專案為**國立臺灣大學電機工程學系 115-1 計算機程式設計期末專題**（5 人小組）。組員地位平等，「負責人」代表該模組主要作者與最熟悉該區塊的成員；標示「全組」者為共用檔案。

| 組員 | 負責項目 | 主要資料夾 | 模組說明文件 |
|---|---|---|---|
| **尹康宸** | 新聞本地 RAG 與檢索流程（RAG 優先 → 不足上網＋多源實測選型）、跨對話長期記憶系統（對齊 W15 `SqliteStore` 課堂架構） | `src/news_research/`、`src/stock_advisor/memory.py` | [src/news_research/README.md](src/news_research/README.md)、[src/stock_advisor/README.md](src/stock_advisor/README.md) |
| **王鎌禕** | 技術型態、歷史回測、知識庫 RAG＋Rerank、MCP K 線圖、`research_news` 封裝 | `src/technical_analysis/`、`mcp_servers/` | [src/technical_analysis/README.md](src/technical_analysis/README.md) |
| **張沐衡** | 跨市場條件選股、台美股股價資料庫（台股 150＋美股 101） | `src/stock_screener/`、`scripts/screener/` | [src/stock_screener/README.md](src/stock_screener/README.md) |
| **劉碩文** | 新聞研究最終版上網檢索與公司名／引用核查、專案整併、主 Agent 架構、歷史回測測驗模式（防資訊洩漏、程式計分、批次正式評估與結果分析） | `src/news_research/`、`src/quiz_mode/`、`src/stock_advisor/` | [src/quiz_mode/README.md](src/quiz_mode/README.md) |
| **李硯諶** | 個人化進場前風險審核與策略模擬、全工具確定性數字核查、整合版網頁介面、記憶初版、跨套件修補與專案重構 | `src/stock_advisor/`、`tests/team/` | [src/stock_advisor/README.md](src/stock_advisor/README.md) |

---

## 1. 每位組員的貢獻摘要

### 尹康宸：新聞本地 RAG 與整體檢索流程、跨對話長期記憶系統（W15 架構）
- **新聞 RAG 與整體檢索流程設計（`src/news_research/`）**：
  - 設計並實作核心檢索流程：**先查詢本地 Chroma RAG 向量庫 → 證據不足時才觸發上網搜尋 → 將新文章切片寫回 RAG**
  - 完成多來源新聞 API 與搜尋引擎實測選型：實測過 Bing News（發現因地區與語言設定容易混入大量無關雜訊）、Alpha Vantage News 與 Finnhub，確立多來源新聞擷取與正文解析管線
  - 建置新聞模組基礎架構（Chroma RAG、相關性與新鮮度管線、初版 FastAPI 新聞網頁、終端機 CLI 與基礎測試）
- **跨對話長期記憶系統升級（`src/stock_advisor/memory.py` 等，對齊台大電機 W15 課堂架構）**：
  - 將長期記憶底層由本地 JSON 升級為 **LangGraph `SqliteStore`（`data/memory.db`）**，依 5 組 namespace（`preferences`、`watchlist`、`holdings`、`price_alerts`、`decisions`）持久化保存並記錄時間戳記
  - 採用 LangChain 1.x **`ToolRuntime`**（工具直接存取 `runtime.store` 且自動對 LLM 隱藏參數）與 **`@dynamic_prompt(with_memories)`**（每次呼叫 LLM 前即時重讀最新記憶注入系統提示）
  - 補齊完整的 **Extract / Manage（更新回報舊值）/ Forget（刪除偏好備註、刪除單筆決策日誌、`clear_all` 一鍵清空）**，並同步支援網頁端清空按鈕與 `stock-advisor-memory`／`stock-advisor-prompt` 檢查指令

### 王鎌禕：台股技術分析、回測、知識庫與 MCP 畫圖
- `detect_pattern`：辨識 10 種技術型態，並以「收盤站上／跌破關鍵價位」說明多空情境
- `backtest_pattern`：回測各型態在訓練期與驗證期的勝率與超額報酬，完成參數調校（最小深度 8%、失敗價緩衝 0%）
- `explain_concept`：30 則繁體中文技術分析知識庫 RAG，結合 NVIDIA Rerank 重排
- `show_chart`：以 FastMCP 實作 MCP Server，繪製 K 線並標註轉折點、頸線與關鍵價位
- `research_news`：串接新聞檢索核心並附上實際股價漲跌幅（`price_move`），主動更正使用者說錯的漲跌方向
- `data.py`（證交所自動補抓與名稱查代號）、`indicators.py`（MA／KD／RSI／MACD／布林）、共用開發規範與 Demo 講稿

### 張沐衡：跨市場條件選股與股價資料庫
- `screen_stock`：以價格、漲跌幅、均線、RSI、量比、創新高／新低篩選或排行，涵蓋台股 150 檔（0050／0051）與美股 S&P 100（101 檔）
- 跨市場防呆：台美股各自對齊交易日、幣別明確標註、排除除權息／拆股造成的異常價格跳動並附註說明
- 股價資料建置：台股證交所每日收盤行情與美股 Nasdaq 歷史股價（2023-12 起），具請求節流與自動重試機制
- `try_screen`（免金鑰試用範例）、`show`（表格輸出）、40 個單元測試與股價資料說明

### 劉碩文：最終版網路新聞搜尋與核查、跨組整合與測驗模式
- **新聞分析 v0.2.0 最終版強化**（詳見 `docs/news/history.md`）：
  - 最終版多來源上網檢索管線與反思重試優化
  - 公司名稱驗證（TWSE／TPEx 官方名單＋Finnhub），自動剔除 LLM 幻覺別名；支援主題搜尋與人物標題收錄
  - 修正思考模式耗盡 Token 造成空回答的問題（獨立輸出額度＋無思考自動備援重試）
  - 固定五段式分析格式、`[n]` 編號引用、資料廣度評等與事後引用／數字自動核查
  - 測驗模式 `--quiz` 與思考模式開關效能基準實測
- **跨模組整合與測驗模式**：
  - 整合三大子系統共用套件設定與 `data/prices/`，解決撞名、重複資料、單股提前更新排擠問題與系統提示衝突
  - 統一全系統時間為台灣時間（UTC+8），並將測驗模式獨立為 `src/quiz_mode/`（跨套件截止日鎖定＋自動對答案）
- **測驗模式的評估與防洩漏（`src/quiz_mode/`、`docs/quiz_*.md`）**：
  - 固定預測格式由程式讀取與計分（`prediction.py`、`runner.py`），股票與日期由程式指定、聊天模型不能改（`assigned.py`；終端機 `--stock`、網頁測驗按鈕、`run_quiz` 工具）
  - 補上剩下的洩漏：長期記憶在測驗中不能寫入、只看得到截止日以前的資料；新聞內文提到截止日之後的內容會被截斷（`news_research/time_leak.py`）
  - 批次正式評估 `quiz-batch`（324 題、可續跑、新聞工具出錯不計分、連續失敗自動停）與結果分析（和「永遠猜漲」、動能、型態、回測篩選等不用模型的對照組比較，`scripts/team/backtest_baseline.py`）
  - 收緊數字核查（`stock_advisor/verify.py`）、修正 `news-research index` 加入的文件永遠找不到的問題、更新過時的新聞測試

### 李硯諶：個人化風險審核、數字核查、整合網頁介面與系統重構
- **個人化進場前風險審核與策略模擬（`src/stock_advisor/tools_risk.py`）**：實作 `audit_investment_risk`（支援台美股與測驗模式），依持有週期動態配置權重算出 0～100 總風險指數，計算加碼新均價與損益兩平價（`breakeven_explanation`）、單一持股集中度、歷史決策覆盤，以及單筆 vs. 分批定期定額（DCA）歷史回撤比較
- **全工具確定性數字核查（`src/stock_advisor/verify.py`）**：不靠 LLM 自動比對回答關鍵數字是否具工具依據，並解析 MCP content blocks 擷取 K 線圖檔名與新聞資料廣度
- **整合版 FastAPI 網頁介面（`src/stock_advisor/web.py`、`static/index.html`）**：支援 9 大工具統一對話、即時長期記憶側欄、內嵌 MCP K 線圖、資料廣度與核查燈號、思考／測驗模式切換與安全 Markdown 渲染
- **跨對話記憶初版與跨套件工程修補／重構**：
  - 設計記憶資料結構初版（後由尹康宸接手重構升級為 W15 `SqliteStore` 課堂架構）
  - 擴充整合 Agent 至 9 工具並加入新聞連動風險審核規則與中文表達規範
  - 透過 `STOCKAGENT_PRICE_CUTOFF` 環境變數讓 MCP `show_chart` 完整支援測驗模式
  - 補上技術型態突破日 5 日量比確認與台股疑似除權息跳空警示、外部新聞 `<untrusted_article>` 防提示注入隔離
  - 新增免 LLM 檢查指令（`inspect_cli.py`）與整合測試；完成全專案套件語意化更名、CLI 統一、文件繁中重整與 `.env.example` 資安清理

---

## 2. 各檔案負責人對照表

### `src/news_research/`（多來源新聞研究）

| 檔案 | 負責人 | 說明 |
|---|---|---|
| `rag.py`、`models.py`、`gdelt_search.py`、`google_news_search.py`、`web_search.py`、`__init__.py` | 尹康宸 | Chroma 本地 RAG、先查 RAG 不足再上網之核心架構與多源新聞基礎 |
| `agent.py`、`api.py`、`cli.py`、`config.py`、`evidence.py`、`freshness.py`、`llm.py`、`multi_news_search.py`、`relevance.py`、`tool.py`、`static/index.html` | 尹康宸（整體流程與初版）、劉碩文（最終版上網檢索與 v0.2.0 強化） | RAG 優先檢索管線、最終版多源搜尋、串流介面與測驗模式；修改歷程見 `docs/news/history.md` |
| `prompting.py` | 劉碩文（新增）、李硯諶（修改） | 五段式結構提示詞與 `<untrusted_article>` 防提示注入隔離 |
| `company_check.py`、`verification.py` | 劉碩文 | 官方公司名單查核與確定性引用核查 |
| `README.md` | 劉碩文、李硯諶 | 模組繁體中文功能與結構說明 |

### `src/technical_analysis/` 與 `mcp_servers/`（技術分析與 K 線 MCP）

| 檔案 | 負責人 | 說明 |
|---|---|---|
| `tools_knowledge.py`、`chart.py`、`rag.py`、`llm.py`、`indicators.py`、`chat.py`、`__init__.py` | 王鎌禕 | 知識庫 RAG、指標計算、K 線繪圖與終端機聊天 |
| `agent.py` | 王鎌禕（原作）、李硯諶（修改） | 啟動 MCP Server 時傳入 `STOCKAGENT_PRICE_CUTOFF` 支援測驗模式 |
| `tools_pattern.py` | 王鎌禕（原作）、李硯諶（修改） | 10 種型態偵測；補上突破日 5 日量比確認與除權息假缺口警示 |
| `tools_news.py` | 王鎌禕（原作）、劉碩文（整合）、李硯諶（修改） | 串接 `news_research`；新增 `evidence_strength` 與防注入隔離 |
| `data.py` | 王鎌禕（原作）、劉碩文（整合）、李硯諶（修改） | 證交所補抓、台灣時間、測驗截止日與環境變數支援 |
| `backtest.py`、`tools_backtest.py` | 王鎌禕（原作）、劉碩文（整合） | 型態回測邏輯、台灣時間與測驗模式重算分支 |
| `mcp_servers/stock_chart.py` | 王鎌禕 | FastMCP `show_chart` 伺服器 |
| `README.md` | 王鎌禕、李硯諶 | 模組繁體中文功能與結構說明 |

### `src/stock_screener/`（跨市場條件選股）

| 檔案 | 負責人 | 說明 |
|---|---|---|
| `tools_screen.py`、`data.py` | 張沐衡（原作）、劉碩文（整合調整） | `screen_stock`、共同交易日對齊與測驗模式截止日 |
| `indicators.py`、`llm.py`、`agent.py`、`chat.py`、`show.py`、`try_screen.py`、`__init__.py` | 張沐衡 | 技術指標、免金鑰範例、表格輸出與獨立選股 Agent |
| `README.md` | 張沐衡、李硯諶 | 模組繁體中文功能與結構說明 |

### `src/stock_advisor/` 與 `src/quiz_mode/`（整合主系統與測驗模式）

| 檔案 | 負責人 | 說明 |
|---|---|---|
| `stock_advisor/__init__.py` | 劉碩文 | 整合套件入口 |
| `stock_advisor/memory.py` | 尹康宸（W15 `SqliteStore` 課堂架構升級）、李硯諶（初版） | `SqliteStore`（`data/memory.db`）、`ToolRuntime`、`with_memories` 動態提示詞與完整增刪改查／清空 |
| `stock_advisor/agent.py`、`chat.py` | 劉碩文（原作）、李硯諶（9 工具整合）、尹康宸（`store`＋`dynamic_prompt` 串接） | 9 工具組裝、動態記憶注入、新聞→風險審核規則與終端機核查輸出 |
| `stock_advisor/tools_risk.py`、`verify.py` | 李硯諶 | 個人化風險審核（支援 `ToolRuntime` 讀取記憶）與全工具確定性數字核查 |
| `stock_advisor/web.py`、`static/index.html`、`inspect_cli.py`、`README.md` | 李硯諶（原作）、尹康宸（記憶清空 API 與 CLI 對接） | 整合版 FastAPI 網頁介面、免 LLM 檢查指令與模組說明 |
| `quiz_mode/answer_key.py`、`__init__.py`、`README.md` | 劉碩文、李硯諶 | 自動對答案邏輯與模組說明 |
| `quiz_mode/session.py`、`cli.py` | 劉碩文（原作）、李硯諶（修改） | 跨套件時間鎖定與 MCP `show_chart` 測驗模式整合 |

### 腳本、測試、資料與共用文件

| 檔案 | 負責人 |
|---|---|
| `scripts/pattern/*` | 王鎌禕 |
| `scripts/screener/*`、`tests/screener/*` | 張沐衡（劉碩文協助路徑與台灣時間調整） |
| `scripts/news/compare_thinking.py`、`scripts/team/compare_thinking.py` | 劉碩文 |
| `tests/news/test_evidence.py`、`test_gdelt_search.py`、`test_google_news_search.py`、`test_rag.py`、`test_web_search.py` | 尹康宸 |
| `tests/news/test_agent.py` | 尹康宸（劉碩文配合新介面更新） |
| `tests/news/test_quiz_and_planner.py`、`test_prompting.py` | 劉碩文 |
| `tests/team/test_team_agent.py` | 劉碩文（原作）、李硯諶（更新為 9 工具驗證） |
| `tests/team/test_memory_and_risk.py` | 李硯諶（原作）、尹康宸（`SqliteStore`＋`dynamic_prompt` 測試） |
| `data/prices/*`、`data/stocks.json`、`data/stocks_all.json`、`data/README.md` | 張沐衡（王鎌禕補抓程式共用寫入；李硯諶／尹康宸擴充說明） |
| `data/knowledge.json`、`data/meta.json` | 王鎌禕 |
| `docs/news/*`、`docs/team_thinking_check.md` | 劉碩文 |
| `docs/pattern_demo_script.pdf` | 王鎌禕 |
| `pyproject.toml`、`uv.lock`、`.env.example`、`.gitignore`、`README.md`、`CONTRIBUTION.md`、`history.md` | **全組**（劉碩文起草，李硯諶與尹康宸擴充與重構） |
