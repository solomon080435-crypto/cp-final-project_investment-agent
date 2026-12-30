# 個人化投資風險審核 Agent 系統（StockAgent）

> **國立臺灣大學電機工程學系 115-1 計算機程式設計 期末專題（5 人小組）**
> 本系統僅提供投資資訊整理、技術訊號偵測、歷史回測統計與進場前風險試算，**不構成任何投資或買賣建議**。

本專案是一套整合 **10 個工具**的繁體中文智慧投資研究與風險審核系統，涵蓋 **台股上市（含 0050／0051 共 150 檔與其餘上市股自動補抓）** 及 **美股 S&P 100（101 檔）**，支援 **FastAPI 網頁介面** 與 **終端機互動模式**，並具備 **跨對話長期記憶**、**全工具確定性數字核查**、**MCP K 線繪圖** 與 **無未來資訊洩漏的歷史回測測驗模式**。

---

## 一、團隊分工摘要

完整檔案負責人與貢獻明細請見 [CONTRIBUTION.md](CONTRIBUTION.md)；專案演進紀錄請見 [history.md](history.md)。

| 組員 | 核心負責模組 | 主要目錄 |
|---|---|---|
| **尹康宸** | 新聞本地 RAG 與檢索流程（RAG 優先 → 不足上網＋多源實測）、跨對話長期記憶系統（W15 `SqliteStore` 架構） | [`src/news_research/`](src/news_research/README.md)、[`src/stock_advisor/memory.py`](src/stock_advisor/memory.py) |
| **王鎌禕** | 10 種技術型態偵測、歷史回測、技術知識庫 RAG、MCP K 線繪圖與 `research_news` 整合 | [`src/technical_analysis/`](src/technical_analysis/README.md)、`mcp_servers/` |
| **張沐衡** | 跨市場條件選股引擎（`screen_stock`）與台美股 251 檔股價資料庫建置 | [`src/stock_screener/`](src/stock_screener/README.md)、`scripts/screener/` |
| **劉碩文** | 新聞最終版上網檢索與公司名／引用核查（v0.2.0）、跨模組整合與歷史回測測驗模式 | [`src/news_research/`](src/news_research/README.md)、[`src/quiz_mode/`](src/quiz_mode/README.md) |
| **李硯諶** | 個人化進場前風險審核與策略模擬、全工具數字核查、整合版網頁介面、記憶初版與跨套件工程重構 | [`src/stock_advisor/`](src/stock_advisor/README.md)、`tests/team/` |

---

## 二、核心功能與 10 個工具總覽

整合版主系統（`stock_advisor`）將底層各模組的 10 個工具統一交由 LangChain `create_agent` 調度，並透過 `verify.py` 在每次回答後自動以程式比對所有關鍵數字是否具工具依據（防幻覺）：

| 類別 | 工具名稱 | 功能說明 | 支援市場 | 所屬模組 |
|---|---|---|---|---|
| **進場風險審核** | `audit_investment_risk` | 依持有週期動態配權算出 0～100 總風險指數、加碼攤平新均價與損益兩平價、單一持股集中度、單筆 vs. 分批定期定額（DCA）歷史回撤壓力測試 | 台股上市＋美股 S&P 100 | `stock_advisor` |
| **跨對話長期記憶** | `get_user_memory` / `update_user_memory` | 以 LangGraph `SqliteStore` 存於 `data/memory.db`，搭配 `ToolRuntime` 與 `@dynamic_prompt(with_memories)` 每輪即時注入系統提示，支援完整增刪改查與清空 | 全市場 | `stock_advisor` |
| **技術型態偵測** | `detect_pattern` | 偵測 10 種經典型態（W 底、M 頭、三重底頂、頭肩底頂、三角收斂、箱型、吞噬、缺口），附突破日 5 日量比與除權息假缺口警示 | 台股上市（掃描預設 0050） | `technical_analysis` |
| **型態歷史回測** | `backtest_pattern` | 查詢各型態確認後 5／10／20 交易日的歷史勝率、平均報酬與相對於基準的超額報酬（Edge） | 台股 0050 | `technical_analysis` |
| **知識庫 RAG** | `explain_concept` | 從 30 則繁中技術分析知識庫透過 Chroma 檢索＋NVIDIA Rerank 解釋型態、指標與市場心理 | 通用 | `technical_analysis` |
| **K 線圖（MCP）** | `show_chart` | 透過 FastMCP Server 繪製標記轉折點、頸線與確認／失敗價位虛線的 K 線圖（支援本機開圖與網頁內嵌） | 台股上市 | `mcp_servers/stock_chart.py` |
| **多源新聞查核** | `research_news` | 經 TWSE／Finnhub 驗證公司身分，結合 Chroma RAG 與多源即時新聞，附實際 1／5／20 日漲跌幅與資料廣度，具防提示注入隔離 | 台股上市（獨立新聞版支援跨市場） | `technical_analysis` ＋ `news_research` |
| **跨市場條件選股** | `screen_stock` | 以價格、漲跌幅、均線、RSI、量比、創新高／新低篩選或排行，自動對齊共同交易日並排除未還原價格異常跳動 | 台股 150 檔＋美股 S&P 100 | `stock_screener` |
| **考自己（測驗模式）** | `run_quiz` | 使用者說「考考你」時，用全新的 Agent 在獨立子行程裡只看指定期間的資料做預測，程式讀取預測並用截止日後 1／5／20 個交易日的實際漲跌計分 | 台股上市＋美股 S&P 100 | `stock_advisor` ＋ `quiz_mode` |

### 你可以這樣問整合版 Agent

| 提問範例 | 觸發工具 |
|---|---|
| 「記一下我的風險屬性偏保守，目前持有台積電 1000 股均價 1800 元」 | `update_user_memory` |
| 「我現在想再投入 20 萬買台積電放一個月，看好 AI 題材，幫我做進場前風險審核並畫出線圖」 | `research_news` → `audit_investment_risk` → `show_chart`（高風險時連動 `screen_stock`） |
| 「0050 成分股裡目前有哪些出現 W 底？」 | `detect_pattern` |
| 「台股 RSI 低於 30 且站上月線的有哪些？」／「美股最近一個月漲最多的 5 檔」 | `screen_stock` |
| 「台積電最近為什麼跌？」 | `research_news` |
| 「頭肩頂為什麼代表偏空？」／「W 底在過去準不準？」 | `explain_concept` / `backtest_pattern` |

---

## 三、專案結構

每個套件資料夾內皆附有專屬繁體中文 `README.md`，詳述該模組各檔案協作方式：

```text
.
├── README.md                     本專案總覽與安裝部署指南
├── CONTRIBUTION.md               5 位組員分工與各檔案負責人對照表
├── history.md                    專案完整變更歷程
├── pyproject.toml / uv.lock      uv 套件依賴與 CLI 指令入口設定
├── .env.example / .gitignore     環境變數範例與 Git 忽略規則（保護金鑰與個人記憶）
├── mcp_servers/
│   └── stock_chart.py            FastMCP 伺服器：提供 show_chart 繪製 K 線圖工具
├── src/
│   ├── stock_advisor/            ★ 整合主系統：10 工具 Agent、長期記憶、風險審核、數字核查與網頁介面
│   │   └── static/index.html       整合版前端網頁（含即時記憶面板、內嵌 K 線圖與核查燈號）
│   ├── news_research/            多來源新聞檢索、公司驗證、Chroma RAG、引用核查與獨立新聞網頁
│   ├── technical_analysis/       10 種技術型態偵測、歷史回測、知識庫 RAG+Rerank、K 線繪圖與新聞封裝
│   ├── stock_screener/           跨市場條件選股（台股 150＋美股 S&P 100）與免金鑰範例
│   └── quiz_mode/                歷史回測測驗模式（跨套件時間鎖定＋自動對答案）
├── data/                         共用資料庫（詳見 data/README.md）
│   ├── prices/                     251 檔台美股歷史日線股價 JSON
│   ├── stocks.json / stocks_all.json  0050 與全 251 檔成分股名單
│   ├── knowledge.json              30 則技術分析知識原文
│   ├── meta.json                   台股證交所補抓進度紀錄
│   ├── chroma/                     本地 RAG 向量索引（自動生成，Git 忽略）
│   ├── memory.db                   個人跨對話長期記憶 SQLite（SqliteStore，Git 忽略）
│   ├── backtest.json / registry/   回測與上市櫃公司名單快取（自動生成，Git 忽略）
│   └── plots/                      MCP 產生的 K 線圖 PNG（自動生成，Git 忽略）
├── scripts/                      手動維護與評測腳本
│   ├── pattern/                    建知識庫索引（build_knowledge.py）、預抓新聞、回測與調參
│   ├── screener/                   每日更新台美股股價（update_daily.py / fetch_history.py / fetch_us.py）
│   ├── news/ & team/               思考模式開／關基準評測腳本
├── tests/                        單元與整合測試（news / screener / team）
└── docs/                         思考模式實測報告、新聞變更紀錄與 Demo 講稿
```

---

## 四、環境安裝與專案部署

### 1. 前置需求（Mac / Windows 通用）

- **Python 3.12 ~ 3.13**
- **[uv](https://docs.astral.sh/uv/)**（套件與虛擬環境管理工具）
  - macOS / Linux：`curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Windows（PowerShell）：`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - *(Windows 若執行時遇到 `os error 4551`，請關閉「智慧型應用程式控制」。)*

**需要安裝的套件**：全部列在 `pyproject.toml`，執行 `uv sync` 會自動安裝，不用一個一個裝。主要有：

| 用途 | 套件 |
| :--- | :--- |
| Agent 與模型 | `langchain`、`langchain-nvidia-ai-endpoints`、`langgraph-checkpoint-sqlite`、`python-dotenv` |
| 新聞搜尋與 RAG | `langchain-chroma`、`langchain-text-splitters`、`feedparser`、`googlenewsdecoder`、`trafilatura`、`rapidfuzz`、`requests` |
| 網頁介面 | `fastapi`、`uvicorn` |
| 技術分析、選股與 K 線圖 | `pandas`、`numpy`、`matplotlib`、`mcp`、`langchain-mcp-adapters`、`truststore` |

> 如果是解壓縮 zip 取得專案，可以跳過第 2 步，直接在專案資料夾從第 3 步開始。

### 2. 從 GitHub 拉取與協作步驟

```bash
# 首次下載專案（組員或新環境）
git clone https://github.com/<帳號>/<倉庫名稱>.git
cd <倉庫名稱>

# 之後每次開發前先同步最新進度
git pull origin main
```

> **協作建議**：開發新功能時建議另開分支（`git checkout -b feat/你的功能`）再透過 Pull Request 合併；若修改了 `pyproject.toml` 或重命名套件，拉取後請重新執行一次 `uv sync`。

### 3. 安裝依賴與設定金鑰

```bash
# 1. 建立虛擬環境並安裝所有依賴與 CLI 指令
uv sync

# 2. 複製環境變數範例檔
# macOS / Linux：
cp .env.example .env
# Windows (PowerShell)：
Copy-Item .env.example .env
```

打開 `.env` 填入你自己的 API 金鑰（不要加引號）：
- `NVIDIA_API_KEY`（**必填**）：至 [build.nvidia.com](https://build.nvidia.com/) 申請，供聊天模型、NVIDIA Embedding 與 Rerank 共用。
- `GEMINI_API_KEY`（**必填**）：至 [aistudio.google.com](https://aistudio.google.com/) 免費申請，供新聞與知識庫的 Embedding 使用（目前預設；改用其他供應商見下方）。
- `FINNHUB_API_KEY`（**選填**）：供新聞研究驗證美股與海外公司名稱（未填仍可正常運作）。
- **Embedding 備援與離線切換（`EMBED_PROVIDER`）**：`.env.example` 目前設為 `gemini`（NVIDIA Embedding 自 2026-12-18 起停用），所以要填 `NVIDIA_API_KEY` 和 `GEMINI_API_KEY` 兩個金鑰；也可以於 `.env` 改切換：
  - **Google Gemini 雲端（免費額度、免裝新套件）**：設 `EMBED_PROVIDER=gemini` 並填入 `GEMINI_API_KEY`（預設 `gemini-embedding-001`）。
  - **本機高精雙語模型（免 API Key、自動偵測 GPU、支援斷網離線）**：先執行 `uv sync --extra local-embed`，設 `EMBED_PROVIDER=local`（預設 `BAAI/bge-m3`，亦支援 `Qwen/Qwen3-Embedding-0.6B`；可設 `HF_HOME=D:\hf_cache` 將模型快取改存其他磁碟，不會放進專案資料夾）。
  - **知識庫 Rerank（`RERANK_PROVIDER`）**：`.env.example` 目前設為 `gemini`，請小型 Gemini 模型把查到的 8 段排序後取前 3 段（Gemini API 沒有專用的 rerank 模型）；NVIDIA 恢復後可改回 `nvidia`。只影響 `explain_concept`。
  - 所有模型的 Chroma 向量庫會自動分置於 `data/chroma/<provider>__<model>/`，互相隔離、切換免刪舊庫；知識庫 `explain_concept` 若遇空庫會自動建置，且在 NVIDIA Rerank 異常或 `RERANK_ENABLED=off` 時自動降級回傳 Embedding Top-3。

### 4. 建立技術分析知識庫 RAG 索引（建議首次預建）

因為 `data/chroma/` 不上傳至 GitHub，首次安裝、切換 `EMBED_PROVIDER` 或修改 `data/knowledge.json` 後，建議先預建一次向量索引（首次使用本機模型時會順便自動下載權重至系統快取；若忘記預建，`explain_concept` 查詢時也會自動建立）：

```bash
uv run python scripts/pattern/build_knowledge.py
```

---

## 五、啟動與使用方式

### 1. 網頁介面（推薦）

> **注意**：`index.html` 屬於前端介面，必須由 FastAPI 後端啟動後透過 `http://127.0.0.1:8000/` 存取，**直接雙擊 HTML 檔案無法執行程式**。

```bash
# 整合版個人化投資風險審核網頁（10 個工具＋測驗按鈕＋即時長期記憶側欄＋內嵌 K 線圖＋數字核查燈號）
uv run uvicorn stock_advisor.web:app --reload
# → 瀏覽器開啟 http://127.0.0.1:8000/

# 獨立版多來源新聞研究網頁（支援串流思考與逐條引用核查）
uv run uvicorn news_research.api:app --reload
# → 瀏覽器開啟 http://127.0.0.1:8000/
```

### 2. 終端機指令總覽（CLI）

| 指令 | 功能說明 |
|---|---|
| `uv run stock-advisor` | **整合版主系統**：一次使用全部 10 個工具（思考模式預設開啟，加 `--no-thinking` 關閉） |
| `uv run stock-advisor --quiz 20261020~20261030 --stock 2330` | **整合版測驗模式（指定股票）**：股票、日期、問題都由程式決定，鎖定所有新聞、股價、回測、K 線圖與長期記憶於指定期間，程式讀取預測並計分 |
| `uv run stock-advisor --quiz 20261020~20261030 "問題"` | **整合版測驗模式（自由提問）**：股票由 Agent 自己判斷 |
| `uv run quiz-batch data/quiz_questions/eval_2026.csv --limit 50` | **批次測驗**：324 題正式評估，可分次、續跑；結果寫進 CSV 並印出命中率與「永遠猜漲」比較（`--summary-only` 只看摘要） |
| `uv run stock-advisor-tools` | **免 LLM 檢查工具列表**：列出整合版掛載的全部 10 個工具、來源（Python／MCP）與參數（加 `--brief` 精簡顯示） |
| `uv run stock-advisor-memory` | **免 LLM 查看／清空記憶**：檢視 `data/memory.db`（`SqliteStore`）內的偏好、自選股、持股、提醒與決策日誌（加 `--clear` 清空、`--json` 原始 JSON） |
| `uv run stock-advisor-prompt` | **免 LLM 檢視動態系統提示**：檢視啟動時組裝的完整 System Prompt 與長期記憶摘要（加 `--memory-only` 只看記憶區塊、`--raw` 原始全文） |
| `uv run news-research chat` | **獨立新聞研究（終端機）**：思考模式預設關閉，加 `--thinking` 單次開啟 |
| `uv run news-research --quiz 20260917~20260929 "問題"` | **獨立新聞測驗模式**：僅檢索該區間新聞並輸出預測 |
| `uv run news-research index <檔案路徑>` | 匯入本地 `.txt`/`.md`/`.json` 文件至新聞 Chroma RAG |
| `uv run technical-analysis` | **獨立技術分析 Agent**：僅啟用型態、回測、知識庫、新聞與 MCP K 線圖 5 工具 |
| `uv run stock-screener` | **獨立條件選股 Agent**：僅啟用跨市場 `screen_stock` 對話篩選 |
| `uv run stock-screener-try` | **免金鑰條件選股範例**：不需 API Key，直接以真實股價跑 8 組選股範例（亦可自訂參數如 `codes=US rsi_max=30`） |

---

## 六、思考模式與測驗模式

### 思考模式（兩組設定獨立運作，互不干擾）

| 模式 | 預設狀態 | 原因 | 單次切換 | 修改預設（`.env`） |
|---|---|---|---|---|
| **整合版（`stock-advisor`／網頁）** | **開啟** | 實測關閉時較容易填錯複雜工具參數（見 `docs/team_thinking_check.md`） | `--no-thinking` 或取消勾選「思考模式」 | `TEAM_AGENT_THINKING=off` |
| **獨立新聞版（`news-research`）** | **關閉** | 速度提升 2～14 倍且準確度無明顯損失（見 `docs/news/thinking_benchmark.md`） | `--thinking` 或勾選「思考模式」 | `LLM_THINKING=on` |

### 測驗模式（歷史回測與自動對答案）

```bash
uv run stock-advisor --quiz 20261020~20261030 --stock 2330      # 指定股票（建議）
uv run stock-advisor --quiz 20261020~20261030 "台積電最近的新聞和技術面看起來如何？之後一個月會漲嗎？"
uv run quiz-batch data/quiz_questions/eval_2026.csv --limit 50   # 批次正式評估
```

- **時間統一**：全系統日期以**台灣時間（UTC+8）**為準，不受作業系統時區影響；美股因收盤為台灣隔日清晨，截止日自動提前一天。
- **防洩漏涵蓋所有工具**：新聞、台美股價、型態回測（自動停用快取即時重算）、風險審核與 MCP `show_chart` 全部鎖定在截止日（含）之前。
- **自動對答案**：回答結束後會自動列出 Agent 提及個股在截止日後第 1、5、20 個交易日的實際收盤漲跌幅。
- **知識截止警示**：若測驗結束日早於 `LLM_KNOWLEDGE_CUTOFF`，系統會主動提醒模型可能已於訓練資料中見過結果。
- **程式計分**：回答最後的「預測（測驗模式）」段落由程式讀取（讀不到會請 Agent 重寫），計分只用程式指定的股票與結束日；長期記憶在測驗中不能寫入、只看得到截止日以前的資料。
- **四種入口**：終端機 `--stock`、網頁「測驗按鈕」、聊天中說「考考你」（`run_quiz` 工具）、批次 `quiz-batch`。詳見 [`docs/quiz_mode_usage.md`](docs/quiz_mode_usage.md)、[`docs/quiz_mode_and_leakage.md`](docs/quiz_mode_and_leakage.md)，評估結果見 [`docs/quiz_results_analysis.md`](docs/quiz_results_analysis.md)。
- **不同新聞向量模型分開記錄**：切換 `EMBED_PROVIDER` 等於換一個版本的 Agent，批次結果自動寫到不同檔案（例如 `eval_2026_results_gemini.csv`）。

---

## 七、資料維護與測試

### 更新股價與預熱快取

```bash
# 更新台股 150 檔＋美股 101 檔（台股數秒完成，美股約 6～8 分鐘）
uv run python scripts/screener/update_daily.py

# 只補抓 0050 成分股歷史股價
uv run python scripts/pattern/fetch_history.py

# Demo 前 1～2 天預抓熱門股新聞進 RAG 快取
uv run python scripts/pattern/prefetch_news.py 2330 2454
```

*(註：查詢任何台股上市股票時，技術分析與風險審核工具也會自動向證交所補抓缺漏月份。詳見 [`data/README.md`](data/README.md)。)*

### 執行自動化離線測試

```bash
# 整合系統、跨對話記憶、個人化風險審核、數字核查與測驗模式（18 項）
uv run pytest tests/team

# 跨市場條件選股與股價抓檔邏輯（40 項）
uv run python tests/screener/test_tools_screen.py
uv run python tests/screener/test_fetch_history.py
uv run python tests/screener/test_fetch_us.py

# 新聞研究規劃、RAG 多供應商／降級、公司驗證、防注入提示與引用核查離線測試
uv run pytest tests/news/test_rag.py tests/news/test_quiz_and_planner.py tests/news/test_prompting.py tests/news/test_agent.py
```

---

## 八、資安注意事項

- **嚴禁上傳或分享 `.env` 與任何 API 金鑰**（也不要貼在對話或截圖中）；`.gitignore` 已預設排除 `.env`、`.venv/`、`data/chroma/`、`data/memory.db*`、`data/memory/`、`data/plots/` 等本地檔案。
- **尊重資料來源節流規範**：抓取臺灣證券交易所資料時，每次請求間隔至少 3 秒（專案內建抓價程式皆已遵守）。
