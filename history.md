# Change history（專案變更紀錄）

各子模組詳細紀錄：新聞分析早期歷程見 `docs/news/history.md`。

## 2026-12-20 (4) — 海報加入盲測評估（劉碩文）

| 項目 | 內容 |
|---|---|
| `poster/方案2.html` | 新增「05 盲測評估」：永遠猜漲、Agent 完整版、Agent 只用新聞、型態多數決、最佳教科書指標的 1／5／20 日命中率，以及測驗設計、結果與結論；原 05／06 改為 06／07；十大工具表加 `run_quiz`；測試數 180+；版面縮小截圖與間距以放入 A1 |
| `poster/update_poster_numbers.py`（新增） | 從 `data/quiz_results/` 的結果檔重新計算並填入海報上的評估數字（只改 `data-k` 標記的數字） |

---

## 2026-12-20 (3) — 消融實驗開關、教科書價格訊號與各訊號命中率（劉碩文）

| 項目 | 內容 |
|---|---|
| `quiz-batch --tools` | 測驗 Agent 只用指定工具（例如 `--tools research_news`＝只有新聞），結果另開檔案（`…_newsonly.csv`）；沒有指定時跟原本完全一樣 |
| `src/technical_analysis/signals.py`（新增） | 11 個教科書價格訊號與 `price_signals` 工具；預設不掛給 Agent（`ENABLE_PRICE_SIGNALS=on` 才掛） |
| `scripts/team/signal_baseline.py`（新增） | 每個訊號、型態、回測篩選與 Agent 各自猜 324 題的命中率、p 值、和永遠猜漲的配對比較 |
| `docs/quiz_results_analysis.md` | 第 10 節（只有新聞的事先假設）、第 11 節（各訊號命中率） |
| 測試 | `tests/team/test_price_signals.py`、`test_quiz_tool.py` 新增消融開關測試；全部 181 項通過 |

---

## 2026-12-20 (2) — 合併測驗模式的評估工作（劉碩文）

### 為什麼
- 2026-12-16 到 12-20 之間，測驗模式在另一份資料夾（李硯諶 12-16 交付的版本）上做了很多修改，同時 GitHub 上的版本做了套件更名、W15 長期記憶、網頁串流與多供應商 Embedding。這次把兩邊合在一起，以 GitHub 版為主，測驗模式的修改全部搬過來並改成新的套件名稱。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 預測格式與程式計分 | 新增 `src/quiz_mode/prediction.py`、`runner.py`：回答最後的「預測（測驗模式）」由程式讀取，讀不到請 Agent 重寫（最多 2 次）；股票不是指定的那一檔會被退回；計分只用程式指定的股票與結束日 |
| 程式指定題目 | 新增 `assigned.py`；`stock-advisor --quiz … --stock 2330`、網頁「測驗按鈕」（`POST /api/quiz`）、`run_quiz` 工具（`src/stock_advisor/tools_quiz.py`，第 10 個工具，在子行程用全新 Agent 跑，聊天紀錄進不去） |
| 批次正式評估 | 新增 `batch.py`（`quiz-batch` 指令）與 `scripts/team/make_quiz_questions.py`（324 題）；可分次、續跑；新聞工具出錯的題目不計分、下次重跑；連續 3 題出錯就停 |
| 新聞向量模型分開記錄 | 批次結果檔依 `EMBED_PROVIDER` 分開（NVIDIA 沿用 `eval_2026_results.csv`，Gemini 寫到 `eval_2026_results_gemini.csv`）；向量庫本來就依模型分資料夾 |
| 長期記憶防洩漏（改寫成 SqliteStore 版） | `memory.py` 新增 `visible_profile()`、`visible_decisions()`：測驗中只看得到截止日以前的自選股、持股、價位提醒與決策；`update_user_memory` 在測驗中拒絕寫入；`tools_risk.py` 同步 |
| 新聞內文防洩漏 | 新增 `news_research/time_leak.py`：文章內文提到截止日之後的日期或「更新」時截斷 |
| 數字核查收緊 | `stock_advisor/verify.py` 的 `_number_supported()`：完整數字比對、容許誤差依小數位數（保留尹康宸新增的 `sub_tools` 擷取） |
| `news-research index` | 加入的文件會帶日期（`--date`，預設檔案修改日）與標題、公司名，原本沒有日期的文件永遠搜不到 |
| 不用模型的對照組 | 新增 `scripts/team/backtest_baseline.py`：型態多數決、回測篩選，只用價格檔 |
| 文件 | 新增 `docs/quiz_mode_usage.md`、`quiz_mode_and_leakage.md`、`quiz_results_analysis.md`、`poster_notes.md`、`0050_membership_notes.md`、`worklog_劉碩文.md`；更新 `README.md`、`CONTRIBUTION.md`、`src/quiz_mode/README.md`、`src/stock_advisor/README.md` |
| 測試 | 新增 `tests/team/test_quiz_tool.py`、`tests/news/test_time_leak.py`、`test_index_command.py`、`conftest.py`（新聞測試不再真的呼叫模型），記憶測試改成 SqliteStore／InMemoryStore 版 |

### 驗證
- 全部離線測試通過（`uv run pytest`，176 項）。
- 用 Gemini Embedding 實際跑一題：`uv run stock-advisor --quiz 20260622~20260703 --stock 2382`，新聞都在期間內、程式第一次就讀到預測（偏多／中），1、5、20 日後 +0.27%、+0.27%、−21.35%（對、對、錯）；Gemini 的向量庫存在 `data/chroma/gemini__gemini-embedding-001/`，和 NVIDIA 的分開。

---

## 2026-12-20 — 多供應商 Embedding 備援切換（NVIDIA／Gemini／本機 BGE-M3）、分模型 Chroma 隔離與 Rerank 自動降級

### 為什麼
- 2026-12-18 起 NVIDIA Cloud Functions（NVCF）發生部署異常，導致 `nvidia/nemotron-3.5-embed-1b`、`nvidia/nemotron-3.5-embed-8b` 與 `nvidia/nemotron-3.5-rerank-8b` 全數回傳 `400 Bad Request: DEGRADED function cannot be invoked`（而其餘舊款 NVIDIA Embedding 模型皆已退役 `404`/`410`）。
- 原先兩個 RAG 模組皆直接寫死 `NVIDIAEmbeddings(model=EMBED_MODEL)`（且預設 `truncate="NONE"`）、共用同一個 `data/chroma/` 目錄，且 `explain_concept` 在 Rerank 失敗時會直接中斷回錯，缺乏容錯與快速切換機制。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 統一 Embedding 工廠 | 新增 `src/news_research/embeddings.py`：由 `.env` 的 `EMBED_PROVIDER` 統一支援 `nvidia`（預設，並補上 `truncate="END"`）、`gemini`（直呼 Google Gemini REST API、支援 `429`/`503` 重試與向量正規化，零額外依賴）與 `local`（本機 `SentenceTransformer`，預設 `BAAI/bge-m3`，支援自動偵測 CUDA/MPS/CPU、記憶體快取模型實例、`HF_HOME` 自訂磁碟快取與 `Qwen3-Embedding` query prompt）；`src/news_research/llm.py` 與 `src/technical_analysis/rag.py` 共用同一入口 |
| 分模型 Chroma 隔離 | `chroma_dir_for()` 依 `(provider, model)` 自動將向量庫存至 `data/chroma/<provider>__<model>/`，切換模型免刪舊索引、避免維度衝突；同步更新 `src/news_research/rag.py`、`src/technical_analysis/rag.py` 與 `scripts/pattern/build_knowledge.py` |
| 知識庫自動建索引與 Rerank 降級 | `src/technical_analysis/rag.py` 的 `retrieve()` 在新模型目錄為空時自動建置 `knowledge` 索引，並新增 `RERANK_ENABLED` 開關與 `rerank_or_fallback()`；`src/technical_analysis/tools_knowledge.py` 在 Rerank 失敗或關閉時自動降級回傳 Embedding Top-3（附 cosine 相似度分數與 `rerank_used` 標記） |
| 選用依賴與文件 | `pyproject.toml` 新增 `[project.optional-dependencies]` 的 `local-embed = ["sentence-transformers>=3.0"]`（只用雲端者免裝 PyTorch）；同步更新 `.env.example`、`README.md`、`src/news_research/README.md`、`src/technical_analysis/README.md` |
| 離線測試 | `tests/news/test_rag.py` 補齊分模型 Chroma 路徑隔離、Provider 路由與 `truncate="END"`、Gemini REST API 批次／正規化／429 重試、本機 query prompt、以及知識庫空庫自動建置＋Rerank 異常降級離線測試 |

### 驗證
- 執行離線測試（`tests/news/test_rag.py` 7 項、`tests/news/test_prompting.py`、`tests/news/test_agent.py`、`tests/team/test_memory_and_risk.py`）全數通過。
- 安裝 `uv sync --extra local-embed`、於本機設定 `HF_HOME=D:\hf_cache` 下載 `BAAI/bge-m3` 並實測 `build_knowledge.py` 與 `explain_concept`（Rerank 降級）皆正常運作。

---

## 2026-12-19 (4) — 整合版介面升級：展開新聞子工具鏈、固定側欄／頂欄、粗體工具名與 SSE 串流視覺化進度

### 為什麼
- 整合版網頁（`stock_advisor.web`）與終端機原先只顯示外層工具名 `research_news`，無法直接看出該次新聞查詢是「僅命中本地 Chroma RAG（`rag_retrieve`）」還是「觸發上網搜尋（`multi_source_news_search`）並寫回 RAG（`rag_index`）」。
- 採方案 A 透傳內部子工具明細，保留原有 9 工具設計不變、不增加 LLM 決策負擔，即可於單一整合介面完整展示 RAG 優先循環。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 透傳子工具明細 | `src/technical_analysis/tools_news.py` 在 `research()` 回傳 JSON 補上 `"sub_tools": calls`（包含各步驟 `name`、`status`、`detail`） |
| 擷取與綁定 | `src/stock_advisor/verify.py` 的 `extract_turn_artifacts()` 依 `tool_call_id`（或工具名）將 `sub_tools` 與 `used_web` 掛回對應的 `tool_calls` 項目 |
| 網頁與終端機呈現 | `src/stock_advisor/static/index.html` 固定左側「長期記憶面板」與頂部「標題／開新對話欄」（僅中間對話區捲動），工具摘要列與展開明細內所有外層／內部子工具名稱皆以粗體突顯；`src/stock_advisor/chat.py` 同步縮排列印 |
| 串流視覺化進度 | `src/stock_advisor/web.py` 新增 `POST /api/chat/stream`（SSE 串流 `agent.astream(..., stream_mode="updates")`）；前端於回覆上方新增低透明度可折疊 `details.trace-box`，即時跳動顯示已耗時秒數與每一步工具／RAG／核查狀態，完成後自動折疊 |
| 離線測試 | `tests/team/test_memory_and_risk.py` 新增 `test_extract_turn_artifacts_attaches_news_sub_tools` 與 `test_web_chat_stream_emits_steps_elapsed_and_done` |

### 驗證
- 執行 `uv run pytest tests/team/test_memory_and_risk.py tests/team/test_team_agent.py -k "not test_thinking_switch"` 全部通過（21 passed）。

---

## 2026-12-19 (3) — 長期記憶全面對齊 W15 課堂架構（SqliteStore + ToolRuntime + @dynamic_prompt）與分工表更新

### 為什麼
- 原先的長期記憶採純本地 JSON 寫入且僅在 `build_agent()` 啟動時靜態注入一次系統提示，未套用課堂 W15 教導的 LangGraph `SqliteStore`、`ToolRuntime` 與 `@dynamic_prompt`，且缺乏刪除偏好備註、刪除單筆決策日誌與清空記憶功能。
- 同步更新 `CONTRIBUTION.md` 與專案文件，清楚呈現尹康宸（新聞本地 RAG 與 RAG 優先檢索流程＋多源實測選型＋W15 長期記憶系統升級）與劉碩文（最終版上網檢索與公司名／引用核查＋測驗模式）等五位組員的平衡分工。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 新增依賴 | 透過 `uv add langgraph-checkpoint-sqlite` 引入 `langgraph.store.sqlite.SqliteStore` |
| 長期記憶重構 | 改寫 `src/stock_advisor/memory.py`：使用 `SqliteStore` 儲存於 `data/memory.db`（5 組 namespace：`preferences`、`watchlist`、`holdings`、`price_alerts`、`decisions`），工具以 LangChain 1.x `ToolRuntime` 存取 `runtime.store`（自動對 LLM 隱藏），新增 `with_memories(request)` 動態提示函式，並補齊 `remove_preference`、`remove_decision`、`clear_all` 完整刪除與更新回報舊值 |
| 動態系統提示串接 | `src/stock_advisor/agent.py` 改為 `create_agent(..., store=active_store, middleware=[dynamic_prompt(with_memories)])`，每次呼叫 LLM 前即時重讀最新記憶；`tools_risk.py` 同步改由 `ToolRuntime` 讀取記憶 |
| 介面、CLI 與忽略規則 | `chat.py` 啟動時顯示已載入記憶筆數；`web.py` 與 `static/index.html` 新增 `DELETE /api/memory` 與「清空長期記憶」按鈕；`inspect_cli.py` 改以 W15 `SimpleNamespace` 方式呼叫 `with_memories()`，並修復 `tool_call_schema` 隱藏 `ToolRuntime`；`.gitignore` 新增 `data/memory.db*` |
| 文件與測試 | 更新 `CONTRIBUTION.md`、`README.md`、`src/stock_advisor/README.md`、`data/README.md`；於 `tests/team/test_memory_and_risk.py` 新增 `SqliteStore` 跨重啟持久化、完整刪除與 `create_agent`＋`ToolRuntime`＋`dynamic_prompt` 即時刷新離線測試 |

### 驗證
- 實測 `uv run stock-advisor-tools`、`stock-advisor-memory`、`stock-advisor-prompt` 運作正常且不外洩 `runtime` 參數。
- 執行離線測試 `uv run pytest tests/team/test_memory_and_risk.py tests/team/test_team_agent.py -k "not test_thinking_switch"` 全數通過。

---

## 2026-12-19 (2) — 新增免 LLM 輕量檢查指令

### 為什麼
- 方便開發除錯、展示 MCP 工具掛載與驗證長期記憶是否正確注入 System Prompt，無需消耗 LLM Token 或 API 金鑰即可在終端機直接檢查系統狀態。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 新增檢查模組 | 新增 `src/stock_advisor/inspect_cli.py`，提供 `main_tools`、`main_memory`、`main_prompt` 三個免 LLM 終端機入口 |
| 註冊 CLI 指令 | 於 `pyproject.toml` 新增 `stock-advisor-tools`（支援 `--brief`）、`stock-advisor-memory`（支援 `--clear`、`--json`）、`stock-advisor-prompt`（支援 `--memory-only`、`--raw`） |
| 文件與測試 | 更新 `README.md`、`src/stock_advisor/README.md`、`CONTRIBUTION.md` 並於 `tests/team/test_memory_and_risk.py` 補上離線驗證測試 |

### 驗證
- 執行 `uv sync` 註冊 3 個新 CLI 指令，並離線實測 `stock-advisor-tools`、`stock-advisor-memory`、`stock-advisor-prompt` 與 `pytest tests/team/test_memory_and_risk.py` 全數通過。

---

## 2026-12-19 — 專案結構重整、套件語意化更名、文件全面中文化與資安清理

### 為什麼
- 專案合併完成並補齊跨對話記憶、個人化風險審核與整合網頁後，原本的過渡期檔案（`MERGE_GUIDE.md`、各資料夾 `AFTER_MERGE.md`、`docs/news/README_previous/`、`docs/AFTER_MERGE_Yen-chen_Lee.md`）已失去存在必要。
- `src/` 底下部分套件名稱（`investment_agent`、`stockagent`、`team_agent`）過於籠統，需改為直接反映功能定位的名稱，並同步統一 CLI 指令。
- `.env.example` 意外殘留真實 API 金鑰，上 GitHub 前須徹底清理並補齊完整安裝與協作說明。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 套件與指令更名 | `src/investment_agent/` → `src/news_research/`（`news-research`）；`src/stockagent/` → `src/technical_analysis/`（`technical-analysis`）；`src/team_agent/` → `src/stock_advisor/`（`stock-advisor`）；`src/stock_screener/` 指令統一為 `stock-screener`、`stock-screener-try`；同步更新全專案 `import`、`pyproject.toml`、MCP Server、腳本與測試 |
| 清理過渡與殘留檔 | 刪除 `MERGE_GUIDE.md`、4 個套件內的 `AFTER_MERGE.md`、`docs/news/README_previous/`、`docs/AFTER_MERGE_Yen-chen_Lee.md` 及各目錄 `.DS_Store` |
| 模組文件改寫 | 全面以繁體中文改寫 `src/news_research/README.md`、`src/stock_screener/README.md`、`src/technical_analysis/README.md`，並新建 `src/stock_advisor/README.md` 與 `src/quiz_mode/README.md`，聚焦介紹模組整合功能、檔案結構與啟動指令 |
| 資料與根目錄文件 | 更新 `data/README.md` 涵蓋全部資料與長期記憶機制；重寫根目錄 `README.md`（正式定名「個人化投資風險審核 Agent 系統（StockAgent）」，補上完整架構、本地與 GitHub 協作部署流程）；更新 `CONTRIBUTION.md` 組員實名（尹康宸、王鎌禕、張沐衡、劉碩文、李硯諶）與新路徑 |
| 資安清理 | 將 `.env.example` 中的真實 NVIDIA／Finnhub API Key 替換為佔位範例字串（不影響本地 `.env` 執行） |

### 驗證
- 執行 `uv sync` 重新綁定更名後的本地套件與 CLI 入口。
- 執行全部離線測試（`tests/team`、`tests/screener`、`tests/news` 離線套件），確認全數通過。

---

## 2026-12-13 (3) — 各自的 README 放回自己的套件、貢獻表、給每位組員的說明（劉碩文）

### 為什麼
希望每個人原本的說明留在自己的套件裡；要有一份文件記錄誰做了什麼、每個檔案由誰負責（組員地位平等，「負責人」只代表誰寫的、誰最熟）；每位組員要有一份簡短的合併後注意事項。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 原本的 README | `docs/original_readmes/` 的三份移到 `src/investment_agent/README.md`、`src/stockagent/README.md`、`src/stock_screener/README.md`，開頭加一行合併說明，內容不動 |
| `CONTRIBUTION.md` | 新增：每位組員做了什麼、每個檔案的負責人 |
| `AFTER_MERGE.md` | 新增：`src/investment_agent/`（尹康宸）、`src/stockagent/`（王鎌禕，含 show_chart 支援測驗模式的待辦）、`src/stock_screener/`（張沐衡）、`src/team_agent/`（劉碩文）、`docs/AFTER_MERGE_Yen-chen_Lee.md`；每份都附整合 Agent 的執行方式 |
| `MERGE_GUIDE.md` | 「新聞組」「整合負責人」改成實際的名字；檔案樹與 README 路徑更新 |
| 提醒 | 排程任務裡的 README 路徑更新 |

## 2026-12-13 (2) — 整合 Agent 預設思考、時間統一 UTC+8、測驗模式獨立成套件（劉碩文）

### 為什麼
- 實測整合 Agent 關閉思考時，5 題有 2 題回答錯誤 → 使用者決定整合 Agent 預設開啟思考，關閉改成選項。
- 各套件「今天」的算法不同（有的用電腦時區），要統一成 UTC+8。
- 測驗模式原本只在新聞套件裡，只限制新聞；使用者希望把它獨立出來，各套件只擴充功能。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 思考模式 | `team_agent/agent.py` 改看 `TEAM_AGENT_THINKING`（預設 on）；`--no-thinking` 關閉。新聞的 `LLM_THINKING` 仍預設 off，兩者互不影響 |
| 時間 | 新聞 `local_today()`；`data.py` 的 `_tw()`、`tw_date()`（`backtest.py` 也用）；選股腳本 `taiwan_today()`。股價日期維持交易所當地日期 |
| 擴充點 | 新聞 `freshness.set_window_override()`；技術分析 `data.set_price_cutoff()`（`get_prices`、`start_for`、`tools_backtest` 尊重）；選股 `data.set_price_cutoff()`（美股早一天） |
| 新套件 | `src/quiz_mode/`：`session.activate()`、`answer_key`（自動對答案）、`cli`（`--quiz`，加測驗規則與預測段落） |
| 同步 | 新聞套件的 `freshness.py`、`relevance.py` 也複製到原專案 |
| 文件 | README（思考模式表、測驗模式、時間）、MERGE_GUIDE 5.11、5.12、第 6 節清單與給組員的通知 |
| 提醒 | 2026-12-20 10:00 提醒是否合併分開的檔案（排程任務 `team-agent-separation-review`） |

### 驗證
- 離線測試 80 個全過（整合＋測驗模式 12、選股 40、新聞 28）。
- 實測測驗模式 `20261020~20261030`：引用的新聞與股價都在 10/30 以前，自動對答案功能運作正常。

## 2026-12-13 — 合併三個專案

### 為什麼
三位組員各自完成了一部分：新聞分析、技術型態、條件選股。目標是合成一個專案，但每個人以後仍然能只改自己的檔案。

### 做了什麼

| 項目 | 內容 |
|---|---|
| 新資料夾 | 整合為單一專案資料夾，各模組維持獨立套件目錄 |
| 套件 | `src/investment_agent/`、`src/stockagent/`、`src/stock_screener/`、`src/team_agent/` |
| 整合 Agent | 整合 6 個工具（含 MCP `show_chart`）與統一系統提示詞 |
| 新聞核心 | 刪除舊複本 `src/stockagent/news/`，`tools_news.py` 改為直接呼叫新版新聞核心 |
| 共用資料 | `data/prices/` 按日期合併成 251 檔（重疊日期逐筆比對一致）；統一 `stocks.json`、`stocks_all.json`、`knowledge.json`、`meta.json` |
| 選股 | `tools_screen.py` 新增 `align_to_common_day()`，避免單一股票提前更新時排除其他股票 |
| 腳本、測試 | 依模組分置於 `scripts/{news,pattern,screener,team}/`、`tests/{news,screener,team}/` |
| 設定 | 合併單一 `pyproject.toml`、`.env.example`、`.gitignore` |
| 新測試 | `tests/team/test_team_agent.py`（離線）與 `scripts/team/compare_thinking.py` |

### 驗證
- `uv sync` 成功；工具全部載入（含 MCP server）；三個套件共用同一個 `data/` 資料夾。
- 選股測試 40/40、新聞離線測試 28/28、整合測試 8/8 通過。
