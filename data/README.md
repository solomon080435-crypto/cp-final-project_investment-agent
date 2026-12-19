# `data/` 資料夾完整說明

本資料夾是所有功能模組（新聞研究、技術分析、條件選股、個人化風險審核、長期記憶）共用的資料根目錄。部分為**版本控制的靜態／基礎資料**，部分為**本機自動生成的快取或個人資料**（已列入 `.gitignore`，不會上傳到 GitHub）。

---

## 一、目錄與檔案總覽

| 路徑 | 類型 | 用途說明 | Git 追蹤 |
|---|---|---|---|
| `prices/<代號>.json` | 股價資料庫 | 251 檔個股的歷史每日開高低收量（台股 150 檔＋美股 S&P 100 共 101 檔，自 2023-12-01 起）。例如 `2330.json`、`AAPL.json`、`BRK.B.json` | 追蹤 |
| `stocks.json` | 靜態名單 | 臺灣 50（0050）成分股 50 檔名單，格式 `[{"code", "name"}]`，供技術型態掃描與回測使用 | 追蹤 |
| `stocks_all.json` | 靜態名單 | 全部 251 檔跨市場名單，格式 `[{"code", "name", "market", "group"}]`，供條件選股與風險審核使用 | 追蹤 |
| `knowledge.json` | 知識庫原文 | 30 則繁體中文技術分析觀念與型態原理，是建立知識庫 RAG 索引的**原始資料來源** | 追蹤 |
| `meta.json` | 抓價紀錄 | 記錄台股每檔已向證交所補抓過哪些月份與更新時間，避免重複請求 | 追蹤 |
| `chroma/` | RAG 向量庫 | 本機 Chroma 資料庫，同時儲存「新聞分析（`investment_sources`）」與「技術知識庫（`knowledge`）」的向量索引 | 忽略（可重建） |
| `memory.db` | 跨對話記憶 | LangGraph `SqliteStore` 持久化 SQLite 資料庫，依 namespace 分類保存偏好、自選股、持股、價位提醒與歷史投資決策日誌 | 忽略（保護隱私） |
| `backtest.json` | 回測快取 | 0050 成分股歷史型態回測統計快取檔，用來加速 `backtest_pattern` 查詢；刪掉後程式會自動重算 | 忽略（自動重建） |
| `registry/tw_companies.json` | 公司名單快取 | 證交所／櫃買中心台灣上市櫃公司與董事長／總經理名單（快取 7 天），供新聞分析驗證公司名稱防幻覺 | 忽略（自動重建） |
| `plots/` | K 線圖輸出 | 執行 MCP `show_chart` 或畫圖腳本後產生的 `.png` K 線圖檔（按需自動建立） | 忽略（自動生成） |
| `sources/` | 自訂文件 | 若要透過 `uv run news-research index <檔案>` 匯入自己的 `.txt`/`.md`/`.json` 研究報告可放此處（按需自建） | 忽略 |

---

## 二、股價資料格式與來源

### 檔案格式

每檔股票 `prices/<代號>.json` 為日期由舊到新排序的 JSON 陣列（無成交日不存）：

```json
[
  {"date": "2026-12-11", "open": 2000.0, "high": 2020.0, "low": 1990.0, "close": 2010.0, "volume": 32123456}
]
```

### `stocks_all.json` 欄位說明

| 欄位 | 值與意義 |
|---|---|
| `market` | `"TW"`：台股（價格單位新台幣 TWD）；`"US"`：美股（價格單位美元 USD） |
| `group` | `"0050"`：臺灣 50（50 檔）；`"0051"`：臺灣中型 100（100 檔）；`"SP100"`：S&P 100（101 檔，含 Alphabet 的 GOOGL 與 GOOG） |

### 範圍與來源對照

| 項目 | 台股（150 檔） | 美股（101 檔） |
|---|---|---|
| 來源 | 臺灣證券交易所「每日收盤行情」（MI_INDEX） | Nasdaq 歷史股價 API |
| 起始日期 | 2023-12-01 起每個台股交易日 | 2023-12-01 起每個美股交易日 |
| 價格／成交量單位 | 新台幣／股 | 美元／股 |
| 價格還原 | **未還原**：除權息、減資日價格會有跳動（系統工具會自動偵測並警示／排除） | **已調整股票分割**（如 NVDA 1 拆 10），未調整現金股利 |

### 名單基準日

- **0050、0051**：依 2026/12/09 持股並套用 12/18 收盤後生效的季度調整（台塑升至 0050、京元電子降至 0051；0051 增刪冠西電、玉晶光、統一證等）。
- **S&P 100**：依 2026/9/21 季度調整後成分股。

---

## 三、長期記憶（`data/memory.db`）實作機制說明

本系統的跨對話記憶由 [`src/stock_advisor/memory.py`](../src/stock_advisor/memory.py) 對齊台大電機 W15 課堂架構實作：
- **底層儲存**：透過 `sqlite3`＋LangGraph **`SqliteStore`** 寫入 `data/memory.db`（非 RAG），分為 5 組 namespace：`("investor", "preferences")`、`("investor", "watchlist")`、`("investor", "holdings")`、`("investor", "price_alerts")`、`("investor", "decisions")`。
- **動態注入與工具存取**：記憶與風險審核工具透過 LangChain 1.x **`ToolRuntime`** 存取 `runtime.store`，並以 **`@dynamic_prompt(with_memories)`** 在每次呼叫 LLM 前即時讀取最新記憶附加至系統提示（同一段對話中更新或刪除後立即生效）。
- **隱私保護**：由於包含個人持股與成本，`.gitignore` 已預設忽略 `data/memory.db*` 與舊版 `data/memory/`，協作或繳交壓縮檔時皆不會包含個人記憶資料。

---

## 四、資料更新與維護方式

1. **每日批次更新全部 251 檔股價（推薦）**：
   ```bash
   uv run python scripts/screener/update_daily.py
   ```
   先更新台股（只抓最新缺漏日，約數秒），再更新美股（每檔整段重抓以同步拆股調整，約 6～8 分鐘）。也可分開執行 `scripts/screener/fetch_history.py`（台股）與 `scripts/screener/fetch_us.py`（美股）。
2. **台股即時自動補抓**：
   執行技術分析或風險審核工具查詢任何台股上市股票（包含不在 0050/0051 名單內的上市股）時，`technical_analysis.data.get_prices()` 會自動向證交所補抓最新缺漏月份並寫入 `data/prices/`（每次請求間隔 ≥ 3 秒）。
3. **只補抓 0050 歷史股價**：
   ```bash
   uv run python scripts/pattern/fetch_history.py
   ```
4. **重建技術分析知識庫 RAG 索引**（首次安裝或修改 `data/knowledge.json` 後必跑）：
   ```bash
   uv run python scripts/pattern/build_knowledge.py
   ```
5. **季度成分股調整**：
   若 0050／0051／S&P 100 成分股異動，更新 `stocks.json` 與 `stocks_all.json` 後重跑 `update_daily.py`，新股票的歷史資料會自動補齊。
