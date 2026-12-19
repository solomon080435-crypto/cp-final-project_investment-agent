# `quiz_mode` — 歷史回測測驗模式與防未來資料洩漏模組

本模組讓整合版 Agent 能夠「**回到過去某一天**」進行無未來資訊洩漏的實戰測驗：將所有新聞、台美股價、技術回測與 MCP K 線圖全部鎖定在指定歷史日期區間內，讓 Agent 做出分析與方向預測，最後再自動解除時間鎖定，調出截止日後實際的股價走勢進行「對答案」。

---

## 模組整合能完成的任務

1. **跨套件統一時間鎖定（`session.py`）**
   - 透過 Python `contextmanager`（`with activate(window):`），一次同步鎖定全系統的資料時間邊界，結束時不論成功或出錯皆保證自動還原：
     - **新聞模組（`news_research`）**：強制只檢索該區間內發布的新聞，排除無日期文章。
     - **技術分析與回測（`technical_analysis`）**：股價截斷至截止日、`start_for()` 從截止日往回算、`backtest_pattern` 停用含未來資料的快取改為即時重算。
     - **MCP K 線圖（`mcp_servers/stock_chart.py`）**：透過 `STOCKAGENT_PRICE_CUTOFF` 環境變數讓子行程也只繪製截止日（含）之前的 K 線。
     - **條件選股與風險審核（`stock_screener`、`stock_advisor`）**：台股截斷至截止日；美股因收盤為台灣隔日清晨，截止日自動提前一天。
2. **模型知識截止日警示（`cli.py`）**
   - 若測驗結束日早於 `.env` 設定的 `LLM_KNOWLEDGE_CUTOFF`，自動印出警告，提醒使用者模型可能已於預訓練資料中看過後續結果。
3. **強制預測格式與自動對答案（`cli.py` ＋ `answer_key.py`）**
   - 要求 Agent 在回答最後附上「`## 預測（測驗模式）`」（方向、信心、依據）。
   - 離開 `activate()` 後，自動從工具呼叫紀錄抓出提及的個股代號，計算截止日後第 **1、5、20 個交易日**的實際收盤價與漲跌幅，供客觀檢驗預測準確度。

---

## 資料夾與檔案結構

```text
src/quiz_mode/
├── __init__.py     匯出常用介面（activate、parse_range、cutoff_day 等）
├── session.py      核心時間鎖定控制（activate contextmanager、台灣時區解析與截止日還原）
├── answer_key.py   自動對答案引擎（從工具呼叫萃取個股代號、計算截止日後 1／5／20 交易日實際漲跌）
└── cli.py          測驗模式執行流程與專用系統規則（QUIZ_RULES，由 stock-advisor --quiz 與網頁版共用）
```

---

## 使用方式

### 終端機執行

```bash
uv run stock-advisor --quiz 20261020~20261030 "台積電最近的新聞和技術面看起來如何？之後一個月會漲嗎？"

# 若想加快測試速度，可加上 --no-thinking
uv run stock-advisor --no-thinking --quiz 20261020~20261030 "台積電近期走勢分析"
```

### 網頁版執行

啟動 `uv run uvicorn stock_advisor.web:app --reload` 並開啟 `http://127.0.0.1:8000/` 後，在輸入框下方的「測驗模式」欄位填入開始日期與結束日期，送出提問即可。
