# `quiz_mode` — 歷史回測測驗模式與防未來資料洩漏模組

本模組讓整合版 Agent 能夠「**回到過去某一天**」進行無未來資訊洩漏的實戰測驗：將所有新聞、台美股價、技術回測、MCP K 線圖與長期記憶全部鎖定在指定歷史日期區間內，讓 Agent 做出方向預測，再由**程式**讀取預測、調出截止日後的實際股價計分。可以一次跑一題，也可以批次跑幾百題算命中率。

詳細說明：[docs/quiz_mode_usage.md](../../docs/quiz_mode_usage.md)（怎麼用）、[docs/quiz_mode_and_leakage.md](../../docs/quiz_mode_and_leakage.md)（為什麼這樣設計、擋住哪些洩漏）、[docs/quiz_results_analysis.md](../../docs/quiz_results_analysis.md)（正式評估的結果）。

---

## 模組整合能完成的任務

1. **跨套件統一時間鎖定（`session.py`）**
   - 透過 `with activate(window):` 一次鎖定全系統的資料時間邊界，結束時不論成功或出錯都會還原：
     - **新聞模組（`news_research`）**：只檢索該區間內發布的新聞，排除無日期文章；文章內文提到截止日之後的日期或「更新」字樣時會被截斷（`time_leak.py`）。
     - **技術分析與回測（`technical_analysis`）**：股價截斷至截止日、`start_for()` 從截止日往回算、`backtest_pattern` 停用含未來資料的快取改為即時重算。
     - **MCP K 線圖**：透過 `STOCKAGENT_PRICE_CUTOFF` 環境變數讓子行程也只繪製截止日（含）之前的 K 線。
     - **條件選股與風險審核**：台股截斷至截止日；美股因收盤為台灣隔日清晨，截止日自動提前一天。
     - **長期記憶（`stock_advisor/memory.py`）**：不能寫入；只看得到截止日（含）以前加入的自選股、持股、價位提醒與決策紀錄。
2. **程式指定題目（`assigned.py`）**
   - 股票、開始日、結束日由命令列、網頁按鈕或題目表直接交給程式檢查（格式、結束日早於今天、股票存在），聊天模型無法更改。
3. **固定預測格式與程式計分（`prediction.py`、`runner.py`）**
   - Agent 回答最後必須附上「`## 預測（測驗模式）`」：股票／方向（偏多／偏空／無法判斷）／信心（低／中／高）／依據。
   - 程式讀不到時會把錯誤訊息交回 Agent 重寫（最多 2 次）；股票不是指定的那一檔也會被退回。
   - 計分只用程式指定的股票與結束日：之後第 **1、5、20 個交易日**的實際漲跌，方向對就算對。
   - 一併記錄工具參數、數字核查（`stock_advisor/verify.py`）與新聞資料廣度；新聞工具出錯的題目不計分、下次重跑。
4. **模型知識截止日警示**：結束日早於 `.env` 的 `LLM_KNOWLEDGE_CUTOFF` 時提醒，模型可能已經從訓練資料知道結果。
5. **批次測驗（`batch.py`）**：讀題目 CSV，每題用全新的 Agent，結果逐列寫進 CSV；可分次跑、可續跑，最後印出命中率和「永遠猜漲／猜跌」的比較。
   - 新聞向量模型不同（NVIDIA／Gemini／本機）等於不同版本的 Agent：結果檔與向量庫都分開（例如 `eval_2026_results_gemini.csv`、`data/chroma/gemini__gemini-embedding-001/`）。

---

## 資料夾與檔案結構

```text
src/quiz_mode/
├── __init__.py     匯出常用介面（activate、parse_range、cutoff_day 等）
├── session.py      核心時間鎖定控制（activate、台灣時區解析、測驗中拿掉的工具）
├── assigned.py     檢查程式指定的股票與日期、產生標準問題
├── prediction.py   讀取預測段落（格式錯誤時產生給 Agent 的修正訊息）與計分
├── runner.py       跑一題的完整流程（終端機、網頁按鈕、run_quiz 工具、批次共用）
├── json_cli.py     run_quiz 工具用的子行程入口（全新 Agent，跟聊天紀錄完全隔開）
├── batch.py        批次測驗（quiz-batch 指令）
├── answer_key.py   對答案：截止日後 1／5／20 交易日的實際漲跌
└── cli.py          終端機輸出（stock-advisor --quiz）
```

---

## 使用方式

```bash
# 指定股票（建議）：股票、日期、問題都由程式決定
uv run stock-advisor --quiz 20261020~20261030 --stock 2330

# 自由提問：股票由 Agent 自己判斷
uv run stock-advisor --quiz 20261020~20261030 "台積電最近的新聞和技術面看起來如何？之後一個月會漲嗎？"

# 批次：324 題正式評估，每次跑 50 題，再執行一次會接著跑
uv run quiz-batch data/quiz_questions/eval_2026.csv --limit 50
uv run quiz-batch data/quiz_questions/eval_2026.csv --summary-only   # 只看目前的命中率
```

- **網頁**：`uv run uvicorn stock_advisor.web:app --reload`，上方「測驗按鈕」填股票與日期；或在聊天中說「考考你：用 10/20～10/30 的資料預測台積電」，Agent 會呼叫 `run_quiz`。
- **不用模型的對照組**：`uv run scripts/team/backtest_baseline.py`（型態＋回測篩選，只用價格檔）。
