# `technical_analysis` — 台股技術型態偵測、回測、知識庫 RAG 與 K 線繪圖模組

本模組負責**台股上市股票的技術分析核心能力**：自動辨識 10 種經典 K 線與價格型態、計算歷史回測勝率與超額報酬、透過 RAG 檢索並重排技術分析知識庫、呼叫 MCP Server 繪製附有關鍵價位的 K 線圖，並封裝新聞查詢與實際漲跌幅交叉比對功能。

> 本模組只提供「偏多／偏空訊號」與客觀歷史統計，不提供買賣建議。

---

## 模組整合能完成的任務

本資料夾內各支 Python 程式互相協作，提供 5 大核心工具（並全數供整合版 `stock_advisor` 直接載入）：

1. **10 種技術型態自動偵測（`detect_pattern`）**
   - 支援偵測：**W 底、M 頭、三重底、三重頂、頭肩底、頭肩頂、三角收斂（對稱／上升／下降）、箱型整理、吞噬、跳空缺口**。
   - 以收盤價列出「站上哪個價位偏多確認／跌破哪個價位偏空或失敗」的情境與轉折點日期價格。
   - 內建**突破日 5 日量比（帶量突破確認）**與**單日變動超過 ±10.5% 的疑似除權息／減資假缺口警示**。
2. **歷史型態勝率與超額報酬回測（`backtest_pattern`）**
   - 以 2024 年起 0050 成分股歷史資料驗證各型態確認後 5／10／20 個交易日的勝率、平均報酬與相對於大盤基準的超額報酬（Edge），分為訓練期與驗證期。
   - 一般模式使用 `data/backtest.json` 快取加速；測驗模式下自動停用快取，僅用截止日前資料即時重算以防未來資料洩漏。
3. **技術分析知識庫 RAG＋Rerank（`explain_concept`）**
   - 讀取 `data/knowledge.json`（30 則繁體中文觀念與型態原理），透過共用多供應商 Embedding（支援 `nvidia` / `gemini` / `local` 本機 `BAAI/bge-m3`）依模型分目錄建置 Chroma 索引（空庫自動建置），檢索後再以 NVIDIA Rerank 重排；若 Rerank 關閉或雲端異常則自動降級回傳 Embedding Top-3。
4. **K 線圖繪製與 MCP 串接（`chart.py` ＋ `mcp_servers/stock_chart.py` 的 `show_chart`）**
   - 透過 MCP（Model Context Protocol）呼叫外部工具，畫出標記轉折點、頸線／邊界線與確認／失敗虛線的 K 線圖，存檔於 `data/plots/`，供本機開圖或網頁版內嵌顯示。
   - 透過環境變數 `STOCKAGENT_PRICE_CUTOFF` 讓 MCP 子行程同步支援測驗模式截止日。
5. **個股新聞研究＋實際漲跌幅查核（`research_news`）**
   - 呼叫 `news_research` 的 `EvidencePipeline` 查核最新新聞，同時附上近 1／5／20 日實際收盤漲跌幅（`price_move`）與新聞資料廣度（`evidence_strength`），若使用者對近期漲跌方向記憶有誤可立即更正，並以 `<untrusted_article>` 防範提示注入。
6. **台股自動補抓與名稱解析（`data.py`）**
   - 支援「台積電 → `2330`」等名稱查代號；本地資料不足時會依證交所請求間隔規範（每次 ≥ 3 秒）自動向臺灣證券交易所補抓缺漏月份並存檔至 `data/prices/`。

---

## 資料夾與檔案結構

```text
src/technical_analysis/
├── __init__.py           套件初始化
├── llm.py                NVIDIA 聊天、Embedding 與 Rerank 模型設定
├── data.py               台股代號解析（resolve）、股價讀取與證交所自動補抓（get_prices）、台灣時區與測驗模式截止日
├── indicators.py         技術指標計算（MA、KD、RSI、MACD、布林通道）
├── chart.py              Matplotlib K 線圖繪製引擎（標記型態轉折點、頸線與關鍵價位虛線）
├── rag.py                技術分析知識庫 Chroma RAG 建索引、檢索與 NVIDIA Rerank 重排
├── backtest.py           歷史型態回測統計、超額報酬計算與參數調校邏輯
├── tools_pattern.py      ★ LangChain @tool：detect_pattern（10 種型態偵測＋量比與假缺口防呆）
├── tools_backtest.py     ★ LangChain @tool：backtest_pattern（型態歷史表現查詢）
├── tools_knowledge.py    ★ LangChain @tool：explain_concept（知識庫 RAG 解釋）
├── tools_news.py         ★ LangChain @tool：research_news（整合 news_research 與實際股價漲跌）
├── agent.py              載入上述 4 個工具＋MCP show_chart（共 5 工具）與技術分析系統提示詞
└── chat.py               獨立版技術分析終端機聊天介面（含 API 502/503 自動重試與空回答補問）
```

*(搭配根目錄 [`mcp_servers/stock_chart.py`](../../mcp_servers/stock_chart.py) 提供 MCP `show_chart` 服務。)*

---

## 啟動與使用方式

請在專案根目錄執行：

```bash
# 首次使用或修改 data/knowledge.json 後，先建立知識庫 RAG 向量索引
uv run python scripts/pattern/build_knowledge.py

# 啟動獨立版技術分析終端機對話（具備型態、回測、知識庫、新聞、MCP 畫圖 5 大工具）
uv run technical-analysis
```

### 常用輔助腳本

```bash
uv run python scripts/pattern/prefetch_news.py 2330 2454   # Demo 前預抓熱門股新聞進快取
uv run python scripts/pattern/plot_pattern.py 2330 120     # 單獨測試繪製指定股票 K 線圖
uv run python scripts/pattern/run_backtest.py              # 執行 0050 全體型態回測報表
```
