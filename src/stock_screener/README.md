# `stock_screener` — 跨市場條件選股與技術指標篩選模組

本模組負責**台股與美股的數值條件篩選與排行**，涵蓋 **台股 150 檔（0050＋0051 成分股，新台幣計價）** 與 **美股 S&P 100 共 101 檔（美元計價）**。所有價格、均線、漲跌幅、RSI、量比與創高創低皆由 Python 精確計算，避免大型語言模型心算錯誤或編造數據。

> 本模組僅提供客觀數據篩選與排行，不提供買賣建議。

---

## 模組整合能完成的任務

將本資料夾內各支 Python 程式結合後，可完成以下工作：

1. **多市場與多範圍彈性選股（`screen_stock`）**
   - 支援一次篩選 `TW`（台股 150 檔，預設）、`0050`（50 檔）、`0051`（100 檔）、`US`（美股 S&P 100）、`ALL`（台美股 251 檔），或直接指定多檔代號／中文名稱（例如 `2330,NVDA,聯發科`）。
2. **多維度技術數值條件與排序**
   - 支援收盤價區間、近 N 日漲跌幅、均線位置（站上／跌破 MA5/MA20/MA60 等）、RSI 過熱或超賣篩選、成交量量比、以及近 N 日創新高／創新低篩選與 Top-N 排行。
3. **跨市場安全防呆與資料對齊**
   - **日期對齊（`align_to_common_day`）**：當單一股票提前更新到最新一天時，每個市場會自動以「大多數股票共同擁有的最新交易日」進行公平比較，不會誤把其餘股票全部排除。
   - **未還原價格跳動過濾（`find_jump`）**：因台股價格未還原除權息，計算區間內若出現超過 ±10% 的單日異常跳動（除權息、減資或拆股），會自動排除並在 `note` 欄位清楚告知使用者。
   - **幣別隔離**：每檔結果皆明確標註 `currency`（`TWD` 或 `USD`），避免台股與美股價格直接混比。
4. **相容歷史回測測驗模式**
   - 透過 `data.py` 的 `set_price_cutoff()`，在測驗模式啟用時會自動截斷截止日之後的股價（並考量美股收盤為台灣隔日清晨，美股截止日自動提前一天）。
5. **免金鑰離線範例與獨立選股 Agent**
   - 提供不需 API Key 即可測試真實數據的 `stock-screener-try` 範例程式，以及獨立對話介面 `stock-screener`，同時也將核心 `screen_stock` 工具提供給 `stock_advisor` 整合使用。

---

## 資料夾與檔案結構

```text
src/stock_screener/
├── __init__.py       套件初始化
├── data.py           讀取 data/stocks_all.json、stocks.json 與 data/prices/*.json，含測驗模式截止日過濾
├── indicators.py     純數值技術指標計算函式（移動平均線 MA、相對強弱指標 RSI 等）
├── tools_screen.py   ★ LangChain @tool：screen_stock（條件篩選、排行、共同交易日對齊與除權息跳動排除）
├── show.py           將篩選結果格式化為整齊易讀的終端機表格
├── try_screen.py     免 API Key 的快速試用程式（內建 8 組選股範例，亦支援自訂參數）
├── llm.py            連接 NVIDIA ChatNVIDIA 模型設定
├── agent.py          獨立版條件選股 Agent（掛載 screen_stock 與系統提示詞）
└── chat.py           獨立版條件選股終端機聊天介面
```

---

## 啟動與使用方式

請在專案根目錄執行：

```bash
# 1. 免金鑰直接跑 8 組真實資料選股範例
uv run stock-screener-try

# 2. 免金鑰自訂條件測試（例如找美股 RSI <= 30，或比較多檔標的）
uv run stock-screener-try codes=US rsi_max=30
uv run stock-screener-try codes=2330,NVDA sort_by=rsi

# 3. 啟動獨立條件選股對話 Agent（需 .env 的 NVIDIA_API_KEY）
uv run stock-screener
```

### 更新本地股價資料庫

```bash
# 更新台股 150 檔＋美股 101 檔（台股幾秒內完成，美股約 6～8 分鐘）
uv run python scripts/screener/update_daily.py
```
