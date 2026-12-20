# `news_research` — 多來源財經新聞檢索、驗證與引用核查模組

本模組負責**以證據為基礎的財經新聞研究**：輸入公司名稱、投資疑問或市場事件，系統會自動確認公司真實身分、從本地向量資料庫與多個新聞來源抓取正文、過濾無關或過期新聞，最後以結構化繁體中文產出分析報告，並由程式自動檢查每一個引用編號與數據是否真實存在於來源文章中。

> 本模組僅供資訊整理與事實查核參考，不構成任何投資或買賣建議。

---

## 模組整合能完成的任務

將本資料夾內各支 Python 程式串聯後，可提供以下完整流程：

1. **問題規劃與公司身分驗證（防止 LLM 幻覺）**
   - 快速解析提問中的公司別名、相關人物（如董事長、執行長）、主題關鍵字、中英文搜尋片語與指定歷史時間區間。
   - 依序向**證交所／櫃買中心官方名單**（快取於 `data/registry/`）與 **Finnhub**（選填）驗證公司代號與名稱，自動剔除模型猜錯的別名。
2. **RAG 優先＋多來源即時新聞檢索**
   - 先檢索本地 Chroma 向量資料庫（`data/chroma/`），若已有足夠篇數且切題的新鮮文章就直接採用。
   - 若本地資料不足，自動透過 **Google News（中／英文版）、Bing、Yahoo、GDELT** 進行公司＋主題雙軌搜尋，以 `trafilatura` 抽取正文，若筆數不足還會自動放寬關鍵字重試一次（Self-Reflection）。
   - 嚴格執行「公司必須出現在標題，或相關人物在標題且公司在正文」與「日期視窗」雙重篩選，通過的文章才會寫入 Chroma 供後續查詢重複利用。
3. **結構化繁體中文分析＋防提示注入保護**
   - 固定輸出五大段落：**一句話結論／支持的證據／反對或削弱的證據／尚未確認與資料缺口／接下來可觀察的事件**（測驗模式下再加「預測」段落）。
   - 所有外部新聞正文皆以 `<untrusted_article>` 邊界標記隔離，防範新聞內文夾帶提示注入攻擊，並自動計算「資料廣度（文章篇數、媒體數、日期範圍）」。
4. **確定性引用與數字核查（不依賴 LLM）**
   - 回答生成後，程式逐行檢查每個 `[n]` 引用編號是否存在，以及含引用行中的百分比、小數與三位數以上數字是否真實出現在對應來源中；未標註來源的數字也會被標記警示。
5. **支援獨立 CLI、獨立 FastAPI 網頁，以及被整合 Agent 呼叫**
   - 可獨立透過終端機或網頁使用，也透過 `EvidencePipeline` 供 `technical_analysis.tools_news`（`research_news` 工具）與 `stock_advisor` 直接整合呼叫。

---

## 運作流程總覽

```text
使用者提問
  ├─ 1. 規劃與驗證（agent.py → relevance.py → company_check.py）
  │      拆解主題／人物／時間視窗，透過 TWSE/TPEx 與 Finnhub 驗證公司身分
  ├─ 2. 證據收集（evidence.py → tool.py → rag.py / multi_news_search.py / freshness.py）
  │      先查 Chroma RAG → 不足則多來源上網抓全文 → 相關性與時效過濾 → 回寫 RAG
  ├─ 3. 生成分析（agent.py → prompting.py → llm.py）
  │      依固定結構與 [n] 編號引用生成報告；思考模式若耗盡額度則自動無思考重試
  └─ 4. 自動核查（verification.py）
         純程式比對引用編號與數據是否確實存在於來源文章
```

---

## 資料夾與檔案結構

```text
src/news_research/
├── __init__.py             套件初始化與版本資訊
├── config.py               讀取 .env 設定（模型、RAG 閾值、天數、Token 額度、思考模式）
├── embeddings.py           多供應商 Embedding 工廠（nvidia / gemini / local）與分模型 Chroma 路徑管理
├── models.py               資料結構定義（Evidence、SourceDocument 等）
├── llm.py                  NVIDIA LLM 客戶端與統一 Embedding 入口（分析主模型／快速規劃模型／備援模型）
├── company_check.py        台灣上市櫃官方名單（TWSE/TPEx）與 Finnhub 公司身分查核
├── freshness.py            日期解析、台灣時區（UTC+8）、TimeWindow 與測驗模式時間視窗覆寫
├── relevance.py            問題意圖拆解（Planner）、公司／指標相關性規則與主題評分
├── rag.py                  本地 Chroma 向量資料庫封裝（切塊、嵌入、相似度檢索與寫入）
├── multi_news_search.py    預設多來源新聞搜尋器（Google News / Bing / Yahoo / GDELT + 全文擷取）
├── google_news_search.py   早期 Google News RSS 單一來源介面（保留相容）
├── gdelt_search.py         早期 GDELT 單一來源介面（保留相容）
├── web_search.py           早期 Finnhub 新聞搜尋介面（保留相容）
├── tool.py                 LangChain @tool 定義（rag_retrieve、新聞搜尋、rag_index 等）
├── evidence.py             證據收集管線（RAG 優先、多源上網、反思重試、去重與排序）
├── prompting.py            系統提示詞、五段式結構規範、<untrusted_article> 隔離與資料廣度計算
├── verification.py         事後確定性引用編號與數字核查引擎
├── agent.py                NewsResearch 主類別（串接規劃、證據管線、串流回答與自動核查）
├── cli.py                  終端機入口（支援 chat、index 本地文件匯入、--quiz 測驗模式）
├── api.py                  FastAPI 後端（提供 / 頁面、POST /api/chat、SSE 串流 /api/chat/stream）
└── static/
    └── index.html          新聞分析專屬前端網頁（串流顯示進度、引用超連結、資料廣度與核查面板）
```

---

## 啟動與使用方式

請在專案根目錄執行（需先完成 `uv sync` 並設定 `.env`）：

```bash
# 1. 啟動新聞研究網頁版（啟動後開啟 http://127.0.0.1:8000/）
uv run uvicorn news_research.api:app --reload

# 2. 終端機互動聊天（思考模式預設關閉，加 --thinking 單次開啟）
uv run news-research chat
uv run news-research chat --thinking

# 3. 獨立新聞測驗模式（僅看指定期間新聞，不洩漏未來資訊）
uv run news-research --quiz 20260917~20260929 "台積電法說會後股價會上漲嗎？"

# 4. 手動匯入本地研究文件（支援 .txt / .md / .json）至 Chroma RAG
uv run news-research index data/sources/company-report.txt
```

### 相關環境變數（`.env`）

| 變數 | 預設值 | 說明 |
|---|---|---|
| `NVIDIA_API_KEY` | 必填 | 聊天模型與 Embedding 金鑰 |
| `FINNHUB_API_KEY` | 選填 | 用於驗證非台股公司名稱與代號 |
| `LLM_THINKING` | `off` | 新聞分析思考模式開關（獨立於整合版 `TEAM_AGENT_THINKING`） |
| `RAG_MAX_AGE_DAYS` | `7` | 預設新聞有效天數（程式碼預設 3 天，`.env` 建議設 7 天） |
| `RAG_MIN_RELEVANCE` | `0.35` | Chroma RAG 最低相似度門檻 |
| `LLM_MAX_TOKENS` | `6000` | 分析輸出（含思考過程）最大 Token 額度 |
| `LLM_KNOWLEDGE_CUTOFF` | `2026-04-28` | 測驗模式用於警告模型知識可能外洩的參考日期 |
