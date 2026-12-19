# Change history

## 2026-12-13 — Thinking mode off by default, with a per-request switch (Claude)

### Why
- The benchmark (`docs/thinking_benchmark.md`) showed thinking off was 2–14× faster with no measured
  accuracy loss on the automatic checks, while thinking on came back empty and needed the fallback in 2 of 4 runs.
- The user asked for off by default "temporarily", with thinking still available as an option, and to stay
  alert to false answers.

### What changed

| File | Change |
|---|---|
| `config.py` | `LLM_THINKING` default `on` → `off`. |
| `llm.py` | `get_llm(thinking=None)`: `None` follows `LLM_THINKING`; `True`/`False` force it. |
| `agent.py` | `answer_llm(thinking)` (the override model is built once and reused); `stream_answer`, `_invoke_answer` and `analyze` take `thinking`. New `verify()`: `check_answer` plus a `hint` when issues were found while thinking was off (check the sources / retry with thinking on). `analyze` returns `"thinking": bool`. |
| `api.py` | `ChatRequest.thinking: bool | None`; both endpoints pass it on; the stream's verification event uses `agent.verify`. |
| `cli.py` | `--thinking` / `--no-thinking` for `chat` and `--quiz`; prints whether thinking is on; prints the hint. |
| `static/index.html` | 「思考模式」 checkbox (sends `thinking: true`); the verification panel shows the hint. |
| `.env.example`, `README.md` | Default and the per-run switches documented. |
| `tests/test_quiz_and_planner.py` | 2 new offline tests: default off and env/override precedence; the override model is cached; hint only when off and issues exist. |

### Verification
- Offline tests: `test_quiz_and_planner.py`, `test_prompting.py`, `test_agent.py`: 28 passed. Chat endpoint tests in `test_evidence.py`: 3 passed.

## 2026-12-12 (2) — v0.2.0: grounded company check, topic-aware search, quiz mode, citation check (Claude)

### Why
- **The strict company rule did not stop wrong-company evidence. It stopped right-company evidence.**
  - The company aliases came from the planner LLM unchecked. A live probe showed 「緯穎」 →
    "Innolux / 300750": a different company and a ticker that belongs to CATL. Articles about
    *that* company pass the "company must be in the title" rule, because they really do name it.
  - Meanwhile the rule threw away right-company articles whose headline names a person, not the
    company (e.g. 「黃仁勳…」).
  - The search used only the company name (`"Nvidia"`), never the user's topic. The planner's
    English/Chinese search phrases were computed but never used.
  - Two chunks of the same article counted as "2 pieces of evidence", which could skip the web
    search and produce single-source answers.
  - Cached articles about the same company but a different story counted as "enough", so a new
    question could be answered with old, unrelated news.
- **Quiz mode** was requested: limit what the agent can see to a past period and test its prediction.
- **More protection against hallucination**: an automatic check of numbers and citations.

### What changed

| File | Change |
|---|---|
| `company_check.py` | **New.** Identity check after the planner, in this order. (1) The TWSE and TPEx open-data registry, matched against what the user typed; if it matches, the official code, Chinese name, English short name, chairman and general manager become the aliases and people, and LLM aliases that contradict the registry are dropped and listed in the trace. (2) Finnhub symbol search, where ticker **and** company name must agree. (3) If neither confirms, only the names the user typed are used. Generic tail words such as "Quantum" in "Zorbex Quantum" are removed. The registry is cached in `data/registry/` for 7 days. |
| `relevance.py` | The planner now reads the whole question in one fast call and returns aliases, related people, topic keywords, Chinese and English topic phrases, and an optional explicit past period (it is given today's date). The company rule is relaxed safely: the company must be in the title, **or** a related person in the title **and** the company in the body. New `topic_score()`. |
| `freshness.py` | New `TimeWindow` (recent / requested / quiz), quiz range parsing (`20260917~20260929`, whole days in UTC+8), and `accepts()`. Recent mode keeps the original rule exactly. Quiz mode uses a hard date range, rejects undated articles, and turns off the "past year mentioned" exception, which could leak later articles. |
| `multi_news_search.py` | Searches inside the window. Adds topic searches (planner phrases) next to company searches, a Google News English edition, GDELT with exact start and end times, and Bing/Yahoo only in recent mode because they cannot filter by date. The title pre-filter also accepts related people. Topic words in the title raise the rank. Up to 10 articles are fetched. |
| `tool.py` | All tools take `start` / `end` / `mode`, so the window shows in the trace. Empty means the recent default, so old calls still work. |
| `evidence.py` | Counts each article once (best chunk). Cached evidence skips the web only if it has enough distinct articles **and** at least one matches the topic. Final evidence is ranked by topic match, then recency, capped at 8. Custom search providers keep their old signatures. |
| `agent.py` | New `plan()` step, the first entry in the trace: company check, topic, people, window. Window priority: quiz > explicit past period in the question > recent default. The planner can be injected for tests. `analyze()` also returns `verification` and `window`. |
| `prompting.py` | Gives the model today's date (the quiz end date in quiz mode), the search period and the company-check result. "Upcoming events" must be after today. In quiz mode, a no-outside-knowledge rule and a `## 預測（測驗模式）` section (direction, confidence, basis). |
| `verification.py` | **New.** Deterministic post-answer check: every `[n]` must exist; percentages, decimals and numbers with 3+ digits in a cited line must appear in the cited source; numbers in factual sections without a citation are flagged. |
| `api.py`, `static/index.html` | Optional `quiz_start` / `quiz_end`. A plan event, a verification event and panel, quiz date inputs, and the window shown in the status line. |
| `cli.py` | `investment-agent --quiz 20260917~20260929 "question"`. Prints the answer, coverage, citation check and dated sources, a leak warning if the period is before `LLM_KNOWLEDGE_CUTOFF`, and how to check the result. |
| `config.py`, `.env.example` | `LLM_KNOWLEDGE_CUTOFF`, `QUIZ_UTC_OFFSET`. |
| `rag.py` | Retrieves 16 chunks instead of 8, so there are still enough distinct articles after removing duplicates. |
| `scripts/compare_thinking.py` | **New.** Thinking on vs off on the same evidence, scored by the citation check; writes `docs/thinking_benchmark.md`. |
| `tests/test_quiz_and_planner.py` | **New, offline.** 17 tests: quiz windows, leak prevention, person-headline rule, chunk dedupe, topic-aware RAG use, citation check, registry override of hallucinated aliases, Finnhub needing ticker and name to agree. |
| `tests/test_agent.py`, `tests/test_prompting.py` | Fake pipeline accepts the window; the planner is faked, so these tests run offline. |
| `README.md` | Rewritten for v0.2.0. The old one is saved as `README_previous/README_0.1.0.md`. |
| `pyproject.toml`, `__init__.py` | Version 0.1.0 → 0.2.0. |
| `.gitignore` | `data/registry/`. |

### Verification
- `pytest`: 57 passed, 16 failed. 15 of the failures were already failing before any of my
  changes (21 failed originally; 6 of those now pass). The 16th
  (`test_search_query_translates_traditional_chinese_financial_terms`) compares live LLM output to
  an exact string and fails on "Nvidia" vs "NVIDIA" capitalization. The new offline tests: 26/26 pass.
- Live planner probe: 緯穎 → 6669.TW / Wiwynn, with the hallucinated "Innolux / 300750" dropped.
  台積電 → 2330.TW with 魏哲家 from the registry. Nvidia and Apple confirmed via Finnhub. "Zorbex
  Quantum" (made up) and OpenAI (private) are marked unconfirmed and use only the typed names.
- Live quiz run (`--quiz 20261110~20261118`, Nvidia earnings): all 8 sources dated 11/17–11/18,
  and the 預測 section is present. The citation check flagged 「2.68」 and 「35%」 as missing from
  the cited source [5]; checking the stored article confirmed neither number is in it. The other
  4 flags were years, and dates are no longer checked. Note: the earnings came out on 11/18, so
  this window already contained the reaction. A real test should end before the event.
- Live web-page run: the plan step, the TWSE check, topic-matched RAG reuse, the citation panel and
  the fallback all worked. The fallback message now reports why the stream ended (it said "budget
  used up" even when it wasn't).
- Thinking on vs off benchmark: see `docs/thinking_benchmark.md`. Short version: 2–14× slower with
  thinking on, no measurable accuracy gain on the automatic checks, and empty-answer fallbacks in 2
  of 4 runs. The default is still `on`.
- Follow-up fixes from the benchmark: the citation check handles Unicode hyphens and counts
  single-source claims in code, because the model never wrote the「（單一來源）」 flag by itself.

## 2026-12-12 (1) — Token-limit fix and structured answer format (Claude)

### Why
1. **Blank answers.** The default model (`nemotron-3-nano-omni-30b-a3b-reasoning`) counts its hidden
   "thinking" tokens against `max_tokens=1500`. Long reasoning used up the whole budget, so the
   answer came back empty. The streaming endpoint used by the web page had no handling for this at
   all. The prompt line "keep internal reasoning under 150 words" was ignored by the model.
2. **Boring / incomplete answers.** In the test, the user stated a view ("I want to short"), but
   the answer never tested it. It listed 3 bullets from 1 of 4 sources, with no evidence against
   the view and no mention of what was unknown. Citations were written as `【title】(url)` and shown
   as plain text, so the links weren't clickable.
3. **Two code paths.** `api.py` (streaming) and `agent.py` (JSON/CLI) built different prompts.

### What changed

| File | Change |
|---|---|
| `src/investment_agent/llm.py` | Split into three clients. `get_llm()` is the analysis model: thinking on, budget `LLM_MAX_TOKENS` (default 6000), frequency/presence penalties removed because they push the model to paraphrase exact numbers and names. `get_fast_llm()` handles alias extraction and routing with thinking **off**, so the JSON is never cut off. `get_answer_only_llm()` is a thinking-off fallback. Thinking is switched with `chat_template_kwargs.enable_thinking`, which I checked with a live call to this model. Uses `max_completion_tokens` (`max_tokens` is deprecated). |
| `src/investment_agent/config.py` | New settings: `LLM_MAX_TOKENS` (6000), `LLM_THINKING` (on/off), `LLM_HELPER_MAX_TOKENS` (800). |
| `src/investment_agent/prompting.py` | **New.** One shared prompt for the CLI, `/api/chat` and `/api/chat/stream`. The answer has fixed sections: 一句話結論 / 支持的證據 / 反對或削弱的證據 (required) / 尚未確認／資料缺口 / 接下來可觀察的事件. Evidence is numbered and cited as `[n]`, so the model never has to retype URLs. Single-source claims are flagged「（單一來源）」, facts are kept apart from allegations and opinions, correlation is not treated as causation, and filler phrases are banned. `evidence_strength()` computes a **資料廣度** (data coverage) rating in code: number of articles, distinct outlets, date range. It's labelled "coverage", not "claim strength", on purpose. In the first live test it was called "證據強度：高" and the model repeated "evidence is strong" even though every claim was single-source. Article excerpts trimmed from 2500 to 1800 characters. |
| `src/investment_agent/agent.py` | Uses the shared prompt. New `stream_answer()`: if the reasoning model ends with no answer text, it retries once with thinking off. If an answer was cut off by the length limit, it appends a warning. `analyze()` gets the same fallback and now returns `evidence_strength` and numbered `sources`. The router uses the fast client. The old `SYSTEM_PROMPT` and `format_evidence` are still importable from here. |
| `src/investment_agent/relevance.py` | Alias extraction uses `get_fast_llm()`, with thinking off. |
| `src/investment_agent/api.py` | The streaming endpoint now uses `agent.stream_answer()`, so there's no separate prompt. The `sources` event carries numbered sources plus the coverage rating. |
| `src/investment_agent/static/index.html` | A small built-in Markdown renderer for headings, lists, bold and quotes, with no external library. All model text is HTML-escaped first, and `[n]` links only ever point to URLs from the checked source list. Adds a colored coverage badge and a numbered source list, and highlights the one-line conclusion. |
| `src/investment_agent/cli.py` | Prints the coverage rating and the numbered sources after each answer. |
| `tests/test_prompting.py` | **New.** 6 tests: coverage counting, prompt structure, the stream fallback when thinking uses the whole budget, no fallback when an answer exists, and the `analyze()` fallback. |
| `.env.example` | Documents the three new settings. |
| `../../.claude/launch.json` (session folder) | Launch config so Claude's browser preview can start the server. Not part of the project; safe to delete. |

### Verification
- `pytest`: 40 passed, 15 failed. **All 15 failures already existed before these changes** (21 failed
  before). They are old tests that no longer match the classmate's code, e.g. they expect Google
  News RSS / Finnhub behavior or a static ticker table. Some depend on live LLM output, so results
  can vary. The suite runs in about 33 s instead of about 230 s, because alias extraction no longer
  waits for long reasoning.
- Live test in the browser with the Nvidia/short question: the answer had all five sections, 4
  "against" points, single-source flags, and working `[n]` links.
- Timing on the same question with the same 4 cached articles: `LLM_THINKING=on` took **191 s**
  (7.2k characters of reasoning). `LLM_THINKING=off` took **26 s**. Both produced the full
  structure and neither needed the fallback. The thinking-off answer was a bit sloppier: it left out
  the「（單一來源）」flags and listed already-past dates under「接下來可觀察的事件」. So the default
  stays `on` for accuracy, and `off` is there for fast demos.

### Not changed (still worth doing)
- `.env` uses `MAX_EVIDENCE_AGE_DAYS`, but the code reads `RAG_MAX_AGE_DAYS`, so the 7-day
  window the classmate intended isn't applied.
- The README still describes the older Google-News-RSS-only pipeline.
- The 15 old failing tests.
