"""整合 Agent 的事後確定性數字核查（不呼叫 LLM）。

將本輪「使用者問題＋長期記憶摘要＋所有工具回傳的 JSON」合併為可信依據池，
檢查回答中出現的百分比、小數、千分位與三位數以上數字是否都能追溯到工具輸出（容許合理的四捨五入），
同時擷取本輪新聞工具回報的「資料廣度」與畫圖工具產生的圖片路徑。
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from news_research.verification import _DATE, _NUMBER

_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})
_ANY_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _clean_text(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_DASHES)


def _extract_floats(text: str) -> list[float]:
    vals: list[float] = []
    for raw in _ANY_NUM.findall(_clean_text(text)):
        try:
            vals.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return vals


def _to_float(token: str) -> float | None:
    try:
        return float(token.replace(",", "").replace("%", "").strip())
    except ValueError:
        return None


def _number_supported(token: str, raw_haystack: str, haystack_nums: list[float]) -> bool:
    """數字有沒有出現在工具回傳裡（允許四捨五入）。

    2026-12-19 收緊（劉碩文）：原本用「子字串」比對、百分比容許 ±0.6，工具回傳一長，
    幾乎任何百分比都找得到相近的數字（實測一次選股結果約 10 檔，隨機編的百分比有 59% 會通過）。
    改成：
    - 完整數字比對：「26.5」不會因為工具裡有「126.53」就通過；
    - 容許誤差看回答寫到小數第幾位：寫「17.5%」容許 ±0.05、寫「18%」容許 ±0.5（就是四捨五入的範圍）。
    仍然允許正負號不同（「回撤 17.5%」對工具的 -17.53）、比例換成百分比（0.264 → 26.4%）、元換成萬元。
    """
    norm_tok = re.sub(r"[\s,]", "", token).rstrip("%")
    if re.search(rf"(?<![\d.]){re.escape(norm_tok)}(?![\d])", raw_haystack):
        return True
    val = _to_float(token)
    if val is None:
        return True
    decimals = len(norm_tok.split(".")[1]) if "." in norm_tok else 0
    tol = 0.5 * 10 ** -decimals + 1e-9
    is_pct = "%" in token
    for h in haystack_nums:
        candidates = (h, h * 100.0, h / 10000.0) if is_pct else (h, h / 10000.0)
        if any(abs(abs(val) - abs(cand)) <= tol for cand in candidates):
            return True
    return False


def _parse_tool_payloads(content) -> tuple[str, list[dict]]:
    """將工具回傳內容（純字串或 MCP content blocks list）統一轉成文字與解析後的 dict 清單。"""
    raw_texts: list[str] = []
    if isinstance(content, str):
        raw_texts.append(content)
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                raw_texts.append(block["text"])
            elif isinstance(block, str):
                raw_texts.append(block)
            else:
                raw_texts.append(json.dumps(block, ensure_ascii=False))
    else:
        raw_texts.append(json.dumps(content, ensure_ascii=False))

    dicts: list[dict] = []
    for text in raw_texts:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                dicts.append(parsed)
        except Exception:
            continue
    return "\n".join(raw_texts), dicts


def extract_turn_artifacts(turn_messages: list) -> dict:
    """從單輪對話訊息中擷取：工具呼叫清單、所有工具回傳文本、K 線圖檔名與新聞資料廣度。
    工具呼叫的參數（例如天數 120）也算進回傳文本，避免回答引用參數時被誤判成沒有依據。"""
    tool_calls: list[dict] = []
    call_by_id: dict[str, dict] = {}
    tool_texts: list[str] = []
    charts: list[str] = []
    evidence_strength: dict | None = None

    for m in turn_messages:
        for c in getattr(m, "tool_calls", None) or []:
            entry = {"name": c["name"], "args": c.get("args", {})}
            tool_calls.append(entry)
            cid = c.get("id")
            if cid:
                call_by_id[str(cid)] = entry
        if getattr(m, "type", "") == "tool":
            text, payloads = _parse_tool_payloads(m.content)
            tool_texts.append(text)
            target_call = call_by_id.get(str(getattr(m, "tool_call_id", "") or ""))
            for data in payloads:
                if data.get("image"):
                    charts.append(Path(str(data["image"]).replace("\\", "/")).name)
                if data.get("tool") == "research_news" and isinstance(data.get("evidence_strength"), dict):
                    evidence_strength = data["evidence_strength"]
                raw_sub = data.get("sub_tools")
                if isinstance(raw_sub, list) and raw_sub:
                    normalized_sub = [
                        {
                            "name": str(item.get("name", "")),
                            "status": str(item.get("status", "")),
                            "detail": str(item.get("detail", "")),
                        }
                        for item in raw_sub
                        if isinstance(item, dict) and item.get("name")
                    ]
                    if normalized_sub:
                        matched = target_call
                        if matched is None:
                            tname = data.get("tool")
                            matched = next(
                                (tc for tc in tool_calls if tc["name"] == tname and "sub_tools" not in tc),
                                None,
                            )
                        if matched is not None:
                            matched["sub_tools"] = normalized_sub
                            if isinstance(data.get("used_web"), bool):
                                matched["used_web"] = data["used_web"]

    if tool_texts and tool_calls:
        tool_texts.append(json.dumps([c["args"] for c in tool_calls], ensure_ascii=False))

    return {
        "tool_calls": tool_calls,
        "tool_texts": tool_texts,
        "charts": list(dict.fromkeys(charts)),
        "evidence_strength": evidence_strength,
    }


def verify_turn_numbers(answer: str, question: str, tool_texts: list[str], memory_summary: str = "") -> dict:
    """核查回答中的關鍵數字是否都能在問題、記憶或本輪工具回傳中找到。"""
    if not tool_texts:
        return {
            "checked": 0,
            "verified": 0,
            "issues": [],
            "summary": "自動數字核查：本輪未呼叫資料工具，跳過數值比對。",
        }

    haystack = _clean_text("\n".join([question, memory_summary, *tool_texts]))
    compact_haystack = re.sub(r"[\s,]", "", haystack)
    haystack_nums = _extract_floats(haystack)

    checked = verified = 0
    issues: list[str] = []
    for raw_line in _clean_text(answer).splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # 去掉網址與日期，避免誤檢 URL 編號或年份
        cleaned_line = re.sub(r"https?://\S+", " ", line)
        cleaned_line = _DATE.sub(" ", cleaned_line)
        for match in _NUMBER.finditer(cleaned_line):
            tok = match.group(0)
            checked += 1
            if _number_supported(tok, compact_haystack, haystack_nums):
                verified += 1
            else:
                issues.append(f"數字「{tok}」在工具回傳中找不到依據：{line[:60]}")

    if issues:
        summary = f"自動數字核查：發現 {len(issues)} 個未在工具資料中找到的數字，請人工確認。"
    elif checked:
        summary = f"自動數字核查：通過（回答中 {checked} 個關鍵數字皆有工具依據）。"
    else:
        summary = "自動數字核查：通過（無需核對之關鍵數字）。"
    return {"checked": checked, "verified": verified, "issues": issues, "summary": summary}