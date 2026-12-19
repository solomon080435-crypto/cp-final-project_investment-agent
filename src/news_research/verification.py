"""Automatic post-answer check against hallucination (deterministic, no LLM).

For every line of the answer:
- every citation [n] must point to an existing source;
- every "significant" number (percentages, decimals, numbers with 3+ digits
  or thousands separators) in a cited line must literally appear in one of
  the sources that line cites;
- a line in a factual section that contains such a number but no citation
  is reported as uncited.

It cannot judge meaning (a correct number attached to the wrong claim still
passes), so it is a safety net, not a proof. Numbers written in Chinese
words (e.g. 「兩成」) are not checked.
"""

import re
import unicodedata

from news_research.models import Evidence

_CITATION = re.compile(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]")
_NUMBER = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*%"      # 26%, 5.46 %
    r"|\d+\.\d+"                    # 3.5
    r"|\d{1,3}(?:,\d{3})+"          # 1,200
    r"|\d{3,}"                      # 2330, 2026
)
_DATE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}\s*(?:[-/.年]\s*\d{1,2}(?:\s*[-/.月]\s*\d{1,2}\s*日?)?)?(?:\s*年)?(?![\d.%])"
    r"|(?<!\d)(?:19|20)\d{2}\s*(?:Q[1-4]|財年)"
)
# Sections where claims must be backed by a citation.
_FACTUAL_SECTIONS = ("支持", "反對", "接下來", "預測")
_GAP_SECTIONS = ("尚未確認", "資料缺口")


_DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_DASHES)
    return re.sub(r"[\s,]", "", text)


def _cited_indices(line: str) -> list[int]:
    found: list[int] = []
    for group in _CITATION.findall(line):
        found.extend(int(n) for n in re.split(r"\s*[,，、]\s*", group))
    return found


def check_answer(answer: str, evidence: list[Evidence]) -> dict[str, object]:
    sources = {
        idx: _normalize(f"{item.title}\n{item.text}")
        for idx, item in enumerate(evidence, start=1)
    }
    all_sources = "\n".join(sources.values())
    issues: list[str] = []
    numbers_checked = numbers_found = citations = 0
    section = ""

    single_source_claims = 0
    for raw_line in unicodedata.normalize("NFKC", answer).translate(_DASHES).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            section = line.lstrip("#").strip()
            continue
        indices = _cited_indices(line)
        citations += len(indices)
        if len(set(indices)) == 1 and any(name in section for name in _FACTUAL_SECTIONS):
            single_source_claims += 1
        for idx in indices:
            if idx not in sources:
                issues.append(f"引用 [{idx}] 不存在（只有 {len(sources)} 個來源）：{line[:60]}")

        # Dates and years are written in many formats (2026-11-18 vs 11月18日),
        # so they are not compared; amounts and percentages are.
        checkable = _DATE.sub(" ", _CITATION.sub(" ", line))
        numbers = [m.group(0) for m in _NUMBER.finditer(checkable)]
        if not numbers or any(gap in section for gap in _GAP_SECTIONS):
            continue
        valid = [i for i in indices if i in sources]
        haystack = "\n".join(sources[i] for i in valid) if valid else all_sources
        for number in numbers:
            numbers_checked += 1
            if _normalize(number) in haystack:
                numbers_found += 1
            elif valid:
                cited = "".join(f"[{i}]" for i in valid)
                issues.append(f"數字「{number}」在引用的來源 {cited} 中找不到：{line[:60]}")
            else:
                issues.append(f"數字「{number}」在所有來源中都找不到：{line[:60]}")
        if not indices and any(name in section for name in _FACTUAL_SECTIONS):
            issues.append(f"含數字但沒有標註來源：{line[:60]}")

    if issues:
        summary = f"自動引用檢查：發現 {len(issues)} 個需要人工確認的地方。"
    elif numbers_checked:
        summary = f"自動引用檢查：通過（{numbers_checked} 個數字都能在所引用的來源中找到）。"
    else:
        summary = "自動引用檢查：通過（回答中沒有需要核對的數字）。"
    if single_source_claims:
        summary += f" 另有 {single_source_claims} 個重點只引用單一來源，可信度較低。"
    return {
        "citations": citations,
        "numbers_checked": numbers_checked,
        "numbers_found": numbers_found,
        "issues": issues,
        "single_source_claims": single_source_claims,
        "summary": summary,
    }
