"""Keep "future" text out of articles when searching a past period (quiz mode or a question about a past period).

Articles are downloaded today, so a page published inside the period can still contain text written later:
"Update (Nov 5): shares fell 10%". The search only checks the publish date, so this module also checks the text.
Normal searches (window mode "recent") are not affected.

Two cheap checks, no LLM:
1. trim_later_text(): cut the article at the first "Update:" line or the first full date (with a year)
   after the period's last day. A full date after the cutoff in a news article is usually a later update or
   correction. Plans like "the earnings call is on Nov 13" can also be cut, which is the safe direction.
2. page_date_is_after(): the page's own date (from its HTML metadata) is later than the period. That means the
   search engine's date was wrong, or the page was rewritten later.
"""

import re
from datetime import date, datetime, timedelta, timezone

from news_research.freshness import TimeWindow, quiz_utc_offset_hours

_MONTHS = {
    name: index
    for index, names in enumerate(
        (("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",),
         ("jun", "june"), ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"),
         ("oct", "october"), ("nov", "november"), ("dec", "december")),
        start=1,
    )
    for name in names
}

# 2026-11-05、2026/11/5、2026.11.05、2026年11月5日
_NUMERIC_DATE = re.compile(r"(20\d\d)\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?")
# Nov 5, 2026 / November 5 2026 / Nov. 5th, 2026
_ENGLISH_DATE = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(20\d\d)\b",
    re.IGNORECASE,
)
# 5 November 2026
_ENGLISH_DATE_DMY = re.compile(
    r"\b(\d{1,2})\s+(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?,?\s+(20\d\d)\b",
    re.IGNORECASE,
)
# A line that starts an update or correction: "Update:", "UPDATED 3:45 PM", "(更新)", "【更新】", "Correction:"
_UPDATE_LINE = re.compile(
    r"^[ \t]*[\(\[（【]?[ \t]*(?:updated?|correction|更新|更正|最新進度)[ \t]*(?:[:：\)\]）】\d]|$)",
    re.IGNORECASE | re.MULTILINE,
)


def is_past_window(window: TimeWindow | None) -> bool:
    return window is not None and window.mode != "recent"


def _last_day(window: TimeWindow) -> date:
    local = timezone(timedelta(hours=quiz_utc_offset_hours()))
    return window.end.astimezone(local).date()


def _safe_date(year: str, month: int | str, day: str) -> date | None:
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None


def _dates_in(text: str) -> list[tuple[int, date]]:
    found: list[tuple[int, date]] = []
    for match in _NUMERIC_DATE.finditer(text):
        if (day := _safe_date(match.group(1), match.group(2), match.group(3))) is not None:
            found.append((match.start(), day))
    for match in _ENGLISH_DATE.finditer(text):
        month = _MONTHS[match.group(1).casefold()]
        if (day := _safe_date(match.group(3), month, match.group(2))) is not None:
            found.append((match.start(), day))
    for match in _ENGLISH_DATE_DMY.finditer(text):
        month = _MONTHS[match.group(2).casefold()]
        if (day := _safe_date(match.group(3), month, match.group(1))) is not None:
            found.append((match.start(), day))
    return found


def trim_later_text(text: str, window: TimeWindow | None) -> str:
    """Return the part of `text` before the first update line or full date after the window's last day."""
    if not is_past_window(window) or not text:
        return text
    last_day = _last_day(window)
    cuts = [match.start() for match in _UPDATE_LINE.finditer(text)]
    cuts += [position for position, day in _dates_in(text) if day > last_day]
    if not cuts:
        return text
    return text[: min(cuts)].rstrip()


def page_date_is_after(page_date: str | None, window: TimeWindow | None) -> bool:
    """True when the page's own date (YYYY-MM-DD..., from its metadata) is after the window's last day."""
    if not is_past_window(window) or not page_date:
        return False
    try:
        day = datetime.fromisoformat(page_date[:10]).date()
    except ValueError:
        return False
    return day > _last_day(window)
