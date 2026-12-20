import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

from news_research.models import Evidence, SourceDocument

_YEAR_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_CHINESE_DATE_PATTERN = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
_RELATIVE_DATE_PATTERN = re.compile(
    r"^(?:(\d+)\s+(minutes?|mins?|hours?|hrs?|days?)\s+ago|"
    r"(just now|today|yesterday))$",
    re.IGNORECASE,
)


def _parse_published_at(value: str, *, now: datetime) -> datetime | None:
    value = value.strip()
    if not value:
        return None

    relative_date = _RELATIVE_DATE_PATTERN.fullmatch(value)
    if relative_date:
        amount = relative_date.group(1)
        unit = relative_date.group(2)
        label = relative_date.group(3)
        if label:
            relative_hours = {
                "just now": 0,
                "today": 12,
                "yesterday": 36,
            }[label.casefold()]
            return now - timedelta(hours=relative_hours)

        assert amount is not None and unit is not None
        value_amount = int(amount)
        normalized_unit = unit.casefold()
        if normalized_unit.startswith(("min",)):
            return now - timedelta(minutes=value_amount)
        if normalized_unit.startswith(("h",)):
            return now - timedelta(hours=value_amount)
        # Relative day labels are rounded, so keep a half-day safety margin.
        return now - timedelta(days=value_amount + 0.5)

    chinese_date = _CHINESE_DATE_PATTERN.search(value)
    if chinese_date:
        try:
            parsed = datetime(
                int(chinese_date.group(1)),
                int(chinese_date.group(2)),
                int(chinese_date.group(3)),
                tzinfo=timezone.utc,
            )
        except ValueError:
            return None
    else:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            parsed = None
            for date_format in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y"):
                try:
                    parsed = datetime.strptime(value, date_format)
                    break
                except ValueError:
                    continue
            if parsed is None:
                try:
                    parsed = parsedate_to_datetime(value)
                except (TypeError, ValueError, OverflowError):
                    return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_current_or_requested_historical(
    query: str,
    item: Evidence | SourceDocument,
    *,
    max_age_days: int,
    now: datetime | None = None,
) -> bool:
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    current_time = current_time.astimezone(timezone.utc)

    content = f"{item.title}\n{item.text}".casefold()
    historical_years = {
        int(year)
        for year in _YEAR_PATTERN.findall(query)
        if int(year) < current_time.year
    }
    if any(
        re.search(rf"(?<!\d){year}(?!\d)", content)
        for year in historical_years
    ):
        return True

    published_at = _parse_published_at(item.published_at, now=current_time)
    if published_at is None:
        return False
    if published_at > current_time + timedelta(days=1):
        return False
    return current_time - published_at <= timedelta(days=max_age_days)


# ---------------------------------------------------------------------------
# Search time windows
#
#   recent    : default. The last RAG_MAX_AGE_DAYS days (old behaviour,
#               including the "query names a past year" exception).
#   requested : the planner LLM read an explicit past period in the question
#               (e.g. "2024 年第三季"); only articles published inside it.
#   quiz      : set by the user (--quiz 20260917~20260929). Hard limit: no
#               article published after the end may reach the model, and the
#               "past year" exception is switched off to avoid leaks.
# ---------------------------------------------------------------------------

WINDOW_MODES = ("recent", "requested", "quiz")
MAX_WINDOW_DAYS = 366


@dataclass(frozen=True)
class TimeWindow:
    start: datetime
    end: datetime
    mode: str = "recent"

    def __post_init__(self) -> None:
        if self.mode not in WINDOW_MODES:
            raise ValueError(f"Unknown time-window mode: {self.mode}")
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("Time-window bounds must be timezone-aware.")
        if self.start > self.end:
            raise ValueError("Time-window start must not be after its end.")

    @property
    def days(self) -> int:
        return max(1, (self.end - self.start).days + 1)

    def contains(self, moment: datetime) -> bool:
        return self.start <= moment <= self.end

    def to_args(self) -> dict[str, str]:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "mode": self.mode,
        }

    def label(self) -> str:
        local = timezone(timedelta(hours=quiz_utc_offset_hours()))
        start = self.start.astimezone(local).date()
        end = self.end.astimezone(local).date()
        names = {"recent": "近期", "requested": "問題指定期間", "quiz": "測驗模式"}
        return f"{names[self.mode]} {start} ~ {end}"


# Extension point (2026-12-13): an outside caller, e.g. the team project's quiz_mode, can make
# every search that uses the default window see only a fixed past period. None = normal behaviour.
_WINDOW_OVERRIDE: TimeWindow | None = None


def set_window_override(window: TimeWindow | None) -> TimeWindow | None:
    """Use `window` wherever the default window would be used; returns the previous override."""
    global _WINDOW_OVERRIDE
    previous, _WINDOW_OVERRIDE = _WINDOW_OVERRIDE, window
    return previous


def window_override() -> TimeWindow | None:
    return _WINDOW_OVERRIDE


def local_today() -> date:
    """Today's date in the project's standard time zone (QUIZ_UTC_OFFSET, default UTC+8),
    or the override window's last day when one is active."""
    local = timezone(timedelta(hours=quiz_utc_offset_hours()))
    moment = _WINDOW_OVERRIDE.end if _WINDOW_OVERRIDE is not None else datetime.now(timezone.utc)
    return moment.astimezone(local).date()


def default_window(now: datetime | None = None) -> TimeWindow:
    from news_research.config import max_evidence_age_days

    if _WINDOW_OVERRIDE is not None and now is None:
        return _WINDOW_OVERRIDE
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return TimeWindow(
        start=current - timedelta(days=max_evidence_age_days()),
        end=current,
        mode="recent",
    )


def window_from_args(start: str = "", end: str = "", mode: str = "") -> TimeWindow:
    """Rebuild a window from tool arguments; empty arguments mean default."""
    if not (start and end and mode):
        return default_window()
    return TimeWindow(
        start=datetime.fromisoformat(start),
        end=datetime.fromisoformat(end),
        mode=mode,
    )


def quiz_utc_offset_hours() -> float:
    import os

    return float(os.getenv("QUIZ_UTC_OFFSET", "8"))


def _parse_day(value: str) -> datetime:
    value = value.strip()
    for date_format in ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, date_format)
        except ValueError:
            continue
    raise ValueError(f"Cannot read date '{value}'. Use YYYYMMDD, e.g. 20260917.")


def window_from_dates(
    start_day: str,
    end_day: str,
    mode: str,
    *,
    now: datetime | None = None,
) -> TimeWindow:
    """Whole local days [start 00:00, end 23:59:59] in QUIZ_UTC_OFFSET time
    (default UTC+8, Taiwan), converted to UTC; never extends past now."""
    local = timezone(timedelta(hours=quiz_utc_offset_hours()))
    start = _parse_day(start_day).replace(tzinfo=local)
    end = _parse_day(end_day).replace(tzinfo=local) + timedelta(days=1, microseconds=-1)
    if start > end:
        raise ValueError("The start date must not be after the end date.")
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    end = min(end.astimezone(timezone.utc), current)
    start = start.astimezone(timezone.utc)
    if start > end:
        raise ValueError("The requested period starts in the future.")
    if (end - start).days >= MAX_WINDOW_DAYS:
        raise ValueError(f"The period must be shorter than {MAX_WINDOW_DAYS} days.")
    return TimeWindow(start=start, end=end, mode=mode)


def parse_quiz_range(value: str, *, now: datetime | None = None) -> TimeWindow:
    """'20260917~20260929' (also accepts '-', 'to' or ',' as separator)."""
    parts = re.split(r"\s*(?:~|～|,|to|(?<=\d)-(?=\d{8}))\s*", value.strip())
    if len(parts) != 2:
        raise ValueError("Quiz range must look like 20260917~20260929.")
    return window_from_dates(parts[0], parts[1], "quiz", now=now)


def is_user_document(item: Evidence | SourceDocument) -> bool:
    """A local file the user indexed (not a news article from the web)."""
    return item.source.startswith("file:")


def accepts(
    query: str,
    item: Evidence | SourceDocument,
    window: TimeWindow,
) -> bool:
    """Date check used by every tool. 'recent' keeps the original rule.

    User documents added with `news-research index` (source starts with file:) are reference material
    such as annual reports: they do not expire after RAG_MAX_AGE_DAYS, but they are never visible before
    their date (so quiz mode cannot see a report published after the cutoff). Undated ones are rejected.
    """
    if is_user_document(item):
        published_at = _parse_published_at(item.published_at, now=window.end)
        return published_at is not None and published_at <= window.end
    if window.mode == "recent":
        from news_research.config import max_evidence_age_days

        return is_current_or_requested_historical(
            query, item, max_age_days=max_evidence_age_days(), now=window.end
        )
    published_at = _parse_published_at(item.published_at, now=window.end)
    return published_at is not None and window.contains(published_at)
