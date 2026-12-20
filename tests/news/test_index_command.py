"""news-research index：使用者自己加的文件（例如年報）要找得到，而且測驗模式看不到之後才發布的。"""

from datetime import datetime, timezone

from news_research import cli
from news_research.freshness import accepts, default_window, parse_quiz_range
from news_research.models import SourceDocument


class _Store:
    added = []

    def add_sources(self, sources):
        _Store.added.extend(sources)
        return len(sources)


def test_index_saves_a_date_title_and_company(tmp_path, monkeypatch):
    path = tmp_path / "report.txt"
    path.write_text("NVIDIA revenue grew 50% in fiscal 2026.", encoding="utf-8")
    monkeypatch.setattr(cli, "RAGStore", _Store)
    _Store.added = []

    cli.index_file(path, "2026-03-01", "NVIDIA 2026 annual report", "NVIDIA,NVDA")

    doc = _Store.added[0]
    assert doc.published_at.startswith("2026-03-01")
    assert doc.title == "NVIDIA 2026 annual report"
    assert doc.aliases == ("NVIDIA", "NVDA")
    assert doc.source.startswith("file:")


def test_index_without_date_uses_the_file_date(tmp_path, monkeypatch):
    path = tmp_path / "notes.md"
    path.write_text("NVIDIA notes", encoding="utf-8")
    monkeypatch.setattr(cli, "RAGStore", _Store)
    _Store.added = []

    cli.index_file(path)

    assert _Store.added[0].published_at != ""


def test_user_documents_do_not_expire_but_stay_hidden_before_their_date():
    report = SourceDocument(title="NVIDIA annual report", text="NVIDIA revenue grew.",
                            source="file:///C:/docs/report.txt", published_at="2026-03-01T00:00:00+08:00")
    news = SourceDocument(title="NVIDIA revenue news", text="NVIDIA revenue grew.",
                          source="https://example.test/news", published_at="2026-03-01T00:00:00+08:00")
    now = default_window(datetime(2026, 12, 19, tzinfo=timezone.utc))

    assert accepts("NVDA revenue", report, now)        # 九個月前的年報仍然可以用
    assert not accepts("NVDA revenue", news, now)      # 一般新聞照舊只看最近 RAG_MAX_AGE_DAYS 天
    assert accepts("NVDA revenue", report, parse_quiz_range("20261020~20261030"))
    assert not accepts("NVDA revenue", report, parse_quiz_range("20260201~20260215"))  # 測驗截止日在發布之前

    undated = SourceDocument(title="NVIDIA notes", text="x", source="file:///C:/docs/n.txt")
    assert not accepts("NVDA revenue", undated, now)
