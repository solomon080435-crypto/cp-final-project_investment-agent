from dataclasses import dataclass


@dataclass(frozen=True)
class SourceDocument:
    title: str
    text: str
    source: str
    published_at: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class Evidence:
    text: str
    title: str
    source: str
    published_at: str
    relevance: float | None = None
    aliases: tuple[str, ...] = ()
