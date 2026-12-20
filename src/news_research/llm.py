from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from news_research.config import (
    LLM_MODEL,
    analysis_max_tokens,
    analysis_thinking_enabled,
    helper_max_tokens,
)
from news_research.embeddings import get_embedder as _get_embedder

# Nemotron reasoning models count their hidden "thinking" tokens against the
# output limit. These request fields switch thinking on/off explicitly
# (verified against nvidia/nemotron-3-nano-omni-30b-a3b-reasoning).
_THINKING_ON = {"chat_template_kwargs": {"enable_thinking": True}}
_THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def get_embedder() -> Embeddings:
    return _get_embedder()


def get_llm(thinking: bool | None = None) -> ChatNVIDIA:
    """Main analysis model, with a budget large enough for reasoning + the
    final answer. thinking=None follows LLM_THINKING (default off: much
    faster; the answer is bound by the same evidence-only prompt either way).

    No frequency/presence penalty: the answer must repeat source numbers,
    names and dates exactly, and penalties push the model to paraphrase them.
    """
    if thinking is None:
        thinking = analysis_thinking_enabled()
    return ChatNVIDIA(
        model=LLM_MODEL,
        temperature=0.3,
        max_completion_tokens=analysis_max_tokens(),
        timeout=180,
        model_kwargs=_THINKING_ON if thinking else _THINKING_OFF,
    )


@lru_cache(maxsize=1)
def get_fast_llm() -> ChatNVIDIA:
    """Small structured tasks (alias extraction, tool routing): thinking off,
    so the JSON answer can never be cut off by a long reasoning trace."""
    return ChatNVIDIA(
        model=LLM_MODEL,
        temperature=0.0,
        max_completion_tokens=helper_max_tokens(),
        timeout=60,
        model_kwargs=_THINKING_OFF,
    )


@lru_cache(maxsize=1)
def get_answer_only_llm() -> ChatNVIDIA:
    """Fallback when the analysis model used its whole budget on thinking:
    same model and prompt, thinking off, so all tokens go to the answer."""
    return ChatNVIDIA(
        model=LLM_MODEL,
        temperature=0.3,
        max_completion_tokens=analysis_max_tokens(),
        timeout=180,
        model_kwargs=_THINKING_OFF,
    )
