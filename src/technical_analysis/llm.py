"""Connect to NVIDIA's models (given by TA; you don't need to edit this file).

CourseMate uses three models on build.nvidia.com, all with the same NVIDIA_API_KEY:
  the chat LLM (it thinks and calls tools)     ChatNVIDIA        get_llm() below
  an embedding model (text -> vector)          NVIDIAEmbeddings  EMBED_MODEL, used in rag.py (TODO 1)
  a reranking model (scores query + passage)   NVIDIARerank      RERANK_MODEL, used in rag.py (TODO 3)
"""

import os
import warnings

from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA, Model, register_model

# Read .env and put its values into environment variables (NVIDIA_API_KEY, NVIDIA_LLM_MODEL, ...).
load_dotenv()

# Chroma (the vector database) would otherwise send anonymous usage statistics.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# langchain-nvidia-ai-endpoints does not list these newer models yet and warns on every run.
# They work (tested), so we hide these warnings.
warnings.filterwarnings("ignore", message=".*not known to support tools.*")
warnings.filterwarnings("ignore", message=".*type is unknown.*")

EMBED_MODEL = os.getenv("NVIDIA_EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
RERANK_MODEL = os.getenv("NVIDIA_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b")

# Each hosted reranking model has its own URL. The rerankers langchain-nvidia-ai-endpoints knows were retired
# in 2026, so we tell it where the current one lives; after this, NVIDIARerank(model=RERANK_MODEL) just works.
register_model(Model(
    id=RERANK_MODEL,
    model_type="ranking",
    client="NVIDIARerank",
    endpoint=f"https://ai.api.nvidia.com/v1/retrieval/{RERANK_MODEL}/reranking",
))


def get_llm() -> ChatNVIDIA:
    """The chat model CourseMate thinks with."""
    return ChatNVIDIA(
        model=os.getenv("NVIDIA_LLM_MODEL", "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"),
        base_url=os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        temperature=0.0,
        # The model "thinks" before it answers; ChatNVIDIA keeps that reasoning out of the answer text.
        # We leave thinking on: the model then picks the right tools much more often. Each turn takes ~5-20 s.
        max_tokens=8192,  # room for the reasoning plus the answer (planning a whole timetable takes a lot of reasoning)
        timeout=300,  # seconds to wait for a reply (the default, 60 s, is too short for long reasoning)
    )
