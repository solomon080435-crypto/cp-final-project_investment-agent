"""Unified multi-provider embedding factory and per-model Chroma path resolver.

Supports switching providers via `.env` without changing code or deleting old Chroma indices:
  - EMBED_PROVIDER=nvidia  (default) -> NVIDIAEmbeddings(..., truncate="END")
  - EMBED_PROVIDER=gemini            -> Google Gemini REST API (zero extra dependencies)
  - EMBED_PROVIDER=local             -> Local SentenceTransformer (optional extra `local-embed`)
"""

from __future__ import annotations

import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests
from langchain_core.embeddings import Embeddings
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

# Ensure `.env` from project root is loaded before reading env vars.
import news_research.config as _news_config  # noqa: F401

DEFAULT_NVIDIA_EMBED_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_LOCAL_EMBED_MODEL = "BAAI/bge-m3"

_VALID_PROVIDERS = {"nvidia", "gemini", "local"}
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_GEMINI_BATCH_SIZE = 50


def embed_provider() -> str:
    value = os.getenv("EMBED_PROVIDER", "nvidia").strip().casefold() or "nvidia"
    if value not in _VALID_PROVIDERS:
        valid = ", ".join(sorted(_VALID_PROVIDERS))
        raise ValueError(f"EMBED_PROVIDER must be one of: {valid} (got {value!r}).")
    return value


def embed_model_name(provider: str | None = None) -> str:
    prov = embed_provider() if provider is None else provider.strip().casefold()
    if prov == "nvidia":
        return os.getenv("NVIDIA_EMBED_MODEL", DEFAULT_NVIDIA_EMBED_MODEL).strip() or DEFAULT_NVIDIA_EMBED_MODEL
    if prov == "gemini":
        return os.getenv("GEMINI_EMBED_MODEL", DEFAULT_GEMINI_EMBED_MODEL).strip() or DEFAULT_GEMINI_EMBED_MODEL
    if prov == "local":
        return os.getenv("LOCAL_EMBED_MODEL", DEFAULT_LOCAL_EMBED_MODEL).strip() or DEFAULT_LOCAL_EMBED_MODEL
    valid = ", ".join(sorted(_VALID_PROVIDERS))
    raise ValueError(f"EMBED_PROVIDER must be one of: {valid} (got {prov!r}).")


def gemini_output_dimensionality() -> int | None:
    raw = os.getenv("GEMINI_EMBED_DIM", "").strip()
    if not raw:
        return None
    dim = int(raw)
    if dim <= 0:
        raise ValueError("GEMINI_EMBED_DIM must be a positive integer.")
    return dim


def chroma_dir_for(
    base_dir: Path | str,
    provider: str | None = None,
    model: str | None = None,
) -> Path:
    """Return an isolated Chroma persistence directory per (provider, model) pair."""
    prov = embed_provider() if provider is None else provider.strip().casefold()
    mod = embed_model_name(prov) if model is None else model.strip()
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "--", mod).strip("-") or "default"
    slug = f"{prov}__{safe_model}"
    if prov == "gemini":
        dim = gemini_output_dimensionality()
        if dim is not None:
            slug = f"{slug}__d{dim}"
    return Path(base_dir) / slug


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm <= 0.0:
        return vector
    return [x / norm for x in vector]


class GeminiEmbeddings(Embeddings):
    """Lightweight Google Gemini Embeddings client using `requests` (zero extra deps)."""

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_EMBED_MODEL,
        *,
        api_key: str | None = None,
        output_dimensionality: int | None = None,
        base_url: str = _GEMINI_BASE_URL,
        timeout: int = 60,
        max_retries: int = 3,
    ) -> None:
        key = (api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "使用 EMBED_PROVIDER=gemini 需要在 .env 設定 GEMINI_API_KEY"
                "（可至 https://aistudio.google.com/ 免費申請）。"
            )
        self.model = model.removeprefix("models/")
        self.api_key = key
        self.output_dimensionality = (
            gemini_output_dimensionality() if output_dimensionality is None else output_dimensionality
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            if response.status_code in {429, 503} and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After", "").strip()
                delay = float(retry_after) if retry_after.isdigit() else float(2 ** (attempt + 1))
                time.sleep(min(delay, 30.0))
                continue
            if not response.ok:
                detail = response.text[:500]
                last_error = RuntimeError(
                    f"Gemini Embedding API 錯誤 [{response.status_code}] ({self.model}): {detail}"
                )
                raise last_error
            return response.json()
        assert last_error is not None
        raise last_error

    def _build_request(self, text: str, task_type: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        if self.output_dimensionality is not None:
            body["outputDimensionality"] = self.output_dimensionality
        return body

    def embed_query(self, text: str) -> list[float]:
        payload = self._build_request(text, "RETRIEVAL_QUERY")
        data = self._post_json(f"/models/{self.model}:embedContent", payload)
        values = data["embedding"]["values"]
        return _l2_normalize([float(x) for x in values])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _GEMINI_BATCH_SIZE):
            batch = texts[start : start + _GEMINI_BATCH_SIZE]
            payload = {
                "requests": [self._build_request(text, "RETRIEVAL_DOCUMENT") for text in batch]
            }
            data = self._post_json(f"/models/{self.model}:batchEmbedContents", payload)
            for item in data["embeddings"]:
                vectors.append(_l2_normalize([float(x) for x in item["values"]]))
        return vectors


def _resolve_local_device(requested: str | None) -> str:
    value = (requested or os.getenv("LOCAL_EMBED_DEVICE", "auto")).strip().casefold() or "auto"
    if value != "auto":
        return value
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str, device: str):
    hf_home = os.getenv("HF_HOME", "").strip()
    cache_folder: str | None = None
    if hf_home:
        Path(hf_home).mkdir(parents=True, exist_ok=True)
        cache_folder = hf_home
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "使用 EMBED_PROVIDER=local 需要安裝選用套件 sentence-transformers，"
            "請先執行：uv sync --extra local-embed"
        ) from error
    return SentenceTransformer(model_name, device=device, cache_folder=cache_folder)


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Local offline-capable SentenceTransformer embedder (supports GPU auto-detection & HF_HOME)."""

    def __init__(
        self,
        model: str = DEFAULT_LOCAL_EMBED_MODEL,
        *,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.device = _resolve_local_device(device)
        self._st_model = _load_sentence_transformer(self.model, self.device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._st_model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in vectors]

    def embed_query(self, text: str) -> list[float]:
        encode_kwargs: dict[str, Any] = {
            "normalize_embeddings": True,
            "show_progress_bar": False,
        }
        prompts = getattr(self._st_model, "prompts", None)
        if isinstance(prompts, dict) and prompts.get("query"):
            encode_kwargs["prompt_name"] = "query"
        vector = self._st_model.encode(text, **encode_kwargs)
        return [float(x) for x in vector]


def get_embedder() -> Embeddings:
    """Create the configured embedding client based on EMBED_PROVIDER."""
    prov = embed_provider()
    model = embed_model_name(prov)
    if prov == "nvidia":
        return NVIDIAEmbeddings(model=model, truncate="END")
    if prov == "gemini":
        return GeminiEmbeddings(model=model)
    return LocalSentenceTransformerEmbeddings(model=model)
