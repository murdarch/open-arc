"""CPU vector embedding backend and cosine-similarity router for CPU-ARC."""

from __future__ import annotations

import importlib.util
import re

_TICKER_RE = re.compile(r"\bticker\s+([A-Z_]{2,12})\b")
_YEAR_RE = re.compile(r"\b(?:FY|CY)?(20\d{2})\b")
_DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_NUM_RE = re.compile(r"\$?\d+(?:\.\d+)?%?")


def mask_structural_intent(text: str) -> str:
    """Replace surface entity/number literals with typed placeholders so embeddings reflect intent."""
    s = _DATE_RE.sub("<DATE>", text)
    s = _TICKER_RE.sub("ticker <TICKER>", s)
    s = re.sub(r"\b(FY|CY)(20\d{2})\b", r"\1<YEAR>", s)
    s = _YEAR_RE.sub("<YEAR>", s)
    s = _NUM_RE.sub("<NUM>", s)
    return s
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np


class EmbeddingBackend:
    def embed_many(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed_many([text])[0]


class FastEmbedBackend(EmbeddingBackend):
    """On-CPU ONNX Runtime embedding backend (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", local_files_only: bool = False) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, local_files_only=local_files_only)

    def embed_many(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(list(self._model.embed(texts)), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return vecs / norms


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


@dataclass
class ARCCacheEntry:
    cache_id: str
    seed_query: str
    template_description: str
    module_path: Path
    entrypoint: str = "run_arc"
    seed_vector: np.ndarray | None = None
    template_vector: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _callable: Callable[..., Any] | None = field(default=None, repr=False)

    def load_callable(self) -> Callable[..., Any]:
        if self._callable is not None:
            return self._callable
        mod_name = f"open_arc_compiled_{self.cache_id}"
        spec = importlib.util.spec_from_file_location(mod_name, self.module_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load compiled ARC module at {self.module_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        fn = getattr(module, self.entrypoint)
        self._callable = fn
        return fn


@dataclass
class RouteMatch:
    hit: bool
    score: float
    threshold: float
    entry: ARCCacheEntry | None
    score_seed: float = 0.0
    score_template: float = 0.0


class ARCRouter:
    """Vector-similarity router matching incoming queries to compiled CPU-ARC modules."""

    def __init__(self, backend: EmbeddingBackend, threshold: float = 0.80) -> None:
        self.backend = backend
        self.threshold = threshold
        self.entries: list[ARCCacheEntry] = []

    def register(
        self,
        cache_id: str,
        seed_query: str,
        module_path: Path,
        template_description: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> ARCCacheEntry:
        masked_seed = mask_structural_intent(seed_query)
        texts = [seed_query, masked_seed]
        vecs = self.backend.embed_many(texts)
        entry = ARCCacheEntry(
            cache_id=cache_id,
            seed_query=seed_query,
            template_description=template_description or masked_seed,
            module_path=Path(module_path),
            seed_vector=vecs[0],
            template_vector=vecs[1],
            metadata=metadata or {},
        )
        self.entries.append(entry)
        return entry

    def route(self, query: str, threshold: float | None = None, *, masked: bool = True) -> RouteMatch:
        cutoff = self.threshold if threshold is None else threshold
        if not self.entries:
            return RouteMatch(hit=False, score=0.0, threshold=cutoff, entry=None)

        q_raw_vec, q_mask_vec = self.backend.embed_many([query, mask_structural_intent(query)])
        best_entry: ARCCacheEntry | None = None
        best_score = -1.0
        best_seed = 0.0
        best_tmpl = 0.0

        for entry in self.entries:
            s_seed = cosine_similarity(q_raw_vec, entry.seed_vector) if entry.seed_vector is not None else 0.0
            s_tmpl = cosine_similarity(q_mask_vec, entry.template_vector) if entry.template_vector is not None else 0.0
            score = s_tmpl if masked else s_seed
            if score > best_score:
                best_score = score
                best_entry = entry
                best_seed = s_seed
                best_tmpl = s_tmpl

        return RouteMatch(
            hit=bool(best_entry is not None and best_score >= cutoff),
            score=round(best_score, 6),
            threshold=cutoff,
            entry=best_entry if best_score >= cutoff else None,
            score_seed=round(best_seed, 6),
            score_template=round(best_tmpl, 6),
        )
