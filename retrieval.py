"""Hybrid (BM25 + vector, RRF) retriever with metadata filters, access control, and a cross-encoder reranker."""
from __future__ import annotations
import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

from data import Chunk
from filters import Filters, User, build_auto_filters, FilterLogger

EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        self.model = SentenceTransformer(EMBED_MODEL)
        self.emb = self.model.encode([c.text for c in chunks], normalize_embeddings=True)

    def _allowed_mask(self, user: User, filters: Filters | None) -> np.ndarray:
        # Access control is ALWAYS applied; `user` is a required argument so it cannot be skipped.
        return np.array([
            c.confidentiality <= user.access_level and (filters is None or filters.matches(c))
            for c in self.chunks
        ])

    def search(self, query: str, user: User, filters: Filters | None = None, top_k: int = 50) -> list[Chunk]:
        mask = self._allowed_mask(user, filters)
        n_allowed = int(mask.sum())
        if n_allowed == 0:
            return []
        depth = min(top_k, n_allowed)

        bm = np.where(mask, self.bm25.get_scores(tokenize(query)), -np.inf)
        vec = np.where(mask, self.emb @ self.model.encode(query, normalize_embeddings=True), -np.inf)
        bm_rank = list(np.argsort(-bm)[:depth])
        vec_rank = list(np.argsort(-vec)[:depth])

        fused = rrf([bm_rank, vec_rank])[:top_k]
        results = [self.chunks[i] for i in fused]

        # defence in depth: never return anything above the user's level
        if any(c.confidentiality > user.access_level for c in results):
            raise PermissionError("access control violation")
        return results

    def search_auto(self, question: str, user: User, top_k: int = 50, min_year: int | None = 2025,
                    logger: FilterLogger | None = None) -> tuple[list[Chunk], Filters]:
        """Detect the department, apply filters automatically, log them."""
        filters = build_auto_filters(question, min_year=min_year)
        results, note = self.search(question, user, filters, top_k), ""
        if not results and filters.department:
            # wrong/over-narrow department guess: relax the department only (access + year stay enforced)
            filters = Filters(department=None, min_year=filters.min_year)
            results, note = self.search(question, user, filters, top_k), "department filter relaxed (no results)"
        if logger:
            logger.log(question, user, filters, [c.id for c in results[:5]], note)
        return results, filters


class Reranker:
    def __init__(self):
        self.model = CrossEncoder(RERANK_MODEL)

    def rerank(self, query: str, candidates: list[Chunk], top_k: int = 5) -> list[Chunk]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.text) for c in candidates])
        order = np.argsort(-scores)[:top_k]
        return [candidates[i] for i in order]
