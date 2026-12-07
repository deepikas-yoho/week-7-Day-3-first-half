"""Task 1 - hybrid top-50 -> cross-encoder rerank -> top-5, with rank before/after and latency."""
import time
import numpy as np

from data import build_corpus, QUESTIONS
from filters import User
from retrieval import HybridRetriever, Reranker

ADMIN = User("eval-admin", access_level=4)   # no access restriction for the offline evaluation
CANDIDATE_COUNTS = [10, 20, 30, 50]


def rank_of(gold_id, chunks, penalty):
    ids = [c.id for c in chunks]
    return ids.index(gold_id) + 1 if gold_id in ids else penalty


def main():
    retriever, reranker = HybridRetriever(build_corpus()), Reranker()
    reranker.rerank("warm up", retriever.chunks[:5])           # exclude model warm-up from timings

    cands = {q: retriever.search(q, ADMIN, None, top_k=50) for q, _ in QUESTIONS}

    # ---- rank of the correct chunk before / after reranking (50 candidates) ----
    print(f"{'#':>2} {'question':<55} {'before':>6} {'after':>6}")
    before_all, after_all = [], []
    for i, (q, gold) in enumerate(QUESTIONS, 1):
        c = cands[q]
        before = rank_of(gold, c, 51)
        after = rank_of(gold, reranker.rerank(q, c, top_k=len(c)), 51)
        before_all.append(before); after_all.append(after)
        print(f"{i:>2} {q[:55]:<55} {before:>6} {after:>6}")

    # ---- latency + quality by candidate depth ----
    rows = []
    for n in CANDIDATE_COUNTS:
        lat, hits, ranks = [], 0, []
        for q, gold in QUESTIONS:
            c = cands[q][:n]
            t = time.perf_counter()
            ranked = reranker.rerank(q, c, top_k=len(c))
            lat.append((time.perf_counter() - t) * 1000)
            r = rank_of(gold, ranked, n + 1)
            ranks.append(r); hits += r <= 5
        rows.append((n, hits / len(QUESTIONS), float(np.mean(ranks)), float(np.mean(lat))))

    print(f"\n{'candidates':>10} {'hit@5':>7} {'avg rank':>9} {'latency ms':>11}")
    for n, h, r, l in rows:
        print(f"{n:>10} {h:>7.2f} {r:>9.2f} {l:>11.1f}")

    # ---- choose the smallest depth that keeps the best quality ----
    best_hit = max(r[1] for r in rows)
    best_rank = min(r[2] for r in rows)
    chosen = next(r for r in rows if r[1] >= best_hit and r[2] <= best_rank + 0.1)
    lat50 = next(r[3] for r in rows if r[0] == 50)

    print(f"\nCorrect chunk average rank: {np.mean(before_all):.1f} -> {np.mean(after_all):.1f} | "
          f"Rerank latency for 50 candidates: {lat50:.0f} ms")
    print(f"Chosen candidate count: {chosen[0]} (hit@5={chosen[1]:.2f}, {chosen[3]:.0f} ms) - "
          f"smallest depth that keeps the best quality; going deeper only adds latency.")

    print("""
Bi-encoder vs cross-encoder:
1. A bi-encoder embeds the query and each chunk separately; relevance is the cosine/dot of two vectors.
2. Chunk vectors are precomputed and indexed, so searching thousands or millions of chunks takes milliseconds.
3. A cross-encoder feeds query and chunk together into one transformer, so every query token attends to every chunk token.
4. That joint attention scores relevance far more accurately, but nothing can be precomputed: one forward pass per (query, chunk) pair.
5. So use hybrid/bi-encoder search for cheap recall of the top-50 and the cross-encoder only to rerank those into the top-5.""")


if __name__ == "__main__":
    main()
