import os
import time
import httpx
import numpy as np
from app.rag.embedder import embed_query
from app.rag.store import LocalVectorStore


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def mmr_select(
    query_vector: list[float],
    candidates: list[dict],
    k: int = 20,
    lambda_mult: float = 0.7,
) -> list[dict]:
    """
    Maximal Marginal Relevance: balances query relevance (lambda_mult)
    against redundancy with already-selected chunks (1 - lambda_mult).
    """
    if not candidates:
        return []

    q = np.asarray(query_vector, dtype=np.float32)
    vecs = [np.asarray(c["embedding"], dtype=np.float32) for c in candidates]
    selected_idx: list[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected_idx) < k:
        best_idx = remaining[0]
        best_mmr = -1e9
        for idx in remaining:
            rel = _cosine(q, vecs[idx])
            # Why: Penalize chunks too similar to ones we already picked so we get diverse coverage.
            max_sim = max((_cosine(vecs[idx], vecs[s]) for s in selected_idx), default=0.0)
            mmr_score = lambda_mult * rel - (1.0 - lambda_mult) * max_sim
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        selected_idx.append(best_idx)
        remaining.remove(best_idx)

    result = []
    for rank, idx in enumerate(selected_idx, start=1):
        item = {key: val for key, val in candidates[idx].items() if key != "embedding"}
        item["mmr_rank"] = rank
        result.append(item)
    return result


async def rerank_hits(
    query: str,
    hits: list[dict],
    top_n: int = 5,
    provider: str | None = None,
) -> list[dict]:
    """
    Rerank candidate chunks using Cohere or Jina Reranker (cross-encoder).
    Falls back to vector/MMR order if no reranker API key is configured.
    """
    if not hits:
        return []

    prov = (provider or os.getenv("RAG_RERANK_PROVIDER", "jina")).lower().strip()
    docs = [h["text"] for h in hits]

    scores: dict[int, float] = {}
    if prov == "cohere" and os.getenv("COHERE_API_KEY"):
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.cohere.com/v2/rerank",
                headers={"Authorization": f"Bearer {os.getenv('COHERE_API_KEY')}"},
                json={"model": "rerank-v3.5", "query": query, "documents": docs, "top_n": top_n},
            )
            resp.raise_for_status()
            for r in resp.json().get("results", []):
                scores[r["index"]] = float(r["relevance_score"])
    elif os.getenv("JINA_API_KEY"):
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.jina.ai/v1/rerank",
                headers={"Authorization": f"Bearer {os.getenv('JINA_API_KEY')}"},
                json={"model": "jina-reranker-v2-base-multilingual", "query": query, "documents": docs, "top_n": top_n},
            )
            resp.raise_for_status()
            for r in resp.json().get("results", []):
                scores[r["index"]] = float(r["relevance_score"])

    if not scores:
        # Why: Graceful fallback lets local tests run without a paid reranker key.
        out = []
        for idx, h in enumerate(hits[:top_n]):
            copy = dict(h)
            copy["rerank_score"] = h.get("vector_score", 0.0)
            copy["rerank_rank"] = idx + 1
            out.append(copy)
        return out

    reranked = []
    for idx, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]:
        copy = dict(hits[idx])
        copy["rerank_score"] = round(score, 4)
        copy["rerank_rank"] = len(reranked) + 1
        reranked.append(copy)
    return reranked


async def retrieve_and_rerank(
    query: str,
    store: LocalVectorStore,
    k: int | None = None,
    lambda_mult: float | None = None,
    top_n: int | None = None,
    api_key: str | None = None,
    embedding_model: str | None = None,
    doc_id: str | None = None,
) -> dict:
    """Run top-k vector + MMR retrieval, then cross-encoder reranking with stage timings."""
    k_val = k or int(os.getenv("RAG_RETRIEVE_K", "20"))
    lam_val = lambda_mult if lambda_mult is not None else float(os.getenv("RAG_MMR_LAMBDA", "0.7"))
    n_val = top_n or int(os.getenv("RAG_RERANK_TOP_N", "5"))

    t0 = time.perf_counter()
    q_vec = await embed_query(query, api_key=api_key, model=embedding_model)
    raw = store.search_candidates(q_vec, top_k=max(k_val * 2, 20), doc_id=doc_id)
    mmr_hits = mmr_select(q_vec, raw, k=k_val, lambda_mult=lam_val)
    retrieve_ms = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    final_hits = await rerank_hits(query, mmr_hits, top_n=n_val)
    rerank_ms = round((time.perf_counter() - t1) * 1000, 2)

    return {
        "before_rerank": mmr_hits,
        "after_rerank": final_hits,
        "timings_ms": {"retrieve": retrieve_ms, "rerank": rerank_ms},
    }
