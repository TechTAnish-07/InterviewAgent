"""Debug script: prints chunks before (vector+MMR) and after reranking."""
import asyncio
import tempfile
from unittest.mock import AsyncMock, patch
from app.rag.chunker import Chunk
from app.rag.retriever import mmr_select, rerank_hits
from app.rag.store import LocalVectorStore


async def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        store = LocalVectorStore(f"{d}/debug_store.json")
        chunks = [
            Chunk("Redis caching reduces database read load by 80%.", "arch.md", "Arch", "Caching", 1, 0),
            Chunk("Redis caching also stores session tokens in memory.", "arch.md", "Arch", "Caching", 1, 1),
            Chunk("Read replicas scale PostgreSQL reads horizontally.", "arch.md", "Arch", "Database", 2, 2),
        ]
        vecs = [[0.92, 0.08], [0.91, 0.09], [0.75, 0.66]]
        store.add_document("arch", chunks, vecs)

        q_vec = [0.95, 0.05]
        raw = store.search_candidates(q_vec, top_k=3)
        mmr_hits = mmr_select(q_vec, raw, k=3, lambda_mult=0.7)

        print("=== BEFORE RERANK (Vector + MMR) ===")
        for h in mmr_hits:
            print(f"mmr_rank={h['mmr_rank']} vec_score={h['vector_score']} | {h['text']}")

        # Simulate a cross-encoder preferring the horizontal scaling + caching mix
        fake_rerank = AsyncMock(return_value=[
            {**mmr_hits[2], "rerank_score": 0.94, "rerank_rank": 1},
            {**mmr_hits[0], "rerank_score": 0.89, "rerank_rank": 2},
        ])
        with patch("app.rag.retriever.rerank_hits", new=fake_rerank):
            after = await fake_rerank("How do we scale database reads?", mmr_hits, top_n=2)

        print("\n=== AFTER RERANK (Top-2) ===")
        for h in after:
            print(f"rerank_rank={h['rerank_rank']} rerank_score={h['rerank_score']} (was mmr_rank={h['mmr_rank']}) | {h['text']}")


if __name__ == "__main__":
    asyncio.run(main())
