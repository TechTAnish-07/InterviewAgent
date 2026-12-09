from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
import pytest

from app.rag.chunker import Chunk
from app.rag.embedder import embed_query, embed_texts
from app.rag.store import LocalVectorStore


@pytest.mark.asyncio
async def test_embed_texts_and_query_batched():
    fake_response = SimpleNamespace(
        data=[
            {"embedding": [0.1, 0.2, 0.3]},
            {"embedding": [0.4, 0.5, 0.6]},
        ]
    )
    with patch("app.rag.embedder.aembedding", new=AsyncMock(return_value=fake_response)) as mock_emb:
        vecs = await embed_texts(["hello", "world"], api_key="test-key", model="gemini/text-embedding-004")
        assert len(vecs) == 2
        assert vecs[0] == [0.1, 0.2, 0.3]
        assert mock_emb.await_count == 1

    single_response = SimpleNamespace(data=[{"embedding": [0.9, 0.1, 0.0]}])
    with patch("app.rag.embedder.aembedding", new=AsyncMock(return_value=single_response)):
        q_vec = await embed_query("what is caching?", api_key="test-key")
        assert q_vec == [0.9, 0.1, 0.0]


def test_local_vector_store_crud_and_search(tmp_path: Path):
    store_file = tmp_path / "rag_store.json"
    store = LocalVectorStore(store_path=store_file)

    c1 = Chunk("Redis caching reduces latency.", "arch.md", "Architecture", "Caching", 1, 0)
    c2 = Chunk("PostgreSQL indexes speed up queries.", "arch.md", "Architecture", "DB", 2, 1)
    c3 = Chunk("Docker containers package apps.", "ops.md", "Ops", "Deploy", 1, 0)

    store.add_document("doc-arch", [c1, c2], [[1.0, 0.0], [0.0, 1.0]])
    store.add_document("doc-ops", [c3], [[0.2, 0.2]])

    # Re-ingesting doc-arch should replace old chunks, not duplicate them
    store.add_document("doc-arch", [c1, c2], [[1.0, 0.0], [0.0, 1.0]])

    docs = store.list_documents()
    assert len(docs) == 2
    arch_doc = next(d for d in docs if d["doc_id"] == "doc-arch")
    assert arch_doc["chunk_count"] == 2

    hits = store.search([0.95, 0.05], top_k=2)
    assert len(hits) == 2
    assert hits[0]["section"] == "Caching"
    assert hits[0]["score"] > hits[1]["score"]

    # Reload from disk to verify persistence
    reloaded = LocalVectorStore(store_path=store_file)
    assert len(reloaded.list_documents()) == 2

    assert reloaded.delete_document("doc-ops") is True
    assert reloaded.delete_document("doc-ops") is False
    assert len(reloaded.list_documents()) == 1
