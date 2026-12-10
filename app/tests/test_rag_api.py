from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.controllers import rag_controller
from app.main import app
from app.rag.service import RagService
from app.rag.store import LocalVectorStore


def test_rag_api_ingest_query_list_delete(tmp_path: Path):
    rag_controller.rag_service = RagService(store=LocalVectorStore(tmp_path / "api_store.json"))
    client = TestClient(app)

    fake_llm_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Use Redis caching to cut DB latency [1]."))],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=18, total_tokens=138),
    )

    with (
        patch("app.rag.service.embed_texts", new=AsyncMock(return_value=[[0.9, 0.1]])),
        patch("app.rag.retriever.embed_query", new=AsyncMock(return_value=[0.9, 0.1])),
        patch("app.rag.generator.acompletion", new=AsyncMock(return_value=fake_llm_resp)),
    ):
        ingest_res = client.post(
            "/rag/ingest",
            json={
                "doc_id": "guide-1",
                "title": "System Design Guide",
                "source": "guide.md",
                "text": "# Caching\nUse Redis caching to reduce database load.",
            },
        )
        assert ingest_res.status_code == 200
        assert ingest_res.json()["chunks_indexed"] == 1

        docs_res = client.get("/rag/docs")
        assert docs_res.status_code == 200
        assert len(docs_res.json()) == 1

        query_res = client.post("/rag/query", json={"question": "How do we reduce DB load?"})
        assert query_res.status_code == 200
        body = query_res.json()
        assert "Redis caching" in body["answer"]
        assert body["citations"][0]["snippet"]
        assert body["timings"]["total_ms"] >= 0
        assert body["usage"]["total_tokens"] == 138
        assert body["usage"]["estimated_cost_usd"] > 0

        del_res = client.delete("/rag/docs/guide-1")
        assert del_res.status_code == 200

        # Empty store should gracefully refuse without calling LLM
        empty_res = client.post("/rag/query", json={"question": "Anything?"})
        assert empty_res.status_code == 200
        assert "couldn't find this in your material" in empty_res.json()["answer"].lower()
        assert empty_res.json()["citations"] == []


def test_rag_retrieve_is_bounded_to_one_document(tmp_path: Path):
    """The voice interviewer must only see chunks from the knowledge base it was given."""
    rag_controller.rag_service = RagService(store=LocalVectorStore(tmp_path / "retrieve_store.json"))
    client = TestClient(app)

    # Both documents are equally similar to the query; only doc_id may separate them.
    with (
        patch("app.rag.service.embed_texts", new=AsyncMock(return_value=[[0.9, 0.1]])),
        patch("app.rag.retriever.embed_query", new=AsyncMock(return_value=[0.9, 0.1])),
    ):
        for doc_id, title in (("kb-a", "Doc A"), ("kb-b", "Doc B")):
            res = client.post(
                "/rag/ingest",
                json={"doc_id": doc_id, "title": title, "text": f"# Topic\n{title} explains caching."},
            )
            assert res.status_code == 200

        scoped = client.post("/rag/retrieve", json={"query": "caching", "doc_id": "kb-a", "top_k": 5})
        assert scoped.status_code == 200
        chunks = scoped.json()["chunks"]
        assert chunks and all(c["doc_id"] == "kb-a" for c in chunks)
        assert chunks[0]["text"] and chunks[0]["page"] >= 1
        assert "retrieve_ms" in scoped.json()["timings"]

        unscoped = client.post("/rag/retrieve", json={"query": "caching", "top_k": 5})
        assert {c["doc_id"] for c in unscoped.json()["chunks"]} == {"kb-a", "kb-b"}

        missing = client.post("/rag/retrieve", json={"query": "caching", "doc_id": "nope"})
        assert missing.status_code == 200
        assert missing.json()["chunks"] == []
