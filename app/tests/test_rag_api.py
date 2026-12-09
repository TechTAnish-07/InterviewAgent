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
