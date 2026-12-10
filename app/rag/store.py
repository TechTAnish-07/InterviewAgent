import json
import os
from pathlib import Path
import numpy as np
from app.rag.chunker import Chunk


class LocalVectorStore:
    """Lightweight JSON + NumPy vector store supporting add, cosine search, list, and delete."""

    def __init__(self, store_path: str | Path | None = None):
        default_path = os.getenv("RAG_STORE_PATH", "data/rag_store.json")
        self.path = Path(store_path or default_path)
        self._records: list[dict] = self._load()

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Why: Writing to a temp file and replacing prevents corrupt JSON on crash.
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._records), encoding="utf-8")
        tmp.replace(self.path)

    def add_document(self, doc_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        # Why: Removing prior chunks for doc_id makes re-ingesting the same document idempotent.
        self._records = [r for r in self._records if r.get("doc_id") != doc_id]
        for chunk, vec in zip(chunks, embeddings):
            self._records.append({
                "doc_id": doc_id,
                "text": chunk.text,
                "source": chunk.source,
                "title": chunk.title,
                "section": chunk.section,
                "page": chunk.page,
                "position": chunk.position,
                "embedding": vec,
            })
        self._save()
        return len(chunks)

    def search(self, query_vector: list[float], top_k: int = 4) -> list[dict]:
        if not self._records or not query_vector or top_k <= 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0.0:
            return []

        scored: list[tuple[float, dict]] = []
        for rec in self._records:
            v = np.asarray(rec["embedding"], dtype=np.float32)
            v_norm = np.linalg.norm(v)
            # Why: Cosine similarity measures angle (meaning) regardless of vector magnitude.
            score = float(np.dot(q, v) / (q_norm * v_norm)) if v_norm > 0.0 else 0.0
            scored.append((score, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "doc_id": rec["doc_id"],
                "score": round(score, 4),
                "text": rec["text"],
                "source": rec["source"],
                "title": rec["title"],
                "section": rec["section"],
                "page": rec["page"],
                "position": rec["position"],
            }
            for score, rec in scored[:top_k]
        ]

    def search_candidates(
        self,
        query_vector: list[float],
        top_k: int = 20,
        doc_id: str | None = None,
    ) -> list[dict]:
        """Return top_k candidates including their embedding vectors for MMR selection.

        If doc_id is given, only chunks of that document are searched. Why: a mock interview
        is bounded to ONE knowledge base, so other uploaded documents must never leak in.
        """
        if not self._records or not query_vector or top_k <= 0:
            return []
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0.0:
            return []
        scored: list[tuple[float, dict]] = []
        for rec in self._records:
            if doc_id is not None and rec.get("doc_id") != doc_id:
                continue
            v = np.asarray(rec["embedding"], dtype=np.float32)
            v_norm = np.linalg.norm(v)
            score = float(np.dot(q, v) / (q_norm * v_norm)) if v_norm > 0.0 else 0.0
            scored.append((score, rec))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {
                "doc_id": rec["doc_id"],
                "vector_score": round(score, 4),
                "text": rec["text"],
                "source": rec["source"],
                "title": rec["title"],
                "section": rec["section"],
                "page": rec["page"],
                "position": rec["position"],
                "embedding": rec["embedding"],
            }
            for score, rec in scored[:top_k]
        ]

    def list_documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for rec in self._records:
            did = rec["doc_id"]
            if did not in docs:
                docs[did] = {
                    "doc_id": did,
                    "title": rec["title"],
                    "source": rec["source"],
                    "chunk_count": 0,
                }
            docs[did]["chunk_count"] += 1
        return list(docs.values())

    def delete_document(self, doc_id: str) -> bool:
        before = len(self._records)
        self._records = [r for r in self._records if r.get("doc_id") != doc_id]
        if len(self._records) == before:
            return False
        self._save()
        return True
