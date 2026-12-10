from app.rag.chunker import chunk_pages
from app.rag.embedder import embed_texts
from app.rag.generator import generate_grounded_answer
from app.rag.loader import PageText, load_document
from app.rag.retriever import retrieve_and_rerank
from app.rag.store import LocalVectorStore


class RagService:
    """Orchestrates ingest -> chunk -> embed -> store -> retrieve -> rerank -> generate -> cite."""

    def __init__(self, store: LocalVectorStore | None = None):
        self.store = store or LocalVectorStore()

    async def ingest_text(
        self,
        doc_id: str,
        title: str,
        text: str,
        source: str = "inline",
        api_key: str | None = None,
        embedding_model: str | None = None,
    ) -> dict:
        pages = [PageText(page_number=1, text=text.strip(), source=source, title=title)]
        return await self._index_pages(
            doc_id=doc_id,
            title=title,
            pages=pages,
            api_key=api_key,
            embedding_model=embedding_model,
        )

    async def ingest_file(
        self,
        doc_id: str,
        file_path: str,
        title: str | None = None,
        api_key: str | None = None,
        embedding_model: str | None = None,
    ) -> dict:
        pages = load_document(file_path, title=title)
        doc_title = title or (pages[0].title if pages else doc_id)
        return await self._index_pages(
            doc_id=doc_id,
            title=doc_title,
            pages=pages,
            api_key=api_key,
            embedding_model=embedding_model,
        )

    async def _index_pages(
        self,
        doc_id: str,
        title: str,
        pages: list[PageText],
        api_key: str | None = None,
        embedding_model: str | None = None,
    ) -> dict:
        chunks = chunk_pages(pages)
        if not chunks:
            return {"doc_id": doc_id, "title": title, "chunks_indexed": 0}
        vectors = await embed_texts([c.text for c in chunks], api_key=api_key, model=embedding_model)
        count = self.store.add_document(doc_id, chunks, vectors)
        return {"doc_id": doc_id, "title": title, "chunks_indexed": count}

    async def query(
        self,
        question: str,
        top_k: int = 5,
        min_score: float = 0.25,
        api_key: str | None = None,
        embedding_api_key: str | None = None,
        embedding_model: str | None = None,
        model: str | None = None,
    ) -> dict:
        ret = await retrieve_and_rerank(
            query=question,
            store=self.store,
            top_n=top_k,
            api_key=embedding_api_key or api_key,
            embedding_model=embedding_model,
        )
        gen = await generate_grounded_answer(
            question=question,
            hits=ret["after_rerank"],
            min_score=min_score,
            api_key=api_key,
            model=model,
        )
        timings = {
            "retrieve_ms": ret["timings_ms"]["retrieve"],
            "rerank_ms": ret["timings_ms"]["rerank"],
            "llm_ms": gen["llm_ms"],
            "total_ms": round(ret["timings_ms"]["retrieve"] + ret["timings_ms"]["rerank"] + gen["llm_ms"], 2),
        }
        return {
            "answer": gen["answer"],
            "citations": gen["citations"],
            "timings": timings,
            "usage": gen["usage"],
        }

    async def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
        doc_id: str | None = None,
        api_key: str | None = None,
        embedding_model: str | None = None,
    ) -> dict:
        """Retrieve + rerank only (no LLM call). Used by the voice interviewer, where speed matters
        and the agent's own LLM turns the returned chunks into a question or an evaluation."""
        ret = await retrieve_and_rerank(
            query=query,
            store=self.store,
            top_n=top_k,
            api_key=api_key,
            embedding_model=embedding_model,
            doc_id=doc_id,
        )
        chunks = []
        for hit in ret["after_rerank"]:
            score = float(hit.get("rerank_score", hit.get("vector_score", 0.0)))
            if score < min_score:
                continue
            chunks.append({
                "index": len(chunks) + 1,
                "doc_id": hit["doc_id"],
                "source": hit["source"],
                "title": hit["title"],
                "section": hit["section"],
                "page": hit["page"],
                "position": hit.get("position", 0),
                "score": round(score, 4),
                "text": hit["text"],
            })
        return {
            "chunks": chunks,
            "timings": {
                "retrieve_ms": ret["timings_ms"]["retrieve"],
                "rerank_ms": ret["timings_ms"]["rerank"],
            },
        }

    def list_documents(self) -> list[dict]:
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        return self.store.delete_document(doc_id)
