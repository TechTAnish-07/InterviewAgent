"""
Evaluate Mini RAG on eval/gold.json:
- Retrieval Hit@k & MRR
- Cited chunk contains expected answer
- Pass rate + Markdown summary table
"""
import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.rag.service import RagService
from app.rag.store import LocalVectorStore

EVAL_DIR = Path(__file__).parent


def compute_metrics(citations: list[dict], expected_answer: str) -> tuple[bool, float, bool]:
    """Return (hit_at_k, reciprocal_rank, cited_contains_answer)."""
    needle = expected_answer.lower()
    for rank, cit in enumerate(citations, start=1):
        if needle in cit.get("snippet", "").lower():
            return True, round(1.0 / rank, 4), True
    return False, 0.0, False


def _hash_vec(text: str, dims: int = 16) -> list[float]:
    """Deterministic bag-of-words hash vector for offline --mock evaluation."""
    vec = [0.0] * dims
    for word in text.lower().split():
        clean = word.strip(".,?!:;()[]")
        if len(clean) >= 3:
            vec[hash(clean) % dims] += 1.0
    return vec


async def run_evaluation(use_mock: bool = True) -> None:
    import os
    gold = json.loads((EVAL_DIR / "gold.json").read_text(encoding="utf-8"))
    sample_path = EVAL_DIR / "sample_doc.md"
    prev_chunk_size = os.environ.get("RAG_CHUNK_SIZE")

    with tempfile.TemporaryDirectory() as tmp:
        svc = RagService(store=LocalVectorStore(Path(tmp) / "eval_store.json"))

        if use_mock:
            # Why: Use smaller chunks on the compact 5-section sample doc so each section is its own chunk.
            os.environ["RAG_CHUNK_SIZE"] = "70"
            async def fake_embed_texts(texts, **_):
                return [_hash_vec(t) for t in texts]

            async def fake_embed_query(q, **_):
                return _hash_vec(q)

            async def fake_acompletion(messages, **_):
                # Echo the first citation's snippet fact for offline pipeline check
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="Grounded answer [1]."))],
                    usage=SimpleNamespace(prompt_tokens=90, completion_tokens=12, total_tokens=102),
                )

            with (
                patch("app.rag.service.embed_texts", side_effect=fake_embed_texts),
                patch("app.rag.retriever.embed_query", side_effect=fake_embed_query),
                patch("app.rag.generator.acompletion", side_effect=fake_acompletion),
            ):
                await svc.ingest_file("sample-arch", str(sample_path), title="LiveInterview Architecture")
                results = await _eval_loop(svc, gold)
        else:
            await svc.ingest_file("sample-arch", str(sample_path), title="LiveInterview Architecture")
            results = await _eval_loop(svc, gold)

    if prev_chunk_size is None:
        os.environ.pop("RAG_CHUNK_SIZE", None)
    else:
        os.environ["RAG_CHUNK_SIZE"] = prev_chunk_size

    _print_markdown_report(results)


async def _eval_loop(svc: RagService, gold: list[dict]) -> list[dict]:
    rows = []
    for item in gold:
        res = await svc.query(item["question"], top_k=5, min_score=0.1)
        hit, rr, cited_ok = compute_metrics(res["citations"], item["expected_answer"])
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "hit_at_k": hit,
            "rr": rr,
            "cited_contains_answer": cited_ok,
            "passed": hit and cited_ok,
        })
    return rows


def _print_markdown_report(rows: list[dict]) -> None:
    total = len(rows)
    hits = sum(1 for r in rows if r["hit_at_k"])
    mrr = sum(r["rr"] for r in rows) / total if total else 0.0
    passed = sum(1 for r in rows if r["passed"])

    print("| ID | Question | Hit@5 | RR | Cited Contains Answer | Pass |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['id']} | {r['question']} | {'Yes' if r['hit_at_k'] else 'No'} "
            f"| {r['rr']:.2f} | {'Yes' if r['cited_contains_answer'] else 'No'} "
            f"| {'PASS' if r['passed'] else 'FAIL'} |"
        )
    print()
    print(f"- **Hit@5:** {hits}/{total} ({hits / total * 100:.0f}%)")
    print(f"- **MRR:** {mrr:.2f}")
    print(f"- **Pass Rate:** {passed}/{total} ({passed / total * 100:.0f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use live embedding & LLM APIs")
    args = parser.parse_args()
    asyncio.run(run_evaluation(use_mock=not args.live))
