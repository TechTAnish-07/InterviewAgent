import os
from litellm import aembedding

DEFAULT_EMBEDDING_MODEL = "gemini/text-embedding-004"


def _resolve_embedding_config(
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str | None]:
    # Why: Env-configurable model lets us swap Gemini/OpenAI embedders without code changes.
    resolved_model = (model or os.getenv("RAG_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
    resolved_key = (
        api_key
        or os.getenv("GEMINI_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    return resolved_model, resolved_key


async def embed_texts(
    texts: list[str],
    api_key: str | None = None,
    model: str | None = None,
) -> list[list[float]]:
    """Convert a batch of text strings into embedding vectors via LiteLLM."""
    if not texts:
        return []

    resolved_model, resolved_key = _resolve_embedding_config(api_key=api_key, model=model)
    if not resolved_key:
        raise ValueError("Missing API key for embeddings (set GEMINI_API_KEY/OPENAI_API_KEY or pass api_key).")

    # Why: Batching all chunks in one API call avoids N separate HTTP round-trips during ingest.
    response = await aembedding(
        model=resolved_model,
        input=texts,
        api_key=resolved_key,
    )

    vectors: list[list[float]] = []
    for item in response.data:
        # Why: LiteLLM may return dict items or Embedding objects depending on provider/version.
        vec = item["embedding"] if isinstance(item, dict) else item.embedding
        vectors.append([float(x) for x in vec])
    return vectors


async def embed_query(
    query: str,
    api_key: str | None = None,
    model: str | None = None,
) -> list[float]:
    """Embed a single search query into the same vector space as stored chunks."""
    vectors = await embed_texts([query], api_key=api_key, model=model)
    return vectors[0]
