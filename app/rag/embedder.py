import os
from litellm import aembedding

DEFAULT_EMBEDDING_MODEL = "gemini/text-embedding-004"

SUPPORTED_EMBEDDING_MODELS: list[dict[str, str]] = [
    {"id": "gemini/text-embedding-004", "label": "Gemini text-embedding-004 (Google)", "provider": "Google"},
    {"id": "gemini/gemini-embedding-001", "label": "Gemini embedding-001 (Google)", "provider": "Google"},
    {"id": "text-embedding-3-small", "label": "text-embedding-3-small (OpenAI)", "provider": "OpenAI"},
    {"id": "text-embedding-3-large", "label": "text-embedding-3-large (OpenAI)", "provider": "OpenAI"},
    {"id": "cohere/embed-english-v3.0", "label": "embed-english-v3.0 (Cohere)", "provider": "Cohere"},
    {"id": "mistral/mistral-embed", "label": "mistral-embed (Mistral)", "provider": "Mistral"},
]
_SUPPORTED_IDS = {m["id"] for m in SUPPORTED_EMBEDDING_MODELS}


def _resolve_embedding_config(
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    resolved_model = (model or os.getenv("RAG_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
    if resolved_model not in _SUPPORTED_IDS:
        raise ValueError(
            f"Unsupported embedding model '{resolved_model}'. Choose one of: {sorted(_SUPPORTED_IDS)}"
        )

    # Why: Server does NOT provide an embedding API key; the caller must supply their own key.
    resolved_key = (api_key or "").strip()
    if not resolved_key:
        raise ValueError("Embedding API key is required. Please provide your own embedding API key.")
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
