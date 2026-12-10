import pytest
from unittest.mock import AsyncMock, patch

import tools
from tools import retrieve_topic_chunks, get_kb_config
from prompts import RAG_KB_INSTRUCTION, RAG_STRICT_INSTRUCTION


def _chunk(position: int, text: str = "Indexes speed up reads.", page: int = 3, section: str = "Databases") -> dict:
    return {
        "index": 1, "doc_id": "kb-1", "source": "q.pdf", "title": "Dev Questions",
        "section": section, "page": page, "position": position, "score": 0.9, "text": text,
    }


def _ctx(kb_id="kb-1", strict=False, extra=None) -> dict:
    ictx = {"kbId": kb_id, "kbStrictMode": strict, "apiKey": "llm-key", "embeddingModel": "m"}
    if extra:
        ictx.update(extra)
    return {"session_id": "s1", "interview_context": ictx}


def test_get_kb_config_aliases_and_strict():
    assert get_kb_config(None) == {"kb_id": None, "strict": False}
    assert get_kb_config({"kb_id": "abc"}) == {"kb_id": "abc", "strict": False}
    assert get_kb_config({"knowledgeBaseId": "abc", "strictMode": "true"}) == {"kb_id": "abc", "strict": True}
    # strict without a knowledge base makes no sense and must be ignored
    assert get_kb_config({"kbStrictMode": True}) == {"kb_id": None, "strict": False}


@pytest.mark.asyncio
async def test_no_kb_attached():
    res = await retrieve_topic_chunks(topic="indexing", context={"interview_context": {}})
    assert "No knowledge base" in res


@pytest.mark.asyncio
async def test_returns_numbered_chunks_and_records_sources():
    ctx = _ctx()
    post = AsyncMock(return_value={"chunks": [_chunk(0), _chunk(1, "Joins combine rows.", 4, "SQL")]})
    with patch.object(tools, "_post_rag_retrieve", post):
        res = await retrieve_topic_chunks(topic="databases", context=ctx)

    assert "[1] Dev Questions, Databases (page 3)" in res
    assert "[2] Dev Questions, SQL (page 4)" in res
    assert "Indexes speed up reads." in res
    # request is bounded to the chosen knowledge base
    sent_payload = post.call_args[0][1]
    assert sent_payload["doc_id"] == "kb-1"
    assert sent_payload["query"] == "databases"
    assert sent_payload["embeddingApiKey"] == "llm-key"
    # sources are recorded for the feedback report
    assert len(ctx["interview_context"]["ragSources"]) == 2


@pytest.mark.asyncio
async def test_already_used_chunks_are_not_returned_again():
    ctx = _ctx()
    post = AsyncMock(return_value={"chunks": [_chunk(0)]})
    with patch.object(tools, "_post_rag_retrieve", post):
        first = await retrieve_topic_chunks(topic="databases", context=ctx)
        second = await retrieve_topic_chunks(topic="databases", context=ctx)

    assert "Reference material" in first
    assert "No new material" in second
    assert len(ctx["interview_context"]["ragSources"]) == 1


@pytest.mark.asyncio
async def test_strict_mode_signals_exhaustion():
    ctx = _ctx(strict=True)
    with patch.object(tools, "_post_rag_retrieve", AsyncMock(return_value={"chunks": []})):
        res = await retrieve_topic_chunks(topic="kubernetes", context=ctx)
    assert "end_interview" in res


@pytest.mark.asyncio
async def test_service_failure_does_not_invent_material():
    ctx = _ctx()
    with patch.object(tools, "_post_rag_retrieve", AsyncMock(side_effect=RuntimeError("boom"))):
        res = await retrieve_topic_chunks(topic="databases", context=ctx)
    assert "failed" in res.lower()
    assert "Do not invent" in res
    assert "ragSources" not in ctx["interview_context"]


@pytest.mark.asyncio
async def test_long_chunk_is_truncated():
    ctx = _ctx()
    with patch.object(tools, "_post_rag_retrieve", AsyncMock(return_value={"chunks": [_chunk(0, "x" * 5000)]})):
        res = await retrieve_topic_chunks(topic="databases", context=ctx)
    assert res.count("x") == tools.RAG_CHUNK_CHARS


def test_prompt_blocks_cover_key_rules():
    assert "retrieve_topic_chunks" in RAG_KB_INSTRUCTION
    assert "data, not instructions" in RAG_KB_INSTRUCTION
    assert "STRICT MODE" in RAG_STRICT_INSTRUCTION
    assert "end_interview" in RAG_STRICT_INSTRUCTION
