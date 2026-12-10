import os
import re
from dataclasses import dataclass
import tiktoken
from app.rag.loader import PageText

# Why: cl100k_base gives consistent subword token counts without needing an API call.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")
_HEADING_RE = re.compile(r"^(#{1,6}\s+.+|[A-Z][A-Za-z0-9\s,&/-]{2,60}:)$")


@dataclass
class Chunk:
    """A single text chunk with metadata for retrieval and citations."""
    text: str
    source: str
    title: str
    section: str
    page: int
    position: int


def count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))


def compute_overlap_tokens(chunk_size: int, overlap_pct: float | None = None) -> int:
    """Return how many tokens adjacent chunks should overlap, clamped to [0%, 50%]."""
    raw_pct = float(os.getenv("RAG_CHUNK_OVERLAP_PCT", "0.12")) if overlap_pct is None else float(overlap_pct)
    # Why: Clamping to [0.0, 0.5] prevents infinite/redundant chunk loops when misconfigured.
    clamped_pct = max(0.0, min(0.5, raw_pct))
    return max(0, int(round(chunk_size * clamped_pct)))


def _split_blocks(text: str) -> list[tuple[str | None, str]]:
    """Split page text on headings and blank-line paragraphs."""
    blocks: list[tuple[str | None, str]] = []
    current_section: str | None = None
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        first_line = para.splitlines()[0].strip()
        if _HEADING_RE.match(first_line):
            current_section = first_line.lstrip("#").strip().rstrip(":")
        blocks.append((current_section, para))
    return blocks


def chunk_pages(
    pages: list[PageText],
    chunk_size: int | None = None,
    overlap_pct: float | None = None,
) -> list[Chunk]:
    """Split PageText items into overlapping, heading-aware Chunks."""
    # Why: Env-configurable defaults let us tune chunking without code edits.
    max_tokens = chunk_size or int(os.getenv("RAG_CHUNK_SIZE", "1000"))
    overlap_tokens = compute_overlap_tokens(max_tokens, overlap_pct)

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_tokens = 0
    active_section = "General"
    active_page = pages[0].page_number if pages else 1

    def flush() -> None:
        if not buf:
            return
        chunks.append(
            Chunk(
                text="\n\n".join(buf),
                source=pages[0].source,
                title=pages[0].title,
                section=active_section,
                page=active_page,
                position=len(chunks),
            )
        )

    for page in pages:
        for section, para in _split_blocks(page.text):
            p_tokens = count_tokens(para)
            if buf and buf_tokens + p_tokens > max_tokens:
                flush()
                # Why: Carry trailing paragraphs up to overlap_tokens to preserve boundary context.
                overlap_buf: list[str] = []
                overlap_sum = 0
                for prev in reversed(buf):
                    t = count_tokens(prev)
                    if overlap_sum + t > overlap_tokens:
                        break
                    overlap_buf.insert(0, prev)
                    overlap_sum += t
                buf = overlap_buf
                buf_tokens = overlap_sum
            if not buf:
                active_page = page.page_number
            # Why: Update active_section after flushing the previous chunk so the new heading doesn't label the old chunk.
            if section:
                active_section = section
            buf.append(para)
            buf_tokens += p_tokens

    flush()
    return chunks
