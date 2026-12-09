from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader


@dataclass
class PageText:
    """Represents extracted text from a single page or text document."""
    page_number: int
    text: str
    source: str
    title: str


def load_document(file_path: str | Path, title: str | None = None) -> list[PageText]:
    """
    Extract text from a PDF or plain-text/markdown file while preserving page numbers.
    Returns one PageText per non-empty page (page_number=1 for plain text files).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    doc_title = title or path.stem
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages: list[PageText] = []
        # Why: 1-based page numbers match what humans see in PDF viewers for citations.
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = raw.strip()
            # Why: Skip blank/scanned-only pages so empty strings don't pollute chunks.
            if cleaned:
                pages.append(
                    PageText(
                        page_number=idx,
                        text=cleaned,
                        source=path.name,
                        title=doc_title,
                    )
                )
        return pages

    # Plain text / markdown fallback
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    return [PageText(page_number=1, text=content, source=path.name, title=doc_title)]
