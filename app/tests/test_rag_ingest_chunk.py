from pathlib import Path
from app.rag.loader import load_document
from app.rag.chunker import chunk_pages, compute_overlap_tokens, count_tokens


def _make_sample_pdf(path: Path, pages_text: list[str]) -> None:
    """Write a minimal valid multi-page PDF with Helvetica text for testing pypdf."""
    objects: list[bytes] = []
    # Object 1: Catalog, Object 2: Pages (placeholder, updated once kids are known)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(b"")  # placeholder for /Pages
    # Object 3: Font
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_obj_ids: list[int] = []
    for text in pages_text:
        content_id = len(objects) + 1
        page_id = content_id + 1
        lines = []
        y = 750
        for line in text.splitlines():
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            lines.append(f"BT /F1 11 Tf 50 {y} Td ({escaped}) Tj ET")
            y -= 16
        stream = "\n".join(lines).encode("latin-1", errors="replace")
        content_obj = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_obj = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects.append(content_obj)
        objects.append(page_obj)
        page_obj_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_ids)} >>".encode("ascii")

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(out))


def test_compute_overlap_tokens():
    assert compute_overlap_tokens(1000) == 120
    assert compute_overlap_tokens(1000, 0.15) == 150
    assert compute_overlap_tokens(1000, 0.9) == 500
    assert compute_overlap_tokens(1000, -0.2) == 0


def test_load_and_chunk_sample_pdf(tmp_path: Path):
    pdf_path = tmp_path / "interview_rubric.pdf"
    page1 = (
        "# System Design Rubric\n"
        "Candidates should clarify requirements, estimate scale, and identify bottlenecks.\n"
        + " ".join(["Scalability and caching reduce database load."] * 18)
    )
    page2 = (
        "# Coding Standards\n"
        "Write clean, modular functions with clear variable names and edge-case checks.\n"
        + " ".join(["Always validate inputs and analyze time complexity."] * 18)
    )
    _make_sample_pdf(pdf_path, [page1, page2])

    pages = load_document(pdf_path, title="Interview Rubric")
    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2

    # Use smaller chunk_size=120 here so our 2-page sample produces multiple chunks to inspect
    chunks = chunk_pages(pages, chunk_size=120, overlap_pct=0.15)
    assert len(chunks) >= 2

    print("\n--- SAMPLE PDF CHUNKS ---")
    for c in chunks:
        print(
            f"[pos={c.position} page={c.page} section={c.section!r} "
            f"tokens={count_tokens(c.text)} source={c.source}]\n{c.text[:140]}...\n"
        )

    assert chunks[0].source == "interview_rubric.pdf"
    assert chunks[0].title == "Interview Rubric"
    assert chunks[0].position == 0
    assert chunks[0].page == 1
    assert all(c.position == i for i, c in enumerate(chunks))
