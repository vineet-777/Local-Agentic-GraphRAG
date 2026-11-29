"""Deterministic pure-Python PDF 1.4 and DOCX builder for benchmark corpora."""

from __future__ import annotations

import textwrap
import unicodedata
from pathlib import Path

_UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2022": "*",
    "\u2192": "->",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u00b1": "+/-",
    "\u00d7": "x",
    "\u00b0": " deg",
    "\u03b1": "alpha",
    "\u03b2": "beta",
    "\u03b3": "gamma",
    "\u03b4": "delta",
    "\u03bc": "u",
    "\u00b5": "u",
    "\u03ba": "kappa",
    "\u03bb": "lambda",
    "\u2026": "...",
    "\u00a0": " ",
}


def sanitize_pdf_text(text: str) -> str:
    """Normalize text to ASCII/WinAnsi-safe characters for Type1 Helvetica PDF streams."""
    if not text:
        return ""
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    normalized = unicodedata.normalize("NFKD", text)
    return normalized.encode("ascii", "ignore").decode("ascii")


def _escape_pdf_literal(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_page_lines(text: str, max_chars: int = 86) -> list[str]:
    clean = sanitize_pdf_text(text)
    lines: list[str] = []
    for raw_line in clean.splitlines():
        stripped = raw_line.rstrip()
        if not stripped:
            lines.append("")
            continue
        wrapped = textwrap.wrap(
            stripped,
            width=max_chars,
            break_long_words=True,
            break_on_hyphens=False,
        )
        lines.extend(wrapped or [""])
    return lines


def _build_pdf_bytes(page_line_groups: list[list[str]], font_size: int = 10, leading: int = 14) -> bytes:
    """Build a compliant PDF 1.4 byte buffer from pre-wrapped per-page line lists."""
    if not page_line_groups:
        page_line_groups = [[]]

    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font (Helvetica)
    # Page objects start at obj 4: each page has (page_obj_id, content_obj_id)
    page_ids: list[int] = []
    next_id = 4
    for _ in page_line_groups:
        page_ids.append(next_id)
        next_id += 2

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>\nendobj\n".encode("ascii")
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for idx, lines in enumerate(page_line_groups):
        page_obj_id = page_ids[idx]
        content_obj_id = page_obj_id + 1

        if lines:
            stream_cmds = [
                "BT",
                f"/F1 {font_size} Tf",
                f"{leading} TL",
                "54 756 Td",
            ]
            for line_idx, line in enumerate(lines):
                escaped = _escape_pdf_literal(line)
                if line_idx == 0:
                    stream_cmds.append(f"({escaped}) Tj")
                else:
                    stream_cmds.append(f"T* ({escaped}) Tj")
            stream_cmds.append("ET")
            stream_bytes = ("\n".join(stream_cmds) + "\n").encode("ascii")
        else:
            stream_bytes = b""

        page_obj = (
            f"{page_obj_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_obj_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"endstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    body_parts = [header]
    offsets: list[int] = [0]  # object 0 free entry
    cursor = len(header)

    for obj_bytes in objects:
        offsets.append(cursor)
        body_parts.append(obj_bytes)
        cursor += len(obj_bytes)

    xref_offset = cursor
    xref_lines = [f"xref\n0 {len(offsets)}\n0000000000 65535 f \n"]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n")

    trailer = (
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    )
    body_parts.append("".join(xref_lines).encode("ascii"))
    body_parts.append(trailer.encode("ascii"))
    return b"".join(body_parts)


def build_pdf_from_documents(
    docs: list[dict],
    output_path: Path,
    max_chars_per_line: int = 86,
    lines_per_page: int = 46,
) -> list[dict]:
    """
    Render a list of {'doc_id': str, 'title': str, 'text': str} dicts into a searchable PDF.
    Each document starts on a new PDF page so (source, page) maps cleanly back to doc_id.

    Returns:
        List of page-mapping records: [{'doc_id', 'title', 'start_page', 'end_page'}].
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    page_groups: list[list[str]] = []
    mappings: list[dict] = []

    for doc in docs:
        doc_id = str(doc.get("doc_id", ""))
        title = str(doc.get("title", "")).strip()
        text = str(doc.get("text", "")).strip()

        parts = []
        if title:
            parts.append(f"Title: {title}")
        if doc_id:
            parts.append(f"Document ID: {doc_id}")
        if text:
            parts.append("")
            parts.append(text)
        full_block = "\n".join(parts)

        wrapped = _wrap_page_lines(full_block, max_chars=max_chars_per_line)
        if not wrapped:
            wrapped = [""]

        start_page = len(page_groups) + 1
        for i in range(0, len(wrapped), lines_per_page):
            page_groups.append(wrapped[i : i + lines_per_page])
        end_page = len(page_groups)

        mappings.append(
            {
                "doc_id": doc_id,
                "title": title,
                "source": output_path.name,
                "start_page": start_page,
                "end_page": end_page,
                "pages": list(range(start_page, end_page + 1)),
            }
        )

    pdf_bytes = _build_pdf_bytes(page_groups)
    output_path.write_bytes(pdf_bytes)
    return mappings


def build_pdf_from_text(text: str, output_path: Path, title: str = "") -> list[dict]:
    """Convenience wrapper to export a single text block into a searchable multi-page PDF."""
    return build_pdf_from_documents(
        [{"doc_id": output_path.stem, "title": title, "text": text}],
        output_path=output_path,
    )


def create_empty_pdf(output_path: Path) -> Path:
    """Create a valid 1-page PDF containing zero extractable text (scanned PDF edge-case fixture)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(_build_pdf_bytes([[]]))
    return output_path


def export_sections_to_docx(sections: list[tuple[str, str]], output_path: Path) -> Path:
    """Export (heading, body) sections into a searchable DOCX artifact."""
    from docx import Document as DocxDocument

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = DocxDocument()
    for heading, body in sections:
        if heading:
            doc.add_heading(heading, level=2)
        if body:
            doc.add_paragraph(body)
        doc.add_paragraph("")
    doc.save(str(output_path))
    return output_path
