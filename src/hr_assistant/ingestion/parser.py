"""Extract raw text from PDF (PyMuPDF), DOCX (python-docx) and TXT files."""
from __future__ import annotations

from pathlib import Path


def parse_pdf(path: Path) -> str:
    """Extract text from a PDF file page by page, keeping line breaks."""
    import pymupdf  # PyMuPDF

    with pymupdf.open(path) as doc:
        return "\n".join(page.get_text("text") for page in doc)


def parse_docx(path: Path) -> str:
    """Extract paragraph and table-cell text from a DOCX file."""
    import docx

    document = docx.Document(str(path))
    lines = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            lines.extend(cell.text for cell in row.cells)
    return "\n".join(lines)


def parse_txt(path: Path) -> str:
    """Read a plain-text file."""
    return path.read_text(encoding="utf-8", errors="replace")


def extract_text(path: str | Path) -> str:
    """Extract text from a CV, dispatching on file extension."""
    path = Path(path)
    parsers = {".pdf": parse_pdf, ".docx": parse_docx, ".txt": parse_txt}
    try:
        return parsers[path.suffix.lower()](path)
    except KeyError:
        raise ValueError(f"Unsupported file type: {path.suffix}") from None
