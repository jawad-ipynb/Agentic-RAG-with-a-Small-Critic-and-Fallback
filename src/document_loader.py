from pathlib import Path
import fitz
from docx import Document

def load_pdf(path):
    with fitz.open(path) as pdf:
        return [(i + 1, page.get_text()) for i, page in enumerate(pdf)]

def load_docx(path):
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    parts += [" | ".join(c.text for c in r.cells) for t in doc.tables for r in t.rows]
    return [(None, "\n".join(parts))]

def load_txt(path):
    return [(None, Path(path).read_text(encoding="utf-8", errors="replace"))]

def load_document(path):
    loaders = {".pdf": load_pdf, ".docx": load_docx, ".txt": load_txt}
    ext = Path(path).suffix.lower()
    if ext not in loaders:
        raise ValueError("Upload a PDF, DOCX or TXT file.")
    return loaders[ext](path)
