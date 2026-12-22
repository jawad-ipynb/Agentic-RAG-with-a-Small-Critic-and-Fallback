from pathlib import Path
from src.chunking import chunk_text
from src.document_loader import load_document
from src.embeddings import create_embeddings
from src.preprocessing import clean_text
from src.vector_store import create_index

def build_index(path):
    chunks = []
    for page, raw in load_document(path):
        for text in chunk_text(clean_text(raw)):
            chunks.append(dict(chunk_id=len(chunks), text=text, page=page, source=Path(path).name))
    if not chunks:
        raise ValueError("No text found. Scanned PDFs need OCR first.")
    return create_index(create_embeddings([c["text"] for c in chunks])), chunks
