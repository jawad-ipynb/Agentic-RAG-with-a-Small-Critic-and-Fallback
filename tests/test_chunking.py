import re
from src.chunking import chunk_text

def tok(text, **_):
    return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

def test_overlap():
    assert chunk_text("a b c d e", 3, 1, tok) == ["a b c", "c d e"]

def test_empty():
    assert chunk_text("", 3, 1, tok) == []
