import numpy as np
from src.retriever import retrieve_documents
from src.vector_store import create_index

def test_nearest_first():
    index = create_index(np.eye(2, dtype="float32"))
    embed = lambda _: np.array([[0, 1]], dtype="float32")
    docs = retrieve_documents("q", index, [{"text": "a"}, {"text": "b"}], 1, embed)
    assert docs[0]["text"] == "b"
