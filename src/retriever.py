import config
from src.embeddings import create_embeddings

def retrieve_documents(question, index, chunks, top_k=config.TOP_K, embed=create_embeddings):
    scores, ids = index.search(embed([question]), min(top_k, len(chunks)))
    return [{**chunks[i], "similarity": float(s)} for s, i in zip(scores[0], ids[0]) if i >= 0]
