from functools import lru_cache
import config

@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBEDDING_MODEL)

def create_embeddings(texts):
    return _model().encode(list(texts), normalize_embeddings=True).astype("float32")
