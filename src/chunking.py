from functools import lru_cache
import config

@lru_cache
def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.EMBEDDING_MODEL)

def chunk_text(text, chunk_size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP, tokenizer=None):
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    tok = tokenizer or _tokenizer()
    spans = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    chunks = []
    for start in range(0, len(spans), chunk_size - overlap):
        window = spans[start:start + chunk_size]
        chunks.append(text[window[0][0]:window[-1][1]])
        if start + chunk_size >= len(spans):
            break
    return chunks
