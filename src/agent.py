import time
import config
from src import critic, generator, query_rewriter, retriever
from src.fallback import generate_fallback

def run_agent(question, index, chunks, use_critic=True, max_retries=config.MAX_RETRIES,
              retrieve=retriever.retrieve_documents, generate=generator.generate_answer,
              score_fn=critic.calculate_support_score, rewrite=query_rewriter.rewrite_query,
              threshold=None):
    start, query = time.time(), question
    threshold = critic.get_threshold() if threshold is None else threshold
    for attempt in range(max_retries + 1):
        docs = retrieve(query, index, chunks)
        context = "\n\n".join(d["text"] for d in docs)
        answer = generate(question, context)  # always answer the ORIGINAL question
        found = generator.NOT_FOUND not in answer
        score = score_fn(question, context, answer) if use_critic and found else None
        if found and (not use_critic or score >= threshold):
            return dict(answer=answer, accepted=True, score=score, retries=attempt,
                        sources=docs, seconds=time.time() - start)
        if attempt < max_retries:
            query = rewrite(question, context)
    return dict(answer=generate_fallback(), accepted=False, score=score,
                retries=max_retries, sources=[], seconds=time.time() - start)
