import random
import pandas as pd
from datasets import load_dataset
from src.agent import run_agent
from src.embeddings import create_embeddings
from src.generator import NOT_FOUND, ask_llm
from src.vector_store import create_index

def load_squad(n=50):
    """Half answerable, half unanswerable; all passages share one FAISS index."""
    ds = list(load_dataset("rajpurkar/squad_v2", split="validation"))
    random.seed(42); random.shuffle(ds)
    yes = [x for x in ds if x["answers"]["text"]][:n // 2]
    no = [x for x in ds if not x["answers"]["text"]][:n // 2]
    texts = list(dict.fromkeys(x["context"] for x in yes + no))
    chunks = [dict(text=t, source="squad", page=None) for t in texts]
    return yes + no, create_index(create_embeddings(texts)), chunks

def qwen_only(question, *_):
    answer = ask_llm(f"Answer briefly. If you do not know, reply {NOT_FOUND}.", question)
    return dict(answer=answer, accepted=NOT_FOUND not in answer, retries=0, seconds=None)

def evaluate(system, data, index, chunks, name):
    rows = []
    for x in data:
        r = system(x["question"], index, chunks)
        gold, answered = x["answers"]["text"], r["accepted"]
        correct = (answered and any(g.lower() in r["answer"].lower() for g in gold)) if gold else not answered
        rows.append(dict(question=x["question"], answer=r["answer"], answerable=bool(gold),
                         correct=correct, fallback=not answered, retried=r["retries"] > 0,
                         false_answer=answered and not gold, seconds=r["seconds"], faithful_manual=""))
    df = pd.DataFrame(rows)
    df.to_csv(f"results/metrics/{name}.csv", index=False)
    return df[["correct", "fallback", "retried", "false_answer", "seconds"]].astype(float).mean().to_dict()

if __name__ == "__main__":
    print(evaluate(run_agent, *load_squad(), "full_agent"))
