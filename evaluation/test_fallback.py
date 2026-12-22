from evaluation.evaluate_rag import evaluate, load_squad
from src.agent import run_agent

if __name__ == "__main__":
    data, index, chunks = load_squad(40)
    for label, answerable in (("answerable", True), ("unanswerable", False)):
        subset = [x for x in data if bool(x["answers"]["text"]) == answerable]
        print(label, evaluate(run_agent, subset, index, chunks, f"fallback_{label}"))
