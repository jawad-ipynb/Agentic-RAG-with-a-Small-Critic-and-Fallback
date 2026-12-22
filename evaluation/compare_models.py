from functools import partial
import matplotlib.pyplot as plt
import pandas as pd
from evaluation.evaluate_rag import evaluate, load_squad, qwen_only
from src.agent import run_agent

SYSTEMS = {
    "qwen_only": qwen_only,
    "basic_rag": partial(run_agent, use_critic=False, max_retries=0),
    "rag_critic": partial(run_agent, max_retries=0),
    "full_agent": run_agent,
}

def main():
    data = load_squad()
    table = pd.DataFrame({n: evaluate(s, *data, n) for n, s in SYSTEMS.items()}).T
    table.to_csv("results/metrics/comparison.csv")
    print(table)
    table[["correct", "false_answer", "fallback"]].plot.bar(rot=0, ylim=(0, 1))
    plt.tight_layout(); plt.savefig("results/graphs/accuracy_comparison.png")

if __name__ == "__main__":
    main()
