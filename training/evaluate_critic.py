import json
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from src.critic import get_threshold, load_critic
from training.train_critic import read

def main():
    X, y = read("test")
    pred = load_critic().predict_proba(X)[:, 1] >= get_threshold()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    m = dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f,
             majority_baseline=max(y.mean(), 1 - y.mean()), confusion_matrix=cm.tolist())
    print(m)
    with open("results/metrics/critic_metrics.json", "w") as out:
        json.dump(m, out, indent=2)
    ConfusionMatrixDisplay(cm, display_labels=["Unsupported", "Supported"]).plot()
    plt.savefig("results/graphs/confusion_matrix.png"); plt.close()
    plt.bar(["Accuracy", "Precision", "Recall", "F1"], [m["accuracy"], p, r, f]); plt.ylim(0, 1)
    plt.savefig("results/graphs/precision_recall_f1.png"); plt.close()

if __name__ == "__main__":
    main()
