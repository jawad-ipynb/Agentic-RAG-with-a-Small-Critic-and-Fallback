import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.pipeline import Pipeline, make_pipeline, make_union
import config
from src.critic import OverlapFeatures, TextJoiner

def read(split):
    df = pd.read_csv(f"data/processed/{split}.csv").fillna("")
    return df[["question", "evidence", "answer"]].to_dict("records"), df.label

def build_model():
    text = make_pipeline(TextJoiner(), TfidfVectorizer(max_features=20000, ngram_range=(1, 2)))
    return Pipeline([("features", make_union(text, OverlapFeatures())),
                     ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))])

def main():
    model = build_model().fit(*read("train"))
    X, y = read("validation")
    probs = model.predict_proba(X)[:, 1]
    # F0.5 penalises accepting unsupported answers more than rejecting good ones
    best = max(np.arange(0.30, 0.91, 0.01),
               key=lambda t: fbeta_score(y, probs >= t, beta=0.5, zero_division=0))
    joblib.dump(model, config.CRITIC_MODEL_PATH)
    with open(config.THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": round(float(best), 2)}, f)
    print("Saved. Threshold:", round(float(best), 2))

if __name__ == "__main__":
    main()
