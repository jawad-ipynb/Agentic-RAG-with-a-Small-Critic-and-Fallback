import json, re
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
import config

def prepare_critic_input(question, evidence, answer):
    return {"question": str(question), "evidence": str(evidence), "answer": str(answer)}

class TextJoiner(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return [f"{x['question']} {x['evidence']} {x['answer']}" for x in X]

class OverlapFeatures(BaseEstimator, TransformerMixin):
    """How much of the answer actually appears in the evidence."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        rows = []
        for x in X:
            a = set(re.findall(r"\w+", x["answer"].lower()))
            e = set(re.findall(r"\w+", x["evidence"].lower()))
            nums = {w for w in a if w.isdigit()}
            rows.append([len(a & e) / max(len(a), 1), len(nums - e),
                         float(x["answer"].lower().strip(" .") in x["evidence"].lower())])
        return np.array(rows)

@lru_cache
def load_critic():
    if not Path(config.CRITIC_MODEL_PATH).exists():
        raise FileNotFoundError("Train the critic first: python -m training.train_critic")
    return joblib.load(config.CRITIC_MODEL_PATH)

def get_threshold():
    p = Path(config.THRESHOLD_PATH)
    return json.loads(p.read_text())["threshold"] if p.exists() else config.CRITIC_THRESHOLD

def calculate_support_score(question, evidence, answer):
    row = prepare_critic_input(question, evidence, answer)
    return float(load_critic().predict_proba([row])[0, 1])

def accept_answer(score, threshold):
    return score >= threshold
