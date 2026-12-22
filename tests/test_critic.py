from src.critic import prepare_critic_input
from training.train_critic import build_model

def test_scores_are_probabilities():
    X = [prepare_critic_input("when", "built 1998", a) for a in ("1998", "1985")] * 3
    p = build_model().fit(X, [1, 0] * 3).predict_proba(X)[:, 1]
    assert p[0] > p[1] and ((p >= 0) & (p <= 1)).all()
