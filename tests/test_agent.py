import pytest
from src.agent import run_agent

@pytest.mark.parametrize("scores,accepted,retries", [
    ([0.9], True, 0), ([0.1, 0.9], True, 1), ([0.1, 0.1], False, 1)])
def test_decisions(scores, accepted, retries):
    it = iter(scores)
    r = run_agent("q", None, [], retrieve=lambda *a: [{"text": "t"}],
                  generate=lambda *a: "ans", score_fn=lambda *a: next(it),
                  rewrite=lambda *a: "q2", threshold=0.7)
    assert (r["accepted"], r["retries"]) == (accepted, retries)
