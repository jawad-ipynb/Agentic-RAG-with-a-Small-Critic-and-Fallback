# Agentic RAG with Small Critic and Fallback

## Run (Python 3.12, from the project folder)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m pytest
    python -m training.prepare_dataset
    python -m training.train_critic
    python -m training.evaluate_critic
    python app.py

Optional (slow without a GPU):

    python -m evaluation.compare_models
    python -m evaluation.test_fallback

First runs download the models and datasets.

## Notes for the report
- The critic uses TF-IDF plus three answer/evidence overlap features, because TF-IDF alone cannot
  reliably tell "1998" from "1985". Report this addition.
- Compare critic accuracy with `majority_baseline`; TechQA is small and the critic is weak evidence.
- The critic is trained on TechQA, so expect lower reliability on other subjects.
- SQuAD "correct" means the gold text appears in the answer (approximate).
  Fill `faithful_manual` in the result CSVs by hand to report faithfulness.
