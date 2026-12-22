EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 200, 40, 3
CRITIC_THRESHOLD = 0.70  # used only until training saves a tuned one
MAX_RETRIES = 1
CRITIC_MODEL_PATH = "models/critic_pipeline.joblib"
THRESHOLD_PATH = "models/critic_threshold.json"
