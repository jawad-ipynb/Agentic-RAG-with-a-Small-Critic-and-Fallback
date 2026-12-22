from src.generator import ask_llm

def rewrite_query(question, context):
    system = ("Rewrite the question to improve document retrieval. Keep its meaning, "
              "invent nothing, and return only the rewritten question.")
    return ask_llm(system, f"Context:\n{context}\n\nQuestion: {question}", 64) or question
