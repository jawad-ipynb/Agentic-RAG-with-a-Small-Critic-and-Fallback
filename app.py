import gradio as gr
from src.agent import run_agent
from src.pipeline import build_index

def process_uploaded_file(path):
    if not path:
        return None, "Choose a file first."
    try:
        index, chunks = build_index(path)
    except Exception as e:
        return None, f"Error: {e}"
    return (index, chunks), f"Ready: {len(chunks)} chunks indexed."

def answer_question(question, state):
    if not state or not question.strip():
        return "Process a document and type a question.", "", ""
    try:
        r = run_agent(question, *state)
    except Exception as e:
        return f"Error: {e}", "", ""
    score = "n/a" if r["score"] is None else f"{r['score']:.2f}"
    status = (f"{'Accepted' if r['accepted'] else 'Fallback'} | critic score: {score} | "
              f"retries: {r['retries']} | {r['seconds']:.1f}s")
    sources = "\n\n".join(f"{d['source']}" + (f", page {d['page']}" if d["page"] else "")
                          + f": {d['text'][:300]}" for d in r["sources"])
    return r["answer"], status, sources

with gr.Blocks(title="Agentic RAG Assistant") as demo:
    gr.Markdown("# Agentic RAG Assistant")
    state = gr.State()
    file = gr.File(label="Document", file_types=[".pdf", ".docx", ".txt"], type="filepath")
    process, info = gr.Button("Process document"), gr.Markdown()
    question = gr.Textbox(label="Question")
    ask, clear = gr.Button("Ask", variant="primary"), gr.Button("Clear")
    answer = gr.Textbox(label="Answer")
    status = gr.Textbox(label="Status")
    sources = gr.Textbox(label="Retrieved passages", lines=6)
    file.change(lambda: (None, ""), None, [state, info])
    process.click(process_uploaded_file, file, [state, info])
    ask.click(answer_question, [question, state], [answer, status, sources])
    clear.click(lambda: (None, None, "", "", "", "", ""), None,
                [state, file, info, question, answer, status, sources])

if __name__ == "__main__":
    demo.launch()
