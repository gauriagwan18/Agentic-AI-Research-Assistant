from typing import TypedDict
from langgraph.graph import StateGraph, END
from google import genai

class AgentState(TypedDict, total=False):
    task: str
    question: str
    context: str
    history: str
    answer: str
    api_key: str
    model_name: str

def document_agent(state: AgentState):
    if not state.get("api_key"):
        raise ValueError("Gemini API key is missing. Enter it in the sidebar or add it to .env.")
    client = genai.Client(api_key=state["api_key"])
    prompt = f"""
You are a careful document assistant. Use the supplied passages as primary evidence.
If the passages do not contain the answer, say so. Do not invent facts or citations.
For quizzes, provide four options and mark the correct answer.
For comparisons, distinguish findings by source document.
Recent conversation:
{state.get('history', '(none)')}

Task: {state['task']}
User instruction: {state['question']}
Retrieved passages:
{state.get('context', '(none)')}

Give a clear, structured answer. Refer to source filenames and page numbers when relevant.
"""
    response = client.models.generate_content(
        model=state.get("model_name", "gemini-2.5-flash"), contents=prompt
    )
    return {"answer": response.text or "The model returned an empty response."}

def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("document_agent", document_agent)
    graph.set_entry_point("document_agent")
    graph.add_edge("document_agent", END)
    return graph.compile()

_graph = None

def run_agent(task, question, passages, api_key, model_name, history=None):
    global _graph
    if _graph is None:
        _graph = build_agent_graph()
    context = "\n\n".join(
        f"[Source: {p['source']}, page {p['page']}]\n{p['text']}" for p in passages
    )
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in (history or []))
    state = _graph.invoke({
        "task": task, "question": question, "context": context,
        "history": history_text, "api_key": api_key, "model_name": model_name
    })
    sources, seen = [], set()
    for p in passages:
        key = (p["source"], p["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": p["source"], "page": p["page"]})
    return {"answer": state["answer"], "sources": sources}
