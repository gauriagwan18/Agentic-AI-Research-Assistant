import streamlit as st
from modules.pdf_processor import extract_pdf_pages, split_pages
from modules.vector_store import build_vector_store, retrieve
from modules.agents import run_agent
from modules.config import get_settings

st.set_page_config(page_title="Agentic AI Research Assistant", page_icon="🤖", layout="wide")
settings = get_settings()
st.title("🤖 Agentic AI Research & Document Assistant")
st.caption("Upload PDFs, ask grounded questions, summarize, compare, and generate study material.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Gemini API key", value=settings["api_key"], type="password")
    model_name = st.text_input("Gemini model", value=settings["model"])
    st.caption("Alternatively, set GEMINI_API_KEY in your .env file.")

for key, default in [("chunks", []), ("index", None), ("messages", []), ("doc_names", [])]:
    if key not in st.session_state:
        st.session_state[key] = default

st.subheader("1. Upload documents")
uploads = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)
if st.button("Process PDFs", type="primary", disabled=not uploads):
    pages, names = [], []
    progress = st.progress(0)
    for i, uploaded in enumerate(uploads):
        try:
            pages.extend(extract_pdf_pages(uploaded.getvalue(), uploaded.name))
            names.append(uploaded.name)
        except Exception as exc:
            st.error(f"{uploaded.name}: {exc}")
        progress.progress((i + 1) / len(uploads))
    chunks = split_pages(pages)
    if not chunks:
        st.error("No selectable text found in these PDFs. Scanned PDFs need OCR.")
    else:
        with st.spinner("Creating embeddings and FAISS index..."):
            index = build_vector_store(chunks)
        st.session_state.chunks, st.session_state.index = chunks, index
        st.session_state.doc_names, st.session_state.messages = names, []
        st.success(f"Indexed {len(chunks)} passages from {len(names)} PDF(s).")

if st.session_state.doc_names:
    st.info("Loaded: " + ", ".join(st.session_state.doc_names))

st.divider()
st.subheader("2. Ask your documents")
if st.session_state.index is None:
    st.info("Process at least one PDF to begin.")
else:
    task = st.selectbox("Task", ["Ask a question", "Summarize documents", "Compare documents", "Generate a quiz", "Research assistant"])
    question = st.text_area("Your question or instruction", height=90, placeholder="What are the key findings?")
    top_k = st.slider("Retrieved passages", 2, 10, 5)
    if st.button("Run assistant", type="primary", disabled=not question.strip()):
        with st.spinner("Retrieving context and generating response..."):
            passages = retrieve(question, st.session_state.chunks, st.session_state.index, top_k)
            result = run_agent(task, question, passages, api_key, model_name, st.session_state.messages[-6:])
        st.session_state.messages.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]}
        ])
        st.markdown("### Answer")
        st.markdown(result["answer"])
        st.markdown("### Retrieved source references")
        for src in result["sources"]:
            st.write(f"• {src['source']} — page {src['page']}")
        with st.expander("Inspect retrieved passages"):
            for item in passages:
                st.markdown(f"**{item['source']} — page {item['page']}**")
                st.write(item["text"])
                st.divider()

if st.session_state.messages:
    with st.expander("Conversation history"):
        for item in st.session_state.messages:
            st.markdown(f"**{item['role'].title()}:** {item['content']}")
        if st.button("Clear conversation"):
            st.session_state.messages = []
            st.rerun()

st.caption("Portfolio MVP. Verify important answers against the original documents.")
