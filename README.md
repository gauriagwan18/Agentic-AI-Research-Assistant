# Agentic AI Research & Document Assistant

A Streamlit portfolio MVP for asking questions about uploaded PDFs. It combines PDF text extraction, chunking, Sentence Transformers embeddings, FAISS similarity search, Gemini response generation, and a LangGraph workflow.

## Features
- Multiple selectable-text PDF uploads
- Page-aware text extraction and overlapping chunks
- Sentence Transformers embeddings
- FAISS dense-vector retrieval
- Gemini-powered document Q&A, summarization, comparison, quiz generation, and research briefs
- LangGraph workflow foundation
- Source filename and page references
- Session-based chat history

## Architecture
1. `pypdf` extracts text page-by-page.
2. Text is split into overlapping chunks while retaining page metadata.
3. Sentence Transformers embeds each chunk.
4. FAISS retrieves relevant chunks using normalized vectors and inner-product similarity.
5. Gemini generates a response from retrieved context.
6. LangGraph executes the document-assistant workflow.

**Important scope note:** This initial version has a single LangGraph document-agent node. It is an agent workflow foundation, not a fully autonomous multi-agent collaboration system. Specialized agents and routing can be added as future work.

## Requirements
- Python 3.10+ (3.11 recommended)
- Gemini API key
- Internet access for package and embedding-model downloads

Scanned/image-only PDFs are not supported yet; OCR is a future enhancement.

## Setup — Windows PowerShell
```powershell
python -m venv venv
.env\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Add your Gemini API key to `.env`, then run:
```powershell
streamlit run app.py
```

## Setup — macOS/Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```
Add your Gemini API key to `.env`, then:
```bash
streamlit run app.py
```

## GitHub upload
Create an empty GitHub repository, then:
```bash
git init
git add .
git commit -m "Initial commit: AI document assistant"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Agentic-AI-Research-Assistant.git
git push -u origin main
```
Replace `YOUR-USERNAME` with your GitHub username. Never commit `.env` or expose your API key.

## Limitations / next steps
- PDFs and the vector index live only in the current Streamlit session.
- Only selectable PDF text is processed; scanned PDFs require OCR.
- The application uses basic dense retrieval; hybrid search and reranking are future enhancements.
- Generated answers can be wrong. Verify important claims against the original PDF.
- Add tests, persistence, authentication, deployment configuration, and specialized agent routing before production use.
