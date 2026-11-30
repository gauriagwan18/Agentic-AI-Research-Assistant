from io import BytesIO
from pypdf import PdfReader

def extract_pdf_pages(pdf_bytes: bytes, filename: str) -> list[dict]:
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"source": filename, "page": number, "text": text})
    return pages

def split_pages(pages: list[dict], chunk_size: int = 900, overlap: int = 150) -> list[dict]:
    chunks = []
    for page in pages:
        text, start = page["text"], 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            part = text[start:end].strip()
            if part:
                chunks.append({"source": page["source"], "page": page["page"], "text": part})
            if end == len(text):
                break
            start = end - overlap
    return chunks
