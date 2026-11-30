import faiss
from sentence_transformers import SentenceTransformer
from modules.config import get_settings

_model = None

def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(get_settings()["embedding_model"])
    return _model

def build_vector_store(chunks: list[dict]):
    if not chunks:
        raise ValueError("No text chunks to index.")
    vectors = get_embedding_model().encode(
        [c["text"] for c in chunks], convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def retrieve(query: str, chunks: list[dict], index, top_k: int = 5):
    if index is None or not chunks:
        return []
    vector = get_embedding_model().encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, ids = index.search(vector, min(top_k, len(chunks)))
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx >= 0:
            item = dict(chunks[int(idx)])
            item["score"] = float(score)
            results.append(item)
    return results
