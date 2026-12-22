"""Minimal TF-IDF retriever over a local sample news corpus.

Deliberately not FAISS/Chroma + embeddings: that would require either an
embeddings API key or a heavy local model dependency just to run tests.
TF-IDF + cosine similarity is genuine retrieval, fully local, and
deterministic -- swap in a vector store here if you want embeddings-based
retrieval; the interface (retrieve(query, k)) would stay the same.
"""
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path(__file__).parent / "data" / "sample_news.json"


class NewsRetriever:
    def __init__(self, data_path: Path = DATA_PATH):
        with open(data_path, "r", encoding="utf-8") as f:
            self.documents = json.load(f)
        corpus = [f"{d['title']} {d['text']}" for d in self.documents]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(
        self, query: str, k: int = 3, min_score: float = 0.0
    ) -> list[dict]:
        """Return up to ``k`` documents ranked by cosine similarity to ``query``.

        Documents scoring 0 (no shared vocabulary) are never returned. Pass
        ``min_score`` to also drop weak matches below that similarity; the
        default of 0.0 keeps only the ``score > 0`` filter. The top ``k`` are
        chosen first and then filtered, so fewer than ``k`` results (or none)
        may come back.

        Raises:
            ValueError: if ``k`` is less than 1, or ``min_score`` is negative
                or NaN.
        """
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k!r}")
        if not min_score >= 0:  # also rejects NaN
            raise ValueError(f"min_score must be non-negative, got {min_score!r}")
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix)[0]
        ranked = sorted(
            zip(self.documents, scores), key=lambda pair: pair[1], reverse=True
        )
        return [
            {**doc, "score": float(score)}
            for doc, score in ranked[:k]
            if score > 0 and score >= min_score
        ]
