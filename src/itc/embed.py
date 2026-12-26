"""Text embeddings: MiniLM when it is available locally, TF-IDF otherwise."""

from __future__ import annotations

import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import Normalizer

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BACKENDS = ("auto", "minilm", "tfidf")


class TfidfEmbedder:
    """Word and character n-grams (tolerates typos), reduced with SVD, L2-normalised."""

    name = "tfidf"

    def __init__(self, dim: int = 100, seed: int = 0):
        self.dim = dim
        self.seed = seed
        self._model = None

    def fit(self, texts: list[str]) -> TfidfEmbedder:
        features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
        )
        dim = min(self.dim, len(set(texts)) - 1)
        svd = TruncatedSVD(n_components=dim, random_state=self.seed)
        self._model = make_pipeline(features, svd, Normalizer(copy=False)).fit(texts)
        return self

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._model.transform(texts)


class MiniLMEmbedder:
    """Pretrained all-MiniLM-L6-v2 on CPU.

    Never downloads unless `download` is True or ITC_ALLOW_DOWNLOAD=1 (used when deployed).
    """

    name = "minilm"

    def __init__(self, download: bool = False):
        from sentence_transformers import SentenceTransformer

        download = download or os.environ.get("ITC_ALLOW_DOWNLOAD") == "1"
        self._model = SentenceTransformer(MINILM, device="cpu", local_files_only=not download)

    def fit(self, texts: list[str]) -> MiniLMEmbedder:
        return self  # pretrained: nothing is learned from our data

    def transform(self, texts: list[str]) -> np.ndarray:
        # tickets repeat a lot, so encode each distinct text once
        unique, inverse = np.unique(np.asarray(texts, dtype=str), return_inverse=True)
        vectors = self._model.encode(
            unique.tolist(), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors)[inverse]


def get_embedder(backend: str = "auto", seed: int = 0):
    """Return an unfitted embedder. "auto" falls back to TF-IDF if MiniLM cannot load."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "tfidf":
        return TfidfEmbedder(seed=seed)
    try:
        return MiniLMEmbedder()
    except (ImportError, OSError) as err:
        if backend == "minilm":
            raise
        print(f"MiniLM unavailable ({type(err).__name__}), using TF-IDF")
        return TfidfEmbedder(seed=seed)
