"""In-memory dense and lexical indexes with atomic publication."""

import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class VectorStore:
    def __init__(self, embedding_dim: int = 384):
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        self.embedding_dim = embedding_dim
        self.reset()

    def reset(self):
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata = []
        self.tokenized_corpus = []
        self.bm25 = None

    def add_vectors(self, vectors: list[list[float]], metadata_list: list[dict]):
        """Validate and prepare all indexes before replacing committed state."""
        if len(vectors) == 0 and len(metadata_list) == 0:
            return
        vectors_np = np.asarray(vectors, dtype=np.float32)
        if vectors_np.shape != (len(metadata_list), self.embedding_dim):
            raise ValueError("Vectors and metadata must have matching counts and dimensions")
        if not np.isfinite(vectors_np).all():
            raise ValueError("Vectors must contain only finite numbers")
        new_metadata = []
        new_tokens = []
        for metadata in metadata_list:
            if not isinstance(metadata, dict) or not isinstance(metadata.get("text"), str):
                raise ValueError("Every chunk must contain text")
            tokens = _tokens(metadata["text"])
            if not tokens:
                raise ValueError("Every chunk must contain searchable text")
            new_metadata.append(dict(metadata))
            new_tokens.append(tokens)
        candidate_metadata = self.metadata + new_metadata
        candidate_tokens = self.tokenized_corpus + new_tokens
        candidate_bm25 = BM25Okapi(candidate_tokens)
        candidate_index = faiss.clone_index(self.index)
        candidate_index.add(np.ascontiguousarray(vectors_np))
        self.index = candidate_index
        self.metadata = candidate_metadata
        self.tokenized_corpus = candidate_tokens
        self.bm25 = candidate_bm25

    def search(self, query_vector: list[float] | None, query_text: str, top_k: int = 5, *, mode: str = "hybrid") -> list[dict]:
        """Return at most top_k candidates, combining ranks deterministically."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if mode not in {"keyword", "semantic", "hybrid"}:
            raise ValueError("Unknown retrieval mode")
        if mode != "keyword":
            query_np = np.asarray(query_vector, dtype=np.float32)
            if query_np.shape != (self.embedding_dim,) or not np.isfinite(query_np).all():
                raise ValueError("Query vector has invalid dimensions or values")
        if not self.metadata:
            return []
        limit = min(top_k, len(self.metadata))
        ranks = {}
        if mode != "keyword":
            _, indices = self.index.search(query_np.reshape(1, -1), limit)
            for rank, idx in enumerate(indices[0], start=1):
                if idx >= 0:
                    ranks[int(idx)] = 1 / (60 + rank)
        query_tokens = set(_tokens(query_text))
        if mode != "semantic" and self.bm25 is not None and query_tokens:
            scores = self.bm25.get_scores(sorted(query_tokens))
            matching = [i for i, tokens in enumerate(self.tokenized_corpus) if query_tokens.intersection(tokens)]
            lexical = sorted(matching, key=lambda i: (-scores[i], i))[:limit]
            for rank, idx in enumerate(lexical, start=1):
                ranks[idx] = ranks.get(idx, 0) + 1 / (60 + rank)
        selected = sorted(ranks, key=lambda i: (-ranks[i], i))[:limit]
        return [{"chunk": self.metadata[i]} for i in selected]
