"""Shared vector store (ChromaDB) used by every downstream team."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from . import config as cfg


class HashEmbedding:
    """Dependency-free hashing embedder (bag of word uni/bi-grams). For tests and fully offline demos."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def name() -> str:
        """Embedding-function name (Chroma interface)."""
        return "clinready-hash"

    def is_legacy(self) -> bool:  # chroma compatibility
        """Chroma interface: this is not a legacy embedding function."""
        return False

    def get_config(self) -> dict:
        """Chroma interface: serialisable configuration."""
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: dict) -> "HashEmbedding":
        """Chroma interface: rebuild from configuration."""
        return HashEmbedding(config.get("dim", 384))

    def default_space(self) -> str:
        """Chroma interface: default distance metric."""
        return "cosine"

    def supported_spaces(self) -> list[str]:
        """Chroma interface: supported distance metrics."""
        return ["cosine", "l2", "ip"]

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def __call__(self, input):  # noqa: A002 - chroma's signature
        return [self._embed(t) for t in input]

    def embed_query(self, input):  # noqa: A002
        """Embed query texts."""
        return self.__call__(input)

    def embed_documents(self, input):  # noqa: A002
        """Embed document texts."""
        return self.__call__(input)


def _embedding_function(settings: dict):
    provider = cfg.get(settings, "embedding.provider", "chroma_default")
    if provider == "hash":
        return HashEmbedding()
    from chromadb.utils import embedding_functions

    if provider == "sentence_transformers":
        # same all-MiniLM-L6-v2 model as chroma_default, but on GPU when available (used on Colab)
        import torch

        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2", device="cuda" if torch.cuda.is_available() else "cpu")
    return embedding_functions.DefaultEmbeddingFunction()


class VectorStore:
    """Shared ChromaDB collection used by the vectorization agent and the RAG assistant."""
    def __init__(self, settings: dict, path: str | Path | None = None, collection: str | None = None):
        import chromadb

        self.settings = settings
        self.path = Path(path) if path else cfg.resolve_path(cfg.get(settings, "vectorstore.path", "data/vectorstore"))
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.path))
        name = collection or cfg.get(settings, "vectorstore.collection", "clinready_docs")
        self.ef = _embedding_function(settings)
        self.collection = self.client.get_or_create_collection(
            name=name, embedding_function=self.ef, metadata={"hnsw:space": "cosine"})

    def add_chunks(self, ids: list[str], texts: list[str], metadatas: list[dict], batch: int = 64) -> None:
        """Upsert chunks with their metadata in batches."""
        for i in range(0, len(ids), batch):
            self.collection.upsert(ids=ids[i:i + batch], documents=texts[i:i + batch],
                                   metadatas=metadatas[i:i + batch])

    def delete_document(self, doc_id: str) -> None:
        """Remove every chunk of one document."""
        self.collection.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        """Number of chunks in the collection."""
        return self.collection.count()

    def search(self, query: str, k: int = 6, where: dict | None = None) -> list[dict]:
        """Nearest chunks to a query, optionally filtered by metadata."""
        res = self.collection.query(query_texts=[query], n_results=k, where=where or None)
        out = []
        for i in range(len(res["ids"][0])):
            out.append({
                "id": res["ids"][0][i],
                "text": res["documents"][0][i],
                "metadata": res["metadatas"][0][i],
                "distance": res["distances"][0][i] if res.get("distances") else None,
            })
        return out

    def get_document_chunks(self, doc_id: str, limit: int = 500) -> list[dict]:
        """All stored chunks of one document, in chunk order."""
        res = self.collection.get(where={"doc_id": doc_id}, limit=limit)
        rows = [{"id": i, "text": t, "metadata": m}
                for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])]
        return sorted(rows, key=lambda r: r["metadata"].get("chunk_index", 0))
