"""
retrieval/rag_retriever.py
===========================
Hybrid vector retriever for LogistiQ using Qdrant.
Searches policy documents, sales conversations, and image content.
"""

from __future__ import annotations

import torch
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode

import config


class RAGRetriever:
    """
    Retrieves semantically similar documents from Qdrant collections.
    Uses BAAI/bge-m3 embeddings + hybrid (dense + sparse BM25) search.
    """

    def __init__(self) -> None:
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        self._embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBED_MODEL,
            model_kwargs={
                "device": _device,
                "model_kwargs": {"torch_dtype": torch.float16 if _device == "cuda" else torch.float32},
            },
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
        self._qdrant_url = config.QDRANT_URL
        self._stores: dict[str, QdrantVectorStore] = {}

    # ── Public ────────────────────────────────────────────────────────────────

    def retrieve_policies(self, query: str, k: int = config.RETRIEVAL_TOP_K) -> list[Document]:
        """Search policy documents (DOCX + PDF)."""
        return self._search(config.COLLECTION_POLICIES, query, k)

    def retrieve_conversations(self, query: str, k: int = config.RETRIEVAL_TOP_K) -> list[Document]:
        """Search sales conversation transcripts."""
        return self._search(config.COLLECTION_CONVERSATIONS, query, k)

    def retrieve_images(self, query: str, k: int = config.RETRIEVAL_TOP_K) -> list[Document]:
        """Search image-extracted content (price lists, invoices, tiers)."""
        return self._search(config.COLLECTION_IMAGES, query, k)

    def retrieve_all(self, query: str, k: int = config.RETRIEVAL_TOP_K) -> dict[str, list[Document]]:
        """Search all RAG collections and return combined results."""
        return {
            "policies":      self.retrieve_policies(query, k),
            "conversations": self.retrieve_conversations(query, k),
            "images":        self.retrieve_images(query, k),
        }

    def format_context(self, docs: list[Document], label: str = "") -> str:
        """Format retrieved documents as a readable context string."""
        if not docs:
            return f"[{label}] Không tìm thấy tài liệu liên quan."

        parts = [f"[{label}] Tìm thấy {len(docs)} đoạn văn liên quan:\n"]
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            title  = doc.metadata.get("title", "")
            header = f"**[{i}] {source}"
            if title:
                header += f" — {title}"
            header += "**"
            parts.append(f"{header}\n{doc.page_content}\n")

        return "\n".join(parts)

    # ── Private ───────────────────────────────────────────────────────────────

    def _get_store(self, collection: str) -> QdrantVectorStore:
        """Lazily create QdrantVectorStore per collection (cached)."""
        if collection not in self._stores:
            self._stores[collection] = QdrantVectorStore.from_existing_collection(
                embedding=self._embeddings,
                url=self._qdrant_url,
                collection_name=collection,
                retrieval_mode=RetrievalMode.DENSE,
            )
        return self._stores[collection]

    def _search(self, collection: str, query: str, k: int) -> list[Document]:
        """Internal search with error handling."""
        try:
            store = self._get_store(collection)
            retriever = store.as_retriever(search_kwargs={"k": k})
            return retriever.invoke(query)
        except Exception as e:
            print(f"   ⚠️  RAG search failed for '{collection}': {e}")
            return []
