"""
ingestion/docling_ingestor.py
=============================
Unified ingestor for DOCX and PDF documents using IBM Docling.

Converts all documents → Markdown → chunks → BAAI/bge-m3 embeddings → Qdrant.

Handles:
  - Policy DOCX files (chinh_sach_cong_ty)
  - Policy PDF files  (chinh_sach)
  - Conversation PDFs (nhat_ky_trao_doi)
  - Complaint DOCX    (ho_so_khieu_nai)
"""

from __future__ import annotations

import re
from pathlib import Path

import torch
from docling.document_converter import DocumentConverter
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from tqdm import tqdm

import config


class DoclingIngestor:
    """
    Converts DOCX/PDF → Markdown via Docling, then chunks and embeds into Qdrant.
    One instance handles all document types using the same pipeline.
    """

    def __init__(self) -> None:
        print("🔄 Initialising Docling converter...")
        self._converter = DocumentConverter()

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🤗 Loading embedding model on {_device}...")
        self._embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBED_MODEL,
            model_kwargs={
                "device": _device,
                "model_kwargs": {"torch_dtype": torch.float16 if _device == "cuda" else torch.float32},
            },
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )

        self._qdrant = QdrantClient(url=config.QDRANT_URL)
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " "],
        )
        print("✅ DoclingIngestor ready.\n")

    # ── Public entry points ───────────────────────────────────────────────────

    def ingest_policies(
        self,
        docx_dir: Path | str = config.POLICY_DOCX_DIR,
        pdf_dir: Path | str = config.POLICY_PDF_DIR,
        complaint_docx: Path | str = config.COMPLAINT_DOCX,
    ) -> dict:
        """Ingest all policy documents (DOCX + PDF) → COLLECTION_POLICIES."""
        files: list[Path] = []

        # DOCX policies
        docx_dir = Path(docx_dir)
        if docx_dir.exists():
            files += list(docx_dir.glob("*.docx"))

        # Complaint DOCX
        complaint = Path(complaint_docx)
        if complaint.exists():
            files.append(complaint)

        # PDF policies
        pdf_dir = Path(pdf_dir)
        if pdf_dir.exists():
            files += list(pdf_dir.glob("*.pdf"))

        print(f"📑 Policy documents found: {len(files)}")
        docs = self._convert_files(files, doc_type="policy")
        return self._embed_and_store(docs, config.COLLECTION_POLICIES, "policy")

    def ingest_conversations(
        self,
        pdf_dir: Path | str = config.CONVERSATION_PDF_DIR,
    ) -> dict:
        """Ingest sales conversation PDFs → COLLECTION_CONVERSATIONS."""
        pdf_dir = Path(pdf_dir)
        files = sorted(pdf_dir.glob("trao_doi_*.pdf"))
        print(f"💬 Conversation PDFs found: {len(files)}")
        docs = self._convert_files(files, doc_type="conversation")
        return self._embed_and_store(docs, config.COLLECTION_CONVERSATIONS, "conversation")

    # ── Core pipeline ─────────────────────────────────────────────────────────

    def _convert_files(self, files: list[Path], doc_type: str) -> list[Document]:
        """Convert files via Docling → list of LangChain Documents (chunked)."""
        all_docs: list[Document] = []
        failed = 0

        for file in tqdm(files, desc=f"📄 Converting {doc_type}", unit="file"):
            try:
                result = self._converter.convert(str(file))
                markdown = result.document.export_to_markdown()

                # Extract metadata from filename
                meta = self._extract_metadata(file, doc_type, markdown)

                # Split into chunks
                chunks = self._splitter.create_documents(
                    texts=[markdown],
                    metadatas=[meta],
                )
                all_docs.extend(chunks)

            except Exception as e:
                print(f"\n   ⚠️  Failed {file.name}: {e}")
                failed += 1

        print(f"   ✅ Converted {len(files) - failed}/{len(files)} files → {len(all_docs)} chunks")
        return all_docs

    def _embed_and_store(
        self,
        docs: list[Document],
        collection_name: str,
        label: str,
    ) -> dict:
        """Embed documents and upsert into Qdrant collection."""
        if not docs:
            print(f"   ⚠️  No documents to embed for {label}.")
            return {"collection": collection_name, "chunks": 0}

        # Probe embedding dimension
        probe = self._embeddings.embed_query("probe")
        vector_size = len(probe)

        # Recreate collection
        self._recreate_collection(collection_name, vector_size)

        print(f"⚡ Embedding {len(docs)} chunks into '{collection_name}'...")
        QdrantVectorStore.from_documents(
            documents=docs,
            embedding=self._embeddings,
            url=config.QDRANT_URL,
            collection_name=collection_name,
            retrieval_mode=RetrievalMode.DENSE,
        )

        result = {"collection": collection_name, "chunks": len(docs)}
        print(f"✅ {label}: {len(docs)} chunks stored in '{collection_name}'.")
        return result

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _recreate_collection(self, name: str, vector_size: int) -> None:
        existing = [c.name for c in self._qdrant.get_collections().collections]
        if name in existing:
            self._qdrant.delete_collection(name)
        self._qdrant.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    @staticmethod
    def _extract_metadata(file: Path, doc_type: str, content: str) -> dict:
        """Build metadata dict from filename and content."""
        meta = {
            "source": file.name,
            "doc_type": doc_type,
            "filepath": str(file),
        }

        if doc_type == "conversation":
            # Extract order_code from filename: trao_doi_0001_ORD0002216.pdf
            match = re.search(r"(ORD\d+)", file.stem)
            if match:
                meta["order_code"] = match.group(1)

        # Extract title from first markdown heading
        heading = re.search(r"^#+ (.+)$", content, re.MULTILINE)
        if heading:
            meta["title"] = heading.group(1).strip()

        return meta
