"""
ingestion/image_ingestor.py
===========================
Extracts content from price-list and invoice images using Gemini Vision.

Strategy:
  - Upload image to Gemini Files API (free tier: 1500 req/day)
  - Prompt for structured JSON extraction
  - Store extracted text + JSON in Qdrant COLLECTION_IMAGES
  - Rate-limit: 4.1s delay between calls (≤ 15 RPM)

Image types handled:
  - bang_gia_XXX_ROUTE.jpg : Shipping price tables
  - hoa_don_XXXX_ORDXXXX.jpg : Order invoices
  - quyen_loi_tier_XXX.jpg   : Customer loyalty tier benefits
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import torch
import google.generativeai as genai
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from tqdm import tqdm

import config

# ── Prompts ───────────────────────────────────────────────────────────────────

_PROMPT_BANG_GIA = """
Bạn đang xem ảnh bảng giá vận chuyển của một công ty logistics Việt Nam.
Hãy đọc và trích xuất toàn bộ thông tin dưới dạng JSON với định dạng:
{
  "image_type": "bang_gia",
  "route": "<tuyến đường, VD: HCM - Tokyo>",
  "effective_date": "<ngày áp dụng nếu có>",
  "price_table": [
    {"weight_range": "<khoảng cân, VD: 0-5kg>", "price_vnd": <số tiền VND>},
    ...
  ],
  "notes": "<ghi chú nếu có>"
}
Chỉ trả về JSON, không thêm giải thích.
""".strip()

_PROMPT_HOA_DON = """
Bạn đang xem ảnh hóa đơn đơn hàng logistics Việt Nam.
Trích xuất thông tin dưới dạng JSON:
{
  "image_type": "hoa_don",
  "order_code": "<mã đơn>",
  "customer_name": "<tên khách>",
  "order_date": "<ngày đặt>",
  "items": [{"name": "<tên>", "qty": <số>, "price_vnd": <giá>}],
  "shipping_fee": <phí ship VND>,
  "total_payment": <tổng VND>,
  "payment_method": "<phương thức>",
  "notes": "<ghi chú>"
}
Chỉ trả về JSON, không thêm giải thích.
""".strip()

_PROMPT_QUYEN_LOI = """
Bạn đang xem bảng quyền lợi khách hàng theo hạng (tier) của công ty logistics.
Trích xuất thông tin dưới dạng JSON:
{
  "image_type": "quyen_loi_tier",
  "tier": "<Standard/Silver/Gold/VIP>",
  "benefits": ["<quyền lợi 1>", "<quyền lợi 2>", ...],
  "conditions": "<điều kiện đạt hạng>",
  "notes": "<ghi chú>"
}
Chỉ trả về JSON, không thêm giải thích.
""".strip()


def _detect_image_type(filename: str) -> tuple[str, str]:
    """Return (image_type, prompt) based on filename pattern."""
    name = filename.lower()
    if "bang_gia" in name:
        return "bang_gia", _PROMPT_BANG_GIA
    elif "hoa_don" in name:
        return "hoa_don", _PROMPT_HOA_DON
    elif "quyen_loi" in name:
        return "quyen_loi_tier", _PROMPT_QUYEN_LOI
    else:
        return "unknown", "Mô tả nội dung ảnh này bằng tiếng Việt một cách chi tiết."


class ImageIngestor:
    """Extracts content from images using Gemini Vision → stores in Qdrant."""

    def __init__(self) -> None:
        genai.configure(api_key=config.GOOGLE_API_KEY)
        self._model = genai.GenerativeModel(config.LLM_MODEL)

        _device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🤗 Loading embedding model on {_device}...")
        self._embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBED_MODEL,
            model_kwargs={
                "device": _device,
                "model_kwargs": {"torch_dtype": torch.float16 if _device == "cuda" else torch.float32},
            },
            encode_kwargs={"normalize_embeddings": True, "batch_size": 16},
        )

        self._qdrant = QdrantClient(url=config.QDRANT_URL)
        print("✅ ImageIngestor ready.\n")

    # ── Public ────────────────────────────────────────────────────────────────

    def ingest(
        self,
        image_dir: Path | str = config.IMAGE_DIR,
        extensions: tuple = ("*.jpg", "*.jpeg", "*.png"),
        resume_from: int = 0,
    ) -> dict:
        """
        Process all images in image_dir using Gemini Vision.

        Args:
            image_dir:   Directory containing images.
            extensions:  Glob patterns to match.
            resume_from: Skip the first N images (useful for resuming after rate limit).
        """
        image_dir = Path(image_dir)
        files: list[Path] = []
        for ext in extensions:
            files += sorted(image_dir.glob(ext))

        if not files:
            raise FileNotFoundError(f"No images found in {image_dir}")

        files = files[resume_from:]
        print(f"🖼️  Processing {len(files)} images (skip={resume_from})...")

        docs: list[Document] = []
        skipped = 0

        for i, file in enumerate(tqdm(files, desc="🔍 Gemini Vision", unit="img")):
            try:
                doc = self._process_image(file)
                if doc:
                    docs.append(doc)

                # Rate limit: 15 RPM → sleep between calls
                if i < len(files) - 1:
                    time.sleep(config.IMAGE_BATCH_DELAY)

            except Exception as e:
                print(f"\n   ⚠️  Failed {file.name}: {e}")
                skipped += 1
                time.sleep(5)  # extra backoff on error

        result = self._embed_and_store(docs)
        result.update({"images_processed": len(files) - skipped, "images_skipped": skipped})

        print(
            f"✅ Image ingestion: {result['images_processed']} processed, "
            f"{skipped} skipped, {len(docs)} docs stored."
        )
        return result

    # ── Private ───────────────────────────────────────────────────────────────

    def _process_image(self, file: Path) -> Document | None:
        """Call Gemini Vision on one image, return a LangChain Document."""
        img_type, prompt = _detect_image_type(file.name)

        # Upload via Files API for efficiency
        uploaded = genai.upload_file(str(file), mime_type="image/jpeg")
        response = self._model.generate_content([uploaded, prompt])
        raw_text = response.text.strip()

        # Try to parse JSON and make text human-readable
        structured_json = None
        try:
            # Strip ```json fences if present
            clean = re.sub(r"^```json\s*|\s*```$", "", raw_text, flags=re.MULTILINE)
            structured_json = json.loads(clean)
            # Convert JSON → readable text for embedding
            content = self._json_to_text(structured_json, img_type)
        except json.JSONDecodeError:
            content = raw_text

        meta = {
            "source": file.name,
            "image_type": img_type,
            "filepath": str(file),
        }

        # Attach structured data and extract order_code for invoices
        if structured_json:
            meta["structured"] = json.dumps(structured_json, ensure_ascii=False)
            if img_type == "hoa_don":
                meta["order_code"] = structured_json.get("order_code", "")
            elif img_type == "bang_gia":
                meta["route"] = structured_json.get("route", "")

        # Clean up uploaded file to save storage
        try:
            genai.delete_file(uploaded.name)
        except Exception:
            pass

        return Document(page_content=content, metadata=meta)

    @staticmethod
    def _json_to_text(data: dict, img_type: str) -> str:
        """Convert structured JSON → human-readable text for embedding."""
        if img_type == "bang_gia":
            route = data.get("route", "Không rõ tuyến")
            prices = data.get("price_table", [])
            lines = [f"Bảng giá vận chuyển tuyến {route}:"]
            for p in prices:
                lines.append(f"  - {p.get('weight_range', '')}: {p.get('price_vnd', 0):,} VND")
            if data.get("notes"):
                lines.append(f"Ghi chú: {data['notes']}")
            return "\n".join(lines)

        elif img_type == "hoa_don":
            oc = data.get("order_code", "")
            lines = [f"Hóa đơn đơn hàng {oc}:"]
            for item in data.get("items", []):
                lines.append(f"  - {item.get('name')}: x{item.get('qty')} = {item.get('price_vnd', 0):,} VND")
            lines.append(f"Phí vận chuyển: {data.get('shipping_fee', 0):,} VND")
            lines.append(f"Tổng thanh toán: {data.get('total_payment', 0):,} VND")
            lines.append(f"Phương thức: {data.get('payment_method', '')}")
            return "\n".join(lines)

        elif img_type == "quyen_loi_tier":
            tier = data.get("tier", "")
            benefits = data.get("benefits", [])
            lines = [f"Quyền lợi khách hàng hạng {tier}:"]
            lines += [f"  - {b}" for b in benefits]
            if data.get("conditions"):
                lines.append(f"Điều kiện: {data['conditions']}")
            return "\n".join(lines)

        return json.dumps(data, ensure_ascii=False)

    def _embed_and_store(self, docs: list[Document]) -> dict:
        """Upsert documents into Qdrant image collection."""
        if not docs:
            return {"collection": config.COLLECTION_IMAGES, "chunks": 0}

        probe = self._embeddings.embed_query("probe")
        vector_size = len(probe)

        existing = [c.name for c in self._qdrant.get_collections().collections]
        if config.COLLECTION_IMAGES not in existing:
            self._qdrant.create_collection(
                collection_name=config.COLLECTION_IMAGES,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

        print(f"⚡ Embedding {len(docs)} image docs into '{config.COLLECTION_IMAGES}'...")
        QdrantVectorStore.from_documents(
            documents=docs,
            embedding=self._embeddings,
            url=config.QDRANT_URL,
            collection_name=config.COLLECTION_IMAGES,
            retrieval_mode=RetrievalMode.DENSE,
        )
        return {"collection": config.COLLECTION_IMAGES, "chunks": len(docs)}
