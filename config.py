"""
config.py
=========
Central configuration for LogistiQ.
All constants are loaded from .env once and imported everywhere.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).parent / ".env")


# ─── API Keys ─────────────────────────────────────────────────────────────────
GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
if not GOOGLE_API_KEY:
    raise EnvironmentError("GOOGLE_API_KEY not set. Copy .env.example → .env and fill in.")

# ─── Database ─────────────────────────────────────────────────────────────────
POSTGRES_URL: str = os.getenv(
    "POSTGRES_URL",
    "postgresql://logistiq:logistiq123@localhost:5432/logistiq",
)

# ─── Vector Store ─────────────────────────────────────────────────────────────
QDRANT_URL: str = os.getenv("QDRANT_URL", "http://localhost:6333")

COLLECTION_POLICIES      = "logistiq_policies"        # DOCX + PDF policies
COLLECTION_CONVERSATIONS = "logistiq_conversations"   # Sales conversation PDFs
COLLECTION_IMAGES        = "logistiq_images"          # Extracted image content

# ─── Models ───────────────────────────────────────────────────────────────────
LLM_MODEL   = "gemini-2.0-flash"
EMBED_MODEL = "BAAI/bge-m3"

# ─── Data Paths ───────────────────────────────────────────────────────────────
_BASE = Path(__file__).parent

def _resolve(env_key: str, fallback: str) -> Path:
    raw = os.getenv(env_key, fallback)
    p = Path(raw)
    return p if p.is_absolute() else (_BASE / p).resolve()

CSV_DIR             = _resolve("CSV_DIR",
    "data/SALE_DataSwamp_VN/SALE/don_hang_theo_ngay")

POLICY_DOCX_DIR     = _resolve("POLICY_DOCX_DIR",
    "data/chinh_sach_cong_ty/chinh_sach_cong_ty")

POLICY_PDF_DIR      = _resolve("POLICY_PDF_DIR",
    "data/SALE_DataSwamp_VN/SALE/chinh_sach")

CONVERSATION_PDF_DIR = _resolve("CONVERSATION_PDF_DIR",
    "data/SALE_DataSwamp_VN/SALE/nhat_ky_trao_doi")

COMPLAINT_DOCX      = _resolve("COMPLAINT_DOCX",
    "data/SALE_DataSwamp_VN/SALE/ho_so_khieu_nai_200_case.docx")

IMAGE_DIR           = _resolve("IMAGE_DIR",
    "data/SALE_DataSwamp_VN/SALE/bang_gia_hoa_don")

# ─── Ingestion Settings ───────────────────────────────────────────────────────
CHUNK_SIZE         = 800    # characters per chunk
CHUNK_OVERLAP      = 100    # overlap between chunks
RETRIEVAL_TOP_K    = 5      # documents to retrieve per query
SQL_ROW_LIMIT      = 50     # max rows returned by SQL retriever
IMAGE_BATCH_DELAY  = 4.1    # seconds between Gemini image calls (rate limit: 15 RPM)
