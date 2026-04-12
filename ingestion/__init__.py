"""
Ingestion package — lazy imports to avoid loading all modules at startup.
Each ingestor is only imported when actually used.
"""

__all__ = ["CSVIngestor", "DoclingIngestor", "ImageIngestor"]


def __getattr__(name: str):
    if name == "CSVIngestor":
        from .csv_ingestor import CSVIngestor
        return CSVIngestor
    if name == "DoclingIngestor":
        from .docling_ingestor import DoclingIngestor
        return DoclingIngestor
    if name == "ImageIngestor":
        from .image_ingestor import ImageIngestor
        return ImageIngestor
    raise AttributeError(f"module 'ingestion' has no attribute {name!r}")
