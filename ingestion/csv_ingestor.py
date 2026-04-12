"""
ingestion/csv_ingestor.py
=========================
Loads daily CSV order files into PostgreSQL.

Strategy:
  - Glob all don_hang_*.csv from CSV_DIR
  - Concat into a single DataFrame
  - Type-coerce dates, booleans, numerics
  - Bulk upsert (idempotent, safe to re-run)
"""

from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config
from database.postgres_manager import PostgresManager


class CSVIngestor:
    """Loads order CSV files → PostgreSQL orders table."""

    def __init__(self, db: PostgresManager | None = None) -> None:
        self.db = db or PostgresManager()

    # ── Public ────────────────────────────────────────────────────────────────

    def ingest(self, csv_dir: Path | str = config.CSV_DIR) -> dict:
        """
        Load all don_hang_*.csv files from csv_dir into PostgreSQL.
        Returns summary dict: {files, rows_processed, rows_upserted}
        """
        csv_dir = Path(csv_dir)
        files = sorted(csv_dir.glob("don_hang_*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in: {csv_dir}")

        print(f"📂 Found {len(files)} CSV files in {csv_dir}")

        # Ensure table exists
        self.db.create_orders_table()

        # Load all CSVs
        dfs: list[pd.DataFrame] = []
        for f in tqdm(files, desc="📥 Reading CSVs", unit="file"):
            try:
                df = pd.read_csv(f, encoding="utf-8")
                dfs.append(df)
            except Exception as e:
                print(f"   ⚠️  Skip {f.name}: {e}")

        if not dfs:
            raise RuntimeError("All CSV files failed to load.")

        combined = pd.concat(dfs, ignore_index=True)
        print(f"   📊 Total rows before dedup: {len(combined):,}")

        # ── Type coercion ─────────────────────────────────────────────────────
        combined = self._coerce_types(combined)

        # Drop rows without order_code
        combined = combined.dropna(subset=["order_code"])

        # Deduplicate within batch (keep last occurrence)
        combined = combined.drop_duplicates(subset=["order_code"], keep="last")
        print(f"   📊 Rows after dedup: {len(combined):,}")

        # ── Upsert ────────────────────────────────────────────────────────────
        upserted = self.db.bulk_upsert_orders(combined)

        result = {
            "files_processed": len(files),
            "rows_total": len(combined),
            "rows_upserted": upserted,
        }
        print(
            f"✅ CSV ingestion complete: "
            f"{result['files_processed']} files, "
            f"{result['rows_upserted']:,} rows upserted."
        )
        return result

    # ── Private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _coerce_types(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce DataFrame columns to correct types for PostgreSQL."""
        df = df.copy()

        # Date/time columns
        for col in ("order_date",):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")

        for col in ("estimated_delivery", "actual_delivery"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
                # Replace NaT/None with None
                df[col] = df[col].where(df[col].notna(), other=None)

        # Boolean
        if "is_international" in df.columns:
            df["is_international"] = df["is_international"].map(
                lambda x: True if str(x).strip().lower() in ("true", "1", "yes") else
                          False if str(x).strip().lower() in ("false", "0", "no") else None
            )

        # Numeric — strip commas, coerce
        numeric_cols = [
            "quantity", "unit_price_foreign", "unit_price_vnd", "purchase_price_vnd",
            "weight_kg", "intl_rate_vnd_per_kg", "shipping_fee_intl",
            "shipping_fee_domestic", "customs_pct", "customs_fee",
            "service_fee_pct", "service_fee", "insurance_fee", "repack_fee",
            "discount_amount", "total_fee_vnd", "total_payment_vnd",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", "").str.strip(),
                    errors="coerce",
                )

        # String cleanup
        str_cols = [
            "order_code", "customer_code", "customer_tier", "order_type",
            "order_status", "website", "item_category", "product_name",
            "currency", "route_name", "province_origin", "voucher_code",
            "payment_method", "payment_status", "flight_code", "customer_note",
        ]
        for col in str_cols:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip()
                df[col] = df[col].replace("nan", None)

        return df
