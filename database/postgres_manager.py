"""
database/postgres_manager.py
============================
PostgreSQL connection and operations via SQLAlchemy.
Handles the 'orders' table (loaded from CSV files).
"""

from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.engine import Engine

import config
from database.sql_guard import validate_select_only


# ─── Full CSV column → SQL type mapping ───────────────────────────────────────
_DTYPE_MAP = {
    "order_code":           "VARCHAR(20) PRIMARY KEY",
    "customer_code":        "VARCHAR(20)",
    "customer_tier":        "VARCHAR(20)",
    "order_type":           "VARCHAR(20)",
    "order_status":         "VARCHAR(20)",
    "website":              "VARCHAR(50)",
    "item_category":        "VARCHAR(100)",
    "product_name":         "VARCHAR(200)",
    "quantity":             "INTEGER",
    "currency":             "VARCHAR(10)",
    "unit_price_foreign":   "NUMERIC(18,2)",
    "unit_price_vnd":       "NUMERIC(18,2)",
    "purchase_price_vnd":   "NUMERIC(18,2)",
    "weight_kg":            "NUMERIC(10,3)",
    "route_name":           "VARCHAR(100)",
    "province_origin":      "VARCHAR(100)",
    "is_international":     "BOOLEAN",
    "intl_rate_vnd_per_kg": "NUMERIC(12,2)",
    "shipping_fee_intl":    "NUMERIC(18,2)",
    "shipping_fee_domestic":"NUMERIC(18,2)",
    "customs_pct":          "NUMERIC(6,4)",
    "customs_fee":          "NUMERIC(18,2)",
    "service_fee_pct":      "NUMERIC(6,4)",
    "service_fee":          "NUMERIC(18,2)",
    "insurance_fee":        "NUMERIC(18,2)",
    "repack_fee":           "NUMERIC(18,2)",
    "voucher_code":         "VARCHAR(50)",
    "discount_amount":      "NUMERIC(18,2)",
    "total_fee_vnd":        "NUMERIC(18,2)",
    "total_payment_vnd":    "NUMERIC(18,2)",
    "payment_method":       "VARCHAR(50)",
    "payment_status":       "VARCHAR(20)",
    "flight_code":          "VARCHAR(20)",
    "order_date":           "TIMESTAMP",
    "estimated_delivery":   "DATE",
    "actual_delivery":      "DATE",
    "customer_note":        "TEXT",
}

# Human-readable Vietnamese descriptions for LLM SQL prompts
SCHEMA_DESCRIPTION = """
Bảng: orders
Mô tả: Dữ liệu đơn hàng của công ty logistics từ 2023-2025.

Các cột quan trọng:
- order_code       : Mã đơn hàng (PK), ví dụ: ORD0001234
- customer_code    : Mã khách hàng
- customer_tier    : Hạng khách (Standard / Silver / Gold / VIP)
- order_type       : Loại đơn (Standard / Express / Economy)
- order_status     : Trạng thái (delivered / confirmed / cancelled / processing)
- website          : Nền tảng mua (Taobao, Amazon, Shopee...)
- item_category    : Danh mục hàng hóa
- product_name     : Tên sản phẩm
- quantity         : Số lượng
- currency         : Đơn vị ngoại tệ (CNY / USD / VND)
- unit_price_vnd   : Đơn giá quy VND
- purchase_price_vnd: Tổng giá mua (VND)
- weight_kg        : Trọng lượng (kg)
- route_name       : Tuyến vận chuyển (VD: HCM - Tokyo)
- province_origin  : Tỉnh/thành xuất phát
- is_international : Đơn quốc tế (True/False)
- shipping_fee_intl: Phí vận chuyển quốc tế (VND)
- shipping_fee_domestic: Phí nội địa (VND)
- customs_fee      : Phí hải quan (VND)
- service_fee      : Phí dịch vụ (VND)
- total_fee_vnd    : Tổng phí (VND)
- total_payment_vnd: Tổng tiền thanh toán (VND)
- payment_method   : Phương thức (MoMo / VNPay / Thẻ MasterCard / Tiền mặt...)
- payment_status   : Trạng thái TT (paid / partial / refunded)
- flight_code      : Mã chuyến bay
- order_date       : Ngày đặt hàng (TIMESTAMP)
- estimated_delivery: Ngày giao dự kiến (DATE)
- actual_delivery  : Ngày giao thực tế (DATE)
- customer_note    : Ghi chú khách hàng
""".strip()


class PostgresManager:
    """Manages PostgreSQL connection and operations for LogistiQ."""

    def __init__(self, url: str = config.POSTGRES_URL) -> None:
        self.engine: Engine = create_engine(url, pool_pre_ping=True)

    # ── Schema ────────────────────────────────────────────────────────────────

    def create_orders_table(self) -> None:
        """Create the orders table if it does not exist."""
        cols = ",\n    ".join(f"{col} {dtype}" for col, dtype in _DTYPE_MAP.items())
        ddl = f"CREATE TABLE IF NOT EXISTS orders (\n    {cols}\n);"
        with self.engine.begin() as conn:
            conn.execute(text(ddl))
        print("✅ Table 'orders' ready.")

    def table_exists(self, table: str = "orders") -> bool:
        return inspect(self.engine).has_table(table)

    # ── Write ─────────────────────────────────────────────────────────────────

    def bulk_upsert_orders(self, df: pd.DataFrame) -> int:
        """
        Upsert a DataFrame into the orders table.
        Uses ON CONFLICT (order_code) DO UPDATE so re-running is idempotent.
        Returns number of rows processed.
        """
        if df.empty:
            return 0

        # Build upsert SQL
        cols = list(_DTYPE_MAP.keys())
        # Only keep columns that exist in the dataframe
        cols = [c for c in cols if c in df.columns]
        col_list = ", ".join(cols)
        val_placeholders = ", ".join(f":{c}" for c in cols)
        update_set = ", ".join(
            f"{c} = EXCLUDED.{c}" for c in cols if c != "order_code"
        )
        upsert_sql = text(f"""
            INSERT INTO orders ({col_list})
            VALUES ({val_placeholders})
            ON CONFLICT (order_code) DO UPDATE SET {update_set};
        """)

        records = df[cols].to_dict(orient="records")
        with self.engine.begin() as conn:
            conn.execute(upsert_sql, records)
        return len(records)

    # ── Read ──────────────────────────────────────────────────────────────────

    def execute_sql(self, sql: str) -> list[dict]:
        """
        Execute a SELECT query and return results as list of dicts.
        Rejects anything but a single SELECT (database/sql_guard.py), runs it in a
        READ ONLY transaction, and appends LIMIT if not present.
        """
        safe_sql = validate_select_only(sql)
        if "limit" not in safe_sql.lower():
            safe_sql += f" LIMIT {config.SQL_ROW_LIMIT}"

        with self.engine.connect() as conn:
            conn.execute(text("SET TRANSACTION READ ONLY"))
            result = conn.execute(text(safe_sql))
            rows = result.mappings().all()
            return [dict(row) for row in rows]

    def get_schema_description(self) -> str:
        return SCHEMA_DESCRIPTION

    def get_sample_rows(self, n: int = 3) -> list[dict]:
        """Return n sample rows for LLM context."""
        return self.execute_sql(f"SELECT * FROM orders LIMIT {n}")
