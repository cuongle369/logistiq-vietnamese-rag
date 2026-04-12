"""
retrieval/sql_retriever.py
===========================
Text-to-SQL retriever for LogistiQ.
Converts natural language → SQL → executes against PostgreSQL → formats result.
"""

from __future__ import annotations

from tabulate import tabulate

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

import config
from database.postgres_manager import PostgresManager


_SYSTEM_PROMPT_TEMPLATE = """
Bạn là chuyên gia SQL cho hệ thống LogistiQ (công ty logistics Việt Nam).
Nhiệm vụ: Chuyển câu hỏi tiếng Việt → câu lệnh SQL SELECT hợp lệ cho PostgreSQL.

{schema}

Ví dụ dữ liệu:
{sample_rows}

Quy tắc bắt buộc:
1. Chỉ được viết câu lệnh SELECT (không INSERT, UPDATE, DELETE, DROP).
2. Luôn có LIMIT tối đa {row_limit} hàng.
3. Dùng ILIKE cho so sánh chuỗi tiếng Việt (không phân biệt hoa thường).
4. Tên cột phải khớp chính xác với schema.
5. Với ngày tháng dùng: order_date::date, EXTRACT(MONTH FROM order_date), v.v.
6. Chỉ trả về SQL thuần, không có giải thích, không có ```.

Câu hỏi: {question}
SQL:
""".strip()


class SQLRetriever:
    """Converts natural language queries to SQL and executes them."""

    def __init__(self, db: PostgresManager | None = None) -> None:
        self.db = db or PostgresManager()
        self._llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0,
        )
        self._schema = self.db.get_schema_description()
        # Cache sample rows for prompt context
        try:
            samples = self.db.get_sample_rows(3)
            self._sample_str = tabulate(samples, headers="keys", tablefmt="simple") if samples else "Chưa có dữ liệu"
        except Exception:
            self._sample_str = "Chưa có dữ liệu"

    # ── Public ────────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> str:
        """
        Convert query → SQL → execute → return formatted result string.
        The returned string is ready to be injected into the agent's context.
        """
        sql = self._generate_sql(query)
        if not sql:
            return "Không thể tạo câu lệnh SQL cho câu hỏi này."

        try:
            rows = self.db.execute_sql(sql)
        except Exception as e:
            return f"Lỗi thực thi SQL: {e}\nSQL đã tạo:\n{sql}"

        return self._format_result(query, sql, rows)

    def get_sql(self, query: str) -> str:
        """Return only the generated SQL (for debugging)."""
        return self._generate_sql(query)

    # ── Private ───────────────────────────────────────────────────────────────

    def _generate_sql(self, query: str) -> str:
        prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            schema=self._schema,
            sample_rows=self._sample_str,
            row_limit=config.SQL_ROW_LIMIT,
            question=query,
        )
        messages = [HumanMessage(content=prompt)]
        response = self._llm.invoke(messages)
        sql = response.content.strip()

        # Strip markdown fences if LLM wraps in ```sql ... ```
        if sql.startswith("```"):
            lines = sql.split("\n")
            sql = "\n".join(
                l for l in lines if not l.startswith("```")
            ).strip()

        return sql

    @staticmethod
    def _format_result(query: str, sql: str, rows: list[dict]) -> str:
        """Format SQL results as readable Markdown text."""
        if not rows:
            return f"Không tìm thấy kết quả cho câu hỏi: {query}\n(SQL: {sql})"

        # Format as table
        table = tabulate(rows, headers="keys", tablefmt="github")
        return (
            f"**Kết quả truy vấn** ({len(rows)} hàng):\n\n"
            f"{table}\n\n"
            f"<details><summary>SQL đã thực thi</summary>\n\n```sql\n{sql}\n```\n</details>"
        )
