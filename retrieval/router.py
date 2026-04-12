"""
retrieval/router.py
===================
LLM-based query router for LogistiQ.
Classifies incoming queries into: "sql", "rag", or "both".

  sql  → structured data questions (orders, stats, specific order lookup)
  rag  → policy/procedure questions + conversation history
  both → questions that need both data sources
"""

from __future__ import annotations

from enum import Enum

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

import config


class RouteDecision(str, Enum):
    SQL  = "sql"
    RAG  = "rag"
    BOTH = "both"


_SYSTEM_PROMPT = """
Bạn là bộ phân loại câu hỏi cho hệ thống LogistiQ (công ty logistics Việt Nam).
Nhiệm vụ: Phân loại câu hỏi của người dùng vào một trong 3 nhóm:

"sql"  - Câu hỏi về dữ liệu đơn hàng có cấu trúc:
         VD: "Tháng 1/2023 có bao nhiêu đơn?", "Doanh thu của KH00021?",
             "Đơn ORD0001234 trạng thái gì?", "Top 5 khách hàng VIP?"

"rag"  - Câu hỏi về chính sách, quy trình, hội thoại:
         VD: "Chính sách hoàn tiền là gì?", "Quy trình xử lý khiếu nại?",
             "Khách hàng ORD0002216 phản hồi gì?", "Điều kiện miễn phí giao hàng?"

"both" - Câu hỏi cần cả 2 nguồn:
         VD: "Khách hàng VIP KH00021 có được giảm phí không?",
             "Đơn bị huỷ ORD0001234, chính sách hoàn tiền áp dụng như thế nào?"

Chỉ trả về đúng 1 từ: sql / rag / both. Không giải thích thêm.
""".strip()


class QueryRouter:
    """Routes a user query to the appropriate retrieval backend."""

    def __init__(self) -> None:
        self._llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0,
            max_output_tokens=10,   # Only need 1 word
        )

    def route(self, query: str) -> RouteDecision:
        """Classify query and return a RouteDecision."""
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"Câu hỏi: {query}"),
        ]
        response = self._llm.invoke(messages)
        label = response.content.strip().lower()

        if label not in ("sql", "rag", "both"):
            # Fallback heuristic if LLM returns unexpected value
            label = self._heuristic_fallback(query)

        return RouteDecision(label)

    @staticmethod
    def _heuristic_fallback(query: str) -> str:
        """Simple keyword-based fallback if LLM classification fails."""
        q = query.lower()
        sql_keywords = [
            "bao nhiêu", "tổng", "doanh thu", "đơn hàng", "ord",
            "tháng", "năm", "top", "thống kê", "trạng thái", "kh0",
        ]
        rag_keywords = [
            "chính sách", "quy trình", "điều khoản", "hoàn tiền",
            "khiếu nại", "thủ tục", "quyền lợi", "phản hồi", "trao đổi",
        ]

        has_sql = any(k in q for k in sql_keywords)
        has_rag = any(k in q for k in rag_keywords)

        if has_sql and has_rag:
            return "both"
        if has_sql:
            return "sql"
        return "rag"
