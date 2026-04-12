"""
agent/logistiq_agent.py
========================
Core LogistiQ conversational agent using LangChain ReAct pattern.

The agent has 3 tools:
  1. query_orders_database    — SQL retriever (structured order data)
  2. search_policies          — RAG retriever (policy docs)
  3. search_conversations     — RAG retriever (sales conversations)

Routing is done BEFORE the agent call to optimize token usage.
"""

from __future__ import annotations

from langchain.agents import AgentExecutor, create_react_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain.tools import Tool
from langchain import hub
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate

import config
from retrieval.router import QueryRouter, RouteDecision
from retrieval.sql_retriever import SQLRetriever
from retrieval.rag_retriever import RAGRetriever


_SYSTEM_PROMPT = """
Bạn là **LogistiQ Assistant** — trợ lý AI chuyên nghiệp của công ty logistics Việt Nam.
Nhiệm vụ: Hỗ trợ nhân viên bán hàng tra cứu thông tin đơn hàng, chính sách công ty,
và lịch sử trao đổi với khách hàng.

Nguyên tắc hoạt động:
1. Luôn trả lời bằng tiếng Việt, rõ ràng, chuyên nghiệp.
2. Dùng tool `query_orders_database` cho câu hỏi về đơn hàng, doanh thu, thống kê.
3. Dùng tool `search_policies` cho câu hỏi về chính sách, quy trình, điều khoản.
4. Dùng tool `search_conversations` để tìm lịch sử trao đổi với khách về đơn cụ thể.
5. Nếu cần nhiều nguồn, hãy dùng nhiều tool.
6. Nếu không tìm thấy thông tin, nói rõ là không có dữ liệu.
7. Không bịa thông tin.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Previous conversation:
{chat_history}

Question: {input}
Thought:{agent_scratchpad}
""".strip()


class LogistiQAgent:
    """
    Conversational agent for LogistiQ.
    Combines SQL + RAG retrieval with LLM reasoning.
    """

    def __init__(self) -> None:
        print("🤖 Initialising LogistiQ Agent...")

        self._llm = ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.2,
        )

        self._router   = QueryRouter()
        self._sql      = SQLRetriever()
        self._rag      = RAGRetriever()

        self._memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=False,
            k=5,   # keep last 5 exchanges
        )

        self._executor = self._build_executor()
        print("✅ LogistiQ Agent ready.\n")

    # ── Public ────────────────────────────────────────────────────────────────

    def chat(self, query: str, verbose: bool = False) -> dict:
        """
        Process a user query and return the response.

        Returns:
            {
              "answer":  str,
              "route":   str,   # "sql" | "rag" | "both"
              "sources": list,  # document sources used (RAG only)
            }
        """
        # Route query
        route = self._router.route(query)

        # Run agent
        try:
            result = self._executor.invoke(
                {"input": query},
                config={"verbose": verbose},
            )
            answer = result.get("output", "Không có phản hồi.")
        except Exception as e:
            answer = f"Lỗi xử lý: {e}"

        return {
            "answer": answer,
            "route":  route.value,
            "sources": [],   # populated by tool callbacks in future
        }

    def reset_memory(self) -> None:
        """Clear conversation history."""
        self._memory.clear()

    # ── Build ─────────────────────────────────────────────────────────────────

    def _build_executor(self) -> AgentExecutor:
        tools = [
            Tool(
                name="query_orders_database",
                description=(
                    "Truy vấn cơ sở dữ liệu đơn hàng. "
                    "Dùng khi cần: thông tin đơn hàng cụ thể (theo mã ORD), "
                    "thống kê doanh thu, số lượng đơn, danh sách khách hàng, "
                    "lọc theo trạng thái/ngày/tuyến đường."
                ),
                func=self._sql.retrieve,
            ),
            Tool(
                name="search_policies",
                description=(
                    "Tìm kiếm tài liệu chính sách công ty (DOCX + PDF). "
                    "Dùng khi cần: chính sách hoàn tiền, bảo hiểm, đóng gói, "
                    "điều khoản hợp đồng, quy trình xử lý khiếu nại, "
                    "bảng giá dịch vụ, quyền lợi tier khách hàng."
                ),
                func=lambda q: self._rag.format_context(
                    self._rag.retrieve_policies(q), "Chính sách"
                ),
            ),
            Tool(
                name="search_conversations",
                description=(
                    "Tìm kiếm nhật ký trao đổi giữa nhân viên và khách hàng. "
                    "Dùng khi cần: lịch sử phản hồi của khách về đơn hàng cụ thể, "
                    "nội dung khiếu nại, yêu cầu đặc biệt, ghi chú trao đổi."
                ),
                func=lambda q: self._rag.format_context(
                    self._rag.retrieve_conversations(q), "Trao đổi"
                ),
            ),
        ]

        prompt = PromptTemplate.from_template(_SYSTEM_PROMPT)

        agent = create_react_agent(
            llm=self._llm,
            tools=tools,
            prompt=prompt,
        )

        return AgentExecutor(
            agent=agent,
            tools=tools,
            memory=self._memory,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True,
            return_intermediate_steps=False,
        )
