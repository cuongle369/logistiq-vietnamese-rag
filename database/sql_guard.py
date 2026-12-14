"""
database/sql_guard.py
=====================
Guardrail for LLM-generated SQL: only a single read-only SELECT may reach the database.
The prompt asks the LLM for SELECT only; this module enforces it in code, and
PostgresManager.execute_sql additionally runs the query in a READ ONLY transaction.
"""

from __future__ import annotations

import re

_COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.S)
_STRING_LITERALS = re.compile(r"'(?:[^']|'')*'")
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|merge)\b",
    re.I,
)


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single read-only SELECT."""


def validate_select_only(sql: str) -> str:
    """Return the cleaned statement if it is one SELECT (or WITH ... SELECT); raise UnsafeSQLError otherwise."""
    stmt = _COMMENTS.sub(" ", sql).strip().rstrip(";").strip()
    if not stmt:
        raise UnsafeSQLError("Empty SQL statement")

    # Keywords inside string literals (e.g. ILIKE '%update%') are data, not commands.
    code_only = _STRING_LITERALS.sub("''", stmt)
    if ";" in code_only:
        raise UnsafeSQLError("Only one SQL statement is allowed")
    if not re.match(r"(?is)^(select|with)\b", code_only):
        raise UnsafeSQLError("Only SELECT queries are allowed")
    match = _FORBIDDEN.search(code_only)
    if match:
        raise UnsafeSQLError(f"Forbidden keyword in query: {match.group(1).upper()}")
    return stmt
