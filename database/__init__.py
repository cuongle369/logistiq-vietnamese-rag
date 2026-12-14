"""
Database package — lazy import so that database.sql_guard can be used without
loading config, pandas or SQLAlchemy.
"""

__all__ = ["PostgresManager"]


def __getattr__(name: str):
    if name == "PostgresManager":
        from .postgres_manager import PostgresManager
        return PostgresManager
    raise AttributeError(f"module 'database' has no attribute {name!r}")
