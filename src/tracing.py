"""
src/tracing.py
LangSmith tracing setup — provides a callback handler for every query.
"""
from __future__ import annotations

import os
from typing import Optional

from src.config import get_settings


def configure_langsmith() -> None:
    """Set environment variables required by LangSmith SDK."""
    settings = get_settings()
    os.environ.setdefault("LANGCHAIN_TRACING_V2", settings.langchain_tracing_v2)
    os.environ.setdefault("LANGCHAIN_API_KEY", settings.langchain_api_key)
    os.environ.setdefault("LANGCHAIN_PROJECT", settings.langchain_project)


def get_tracer() -> Optional[object]:
    """
    Return a LangSmith-compatible callback handler if tracing is enabled,
    otherwise return None (no-op).
    """
    settings = get_settings()
    if settings.langchain_tracing_v2.lower() != "true" or not settings.langchain_api_key:
        return None

    try:
        from langsmith import Client
        from langchain_core.tracers import LangChainTracer

        client = Client(api_key=settings.langchain_api_key)
        tracer = LangChainTracer(
            project_name=settings.langchain_project,
            client=client,
        )
        return tracer
    except Exception as exc:  # pragma: no cover
        print(f"[tracing] LangSmith tracer init failed: {exc}")
        return None
