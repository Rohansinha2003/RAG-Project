"""
src/config.py
Centralised settings loaded from .env via pydantic-settings.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── OpenAI ────────────────────────────────────────────────────────────────
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-4o", alias="OPENAI_CHAT_MODEL")
    openai_embed_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBED_MODEL")

    # ── LangSmith ─────────────────────────────────────────────────────────────
    langchain_tracing_v2: str = Field(default="false", alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(default="multimodal-rag", alias="LANGCHAIN_PROJECT")

    # ── LM Studio (local fallback) ────────────────────────────────────────────────
    lm_studio_base_url: str = Field(default="http://localhost:1234/v1", alias="LM_STUDIO_BASE_URL")
    lm_studio_model: str = Field(default="local-model", alias="LM_STUDIO_MODEL")
    lm_studio_embed_model: str = Field(default="nomic-embed-text-v1.5", alias="LM_STUDIO_EMBED_MODEL")
    llm_provider: str = Field(default="openai", alias="LLM_PROVIDER")  # "openai" | "lm_studio"

    # ── Storage ───────────────────────────────────────────────────────────────
    chroma_persist_dir: str = Field(default="./chroma_store", alias="CHROMA_PERSIST_DIR")
    upload_dir: str = Field(default="./data/uploads", alias="UPLOAD_DIR")
    extracted_dir: str = Field(default="./data/extracted", alias="EXTRACTED_DIR")
    sqlite_db_path: str = Field(default="./db/rag_metrics.db", alias="SQLITE_DB_PATH")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    rrf_k: int = Field(default=60, alias="RRF_K")
    top_k_fusion: int = Field(default=20, alias="TOP_K_FUSION")
    top_k_rerank: int = Field(default=5, alias="TOP_K_RERANK")
    semantic_breakpoint_percentile: int = Field(default=85, alias="SEMANTIC_BREAKPOINT_PERCENTILE")

    def ensure_dirs(self) -> None:
        """Create required directories if they don't exist."""
        for path_str in [
            self.upload_dir,
            self.extracted_dir,
            self.chroma_persist_dir,
            str(Path(self.sqlite_db_path).parent),
        ]:
            Path(path_str).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
