"""App configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "RAG Backend"
    api_prefix: str = "/api/v1"
    log_level: str = "INFO"

    database_url: str = "sqlite:///./data/app.db"

    # Leave qdrant_url unset to run Qdrant locally on disk under qdrant_path.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_path: str = "./data/qdrant"
    qdrant_collection: str = "documents"

    embedding_model: str = "BAAI/bge-small-en-v1.5"

    default_chunk_size: int = Field(default=800, gt=0)
    default_chunk_overlap: int = Field(default=100, ge=0)
    max_upload_size_mb: int = Field(default=10, gt=0)

    redis_url: str = "redis://localhost:6379/0"
    chat_history_max_messages: int = Field(default=20, gt=0)
    chat_history_ttl_seconds: int = Field(default=60 * 60 * 24, gt=0)

    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2

    retrieval_top_k: int = Field(default=4, gt=0)

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_data_dirs(self) -> None:
        if self.database_url.startswith("sqlite:///"):
            db_file = Path(self.database_url.removeprefix("sqlite:///"))
            db_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.qdrant_url:
            Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
