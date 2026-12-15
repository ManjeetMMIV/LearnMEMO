"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for MemLayer, loaded from `.env` and process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_chat_model: str = ""
    # Optional comma-separated fallback models (OpenRouter "models" routing):
    # tried in order when the primary model is rate-limited or unavailable.
    openai_chat_fallback_models: str = ""
    openai_embed_model: str = ""
    openai_embed_api_key: str = ""
    openai_embed_base_url: str = ""
    db_path: Path = Path("memlayer.db")
    cache_dir: Path = Path(".cache")
    embed_dim: int = Field(default=1536, ge=1)
    extract_confidence_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    extract_context_window: int = Field(default=6, ge=1)
    reconcile_similarity_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    reconcile_top_k: int = Field(default=5, ge=1)
    recall_w_sim: float = Field(default=0.55, ge=0.0)
    recall_w_rec: float = Field(default=0.15, ge=0.0)
    recall_w_imp: float = Field(default=0.15, ge=0.0)
    recall_w_kw: float = Field(default=0.15, ge=0.0)
    recall_recency_half_life_days: float = Field(default=30.0, gt=0.0)
    recall_query_rewrite: bool = False
    # Decay: per-category half-life in days. Categories not listed never decay.
    # Override in .env with JSON, e.g. DECAY_HALF_LIFE_DAYS={"trivia": 14, "plan": 90}
    decay_half_life_days: dict[str, float] = Field(
        default_factory=lambda: {"trivia": 14.0, "plan": 90.0, "other": 180.0}
    )
    decay_archive_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    decay_access_boost: float = Field(default=0.25, ge=0.0)
    memlayer_api_key: str = ""
    auto_seed_demo: bool = False
    auto_seed_user: str = "demo_story"
    cors_origins: str = ""


def get_settings() -> Settings:
    """Create and return a :class:`Settings` instance."""
    return Settings()
