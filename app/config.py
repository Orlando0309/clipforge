"""Configuration loaded from .env via pydantic-settings."""
from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    llm_model: str = "ollama/gpt-oss:120b"
    llm_api_base: str = "https://ollama.com"
    ollama_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None

    # Whisper
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Clip parameters — these are only DEFAULTS used to pre-fill the UI form.
    # The effective values are chosen per-video in the frontend and threaded
    # through GraphState; the pipeline reads them from state, not from here.
    #
    # Auto-cut: there is no fixed "clip count". The number of clips is whatever
    # clears the score threshold (derived from `sensitivity`), bounded by an
    # optional `max_clips` cap. Higher sensitivity -> lower threshold -> more clips.
    clip_min_duration: int = 30
    clip_max_duration: int = 60
    clip_target_duration: int = 45
    sensitivity: float = 0.5      # 0.0 = strict (fewer clips) .. 1.0 = generous (more)
    max_clips: int = 0            # 0 = no cap (fully automatic count)
    vertical: bool = True
    burn_captions: bool = True   # TikTok-style word captions (bottom)
    burn_title: bool = True      # clip "buzz" title banner (top)
    compose: bool = True         # LLM "editor" — stitch/trim sentences into the clip

    # Engagement-score fusion: final = llm_weight*virality + audio_weight*energy.
    # Weights are normalised at use; audio-only is used when there's no transcript.
    llm_weight: float = 0.7
    audio_weight: float = 0.3

    # Paths
    upload_dir: Path = Path("./uploads")
    clip_dir: Path = Path("./clips")

    def ensure_dirs(self) -> None:
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.clip_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()

# Layer in any UI-persisted overrides on top of the .env defaults. Imported
# late to avoid a circular import (settings_store imports `settings`).
from . import settings_store  # noqa: E402

settings_store.load_overrides()
