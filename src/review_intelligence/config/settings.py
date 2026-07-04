from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class PlayStoreConfig(BaseModel):
    provider: str = "outscraper"
    app_id: str = "com.spotify.music"
    limit: int = 1000
    sort: str = "newest"
    lang: str = "en"
    country: str = "us"
    async_mode: bool = False
    request_delay_seconds: float = 1.0
    max_retries: int = 3


class PathsConfig(BaseModel):
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    clean_dir: str = "data/clean"
    tagged_dir: str = "data/tagged"
    clusters_dir: str = "data/clusters"
    reports_dir: str = "data/reports"
    exports_dir: str = "data/exports"


class CleaningConfig(BaseModel):
    min_word_count: int = 5
    language: str = "en"
    dedup_threshold: float = 0.95
    remove_urls: bool = True
    remove_emojis: bool = False


class EnrichmentConfig(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-1.5-flash"
    batch_size: int = 20
    max_retries: int = 3
    temperature: float = 0.1


class ClusteringConfig(BaseModel):
    embedding_model: str = "text-embedding-3-small"
    algorithm: str = "hdbscan"
    min_cluster_size: int = 5
    summary_top_n: int = 10



class ReportingConfig(BaseModel):
    export_csv: bool = True
    export_json: bool = True
    generate_markdown: bool = True

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    outscraper_api_key: str = Field(default="", validation_alias="OUTSCRAPER_API_KEY")
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    spotify_access_token: str = Field(default="", validation_alias="SPOTIFY_ACCESS_TOKEN")
    ingestion: PlayStoreConfig = Field(default_factory=PlayStoreConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    cleaning: CleaningConfig = Field(default_factory=CleaningConfig)
    enrichment: EnrichmentConfig = Field(default_factory=EnrichmentConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path.cwd()).resolve()
    for path in [current, *current.parents]:
        if (path / "config" / "settings.yaml").exists():
            return path
    return current


def load_settings(config_path: Path | None = None) -> Settings:
    root = find_project_root()
    load_dotenv(root / ".env")

    path = config_path or root / "config" / "settings.yaml"
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    play_store = dict(raw.get("ingestion", {}).get("play_store", {}))
    if "language" in play_store and "lang" not in play_store:
        play_store["lang"] = play_store.pop("language")
    if "async" in play_store and "async_mode" not in play_store:
        play_store["async_mode"] = play_store.pop("async")

    return Settings(
        outscraper_api_key=os.environ.get("OUTSCRAPER_API_KEY", ""),
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        spotify_access_token=os.environ.get("SPOTIFY_ACCESS_TOKEN", ""),
        ingestion=PlayStoreConfig(**play_store),
        paths=PathsConfig(**raw.get("paths", {})),
        cleaning=CleaningConfig(**raw.get("cleaning", {})),
        enrichment=EnrichmentConfig(**raw.get("enrichment", {})),
        clustering=ClusteringConfig(**raw.get("clustering", {})),
        reporting=ReportingConfig(**raw.get("reporting", {}))
    )
