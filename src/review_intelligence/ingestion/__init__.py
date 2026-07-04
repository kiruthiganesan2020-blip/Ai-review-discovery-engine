"""Ingestion adapters for external review sources."""

from review_intelligence.ingestion.base import BaseScraper
from review_intelligence.ingestion.importer import FeedbackFileImporter, infer_source_from_path, iter_import_files
from review_intelligence.ingestion.play_store import create_play_store_scraper

__all__ = [
    "BaseScraper",
    "FeedbackFileImporter",
    "create_play_store_scraper",
    "infer_source_from_path",
    "iter_import_files",
]
