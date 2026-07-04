from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from review_intelligence.cleaning import ReviewDeduplicator, ReviewFilter, TextNormalizer
from review_intelligence.clustering import ClusterSummarizer, ReviewClusterer, TextEmbedder
from review_intelligence.config.settings import Settings, find_project_root, load_settings
from review_intelligence.enrichment import LLMTagger
from review_intelligence.ingestion.importer import FeedbackFileImporter, infer_source_from_path, iter_import_files
from review_intelligence.ingestion.play_store import create_play_store_scraper
from review_intelligence.models.review import Review
from review_intelligence.reporting import DataExporter, ReportBuilder, ReviewRAGIndex, SynthesisBuilder
from review_intelligence.reporting.insights import InsightAnalyzer, build_insight_markdown

logger = logging.getLogger(__name__)


def save_reviews(reviews: list[Review], output_dir: Path, source: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    output_path = output_dir / f"{source}_{date_str}.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for review in reviews:
            f.write(review.model_dump_json() + "\n")

    logger.info("Wrote %d reviews to %s", len(reviews), output_path)
    return output_path


def save_ingestion_manifest(entries: list[dict], output_dir: Path) -> Path:
    """Save Phase 1 ingestion metadata for auditability."""
    output_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    output_path = output_dir / f"phase1_manifest_{date_str}.json"
    payload = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "phase": "phase_1_collection",
        "entries": entries,
        "total_reviews": sum(entry.get("review_count", 0) for entry in entries),
        "sources": sorted({entry["source"] for entry in entries}),
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved Phase 1 manifest to %s", output_path)
    return output_path


def run_play_store_ingestion(
    limit: int | None = None,
    sort: str | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    root = find_project_root()
    load_dotenv(root / ".env")

    settings = load_settings(config_path)
    cfg = settings.ingestion.model_copy(
        update={k: v for k, v in {"limit": limit, "sort": sort}.items() if v is not None}
    )

    raw_dir = output_dir or (root / settings.paths.raw_dir)
    scraper = create_play_store_scraper(cfg, api_key=settings.outscraper_api_key)
    reviews = scraper.fetch_reviews(app_id=cfg.app_id, limit=cfg.limit)
    return save_reviews(reviews, raw_dir, scraper.source_name())


def run_feedback_import(
    source: str,
    input_path: Path,
    text_field: str = "text",
    source_id_field: str = "source_id",
    limit: int | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Import App Store, Reddit, forum, or social exports into raw JSONL."""
    root = find_project_root()
    settings = load_settings(config_path)
    raw_dir = output_dir or (root / settings.paths.raw_dir)

    importer = FeedbackFileImporter(
        source=source,
        text_field=text_field,
        source_id_field=source_id_field,
    )
    reviews = importer.import_file(input_path, limit=limit)
    output_path = save_reviews(reviews, raw_dir, source)
    save_ingestion_manifest(
        [
            {
                "source": source,
                "input_path": str(input_path),
                "output_path": str(output_path),
                "review_count": len(reviews),
                "mode": "file_import",
            }
        ],
        raw_dir,
    )
    return output_path


def run_feedback_folder_import(
    input_dir: Path,
    limit_per_file: int | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[list[Path], Path]:
    """Import every supported source export in a folder into raw JSONL."""
    root = find_project_root()
    settings = load_settings(config_path)
    raw_dir = output_dir or (root / settings.paths.raw_dir)

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_paths: list[Path] = []
    manifest_entries: list[dict] = []
    for input_path in iter_import_files(input_dir):
        source = infer_source_from_path(input_path)
        importer = FeedbackFileImporter(source=source)
        reviews = importer.import_file(input_path, limit=limit_per_file)
        output_path = save_reviews(reviews, raw_dir, source)
        output_paths.append(output_path)
        manifest_entries.append(
            {
                "source": source,
                "input_path": str(input_path),
                "output_path": str(output_path),
                "review_count": len(reviews),
                "mode": "folder_import",
            }
        )

    if not manifest_entries:
        raise FileNotFoundError(f"No importable CSV, JSON, or JSONL files found in {input_dir}")

    manifest_path = save_ingestion_manifest(manifest_entries, raw_dir)
    return output_paths, manifest_path


def load_reviews(input_path: Path) -> list[Review]:
    """Load reviews from a JSONL file."""
    reviews = []
    with input_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                reviews.append(Review.model_validate_json(line))
    return reviews


def _latest_jsonl_file(input_dir: Path, prefix_exclusions: tuple[str, ...] = ()) -> Path:
    files = [
        path
        for path in input_dir.glob("*.jsonl")
        if not any(path.name.startswith(prefix) for prefix in prefix_exclusions)
    ]
    files = sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(f"No JSONL files found in {input_dir}")
    return files[0]


def _clean_for_processing(reviews: list[Review], settings: Settings) -> tuple[list[Review], dict]:
    cfg = settings.cleaning
    normalizer = TextNormalizer(remove_urls=cfg.remove_urls, remove_emojis=cfg.remove_emojis)
    deduplicator = ReviewDeduplicator(similarity_threshold=cfg.dedup_threshold)
    review_filter = ReviewFilter(min_word_count=cfg.min_word_count, language=cfg.language)

    normalized_texts = [normalizer.normalize(review.text) for review in reviews]
    filter_results = [review_filter.filter(text) for text in normalized_texts]
    passed_indices = [i for i, (passed, _) in enumerate(filter_results) if passed]
    filter_reasons = [reason for _, (passed, reason) in enumerate(filter_results) if not passed]

    kept_indices = deduplicator.deduplicate([normalized_texts[i] for i in passed_indices])
    final_indices = [passed_indices[i] for i in kept_indices]
    cleaned_reviews = [
        reviews[idx].model_copy(update={"text": normalized_texts[idx]})
        for idx in final_indices
    ]

    stats = {
        "input_count": len(reviews),
        "output_count": len(cleaned_reviews),
        "filtered_count": len(reviews) - len(passed_indices),
        "deduped_count": len(passed_indices) - len(final_indices),
        "filter_reasons": filter_reasons,
    }
    return cleaned_reviews, stats


def run_phase2_processing(
    input_path: Path | None = None,
    input_dir: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """Run Phase 2: clean raw feedback and enrich it with Google Gemini extraction."""
    root = find_project_root()
    load_dotenv(root / ".env")

    settings = load_settings(config_path)
    cfg = settings.enrichment
    if cfg.provider != "gemini":
        raise ValueError("Phase 2 is configured for Google Gemini. Set enrichment.provider=gemini.")
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for Phase 2 Google Gemini processing.")

    if input_path and input_dir:
        raise ValueError("Use either input_path or input_dir, not both.")

    if input_path is None:
        source_dir = input_dir or (root / settings.paths.raw_dir)
        input_path = _latest_jsonl_file(source_dir, prefix_exclusions=("phase",))
        logger.info("Using most recent raw file for Phase 2: %s", input_path)

    raw_reviews = load_reviews(input_path)
    cleaned_reviews, cleaning_stats = _clean_for_processing(raw_reviews, settings)

    tagger = LLMTagger(
        api_key=settings.gemini_api_key,
        model=cfg.model,
        provider="gemini",
        batch_size=cfg.batch_size,
        max_retries=cfg.max_retries,
        temperature=cfg.temperature,
    )
    extraction_results = tagger.tag_reviews([review.text for review in cleaned_reviews])

    processed_reviews = []
    for review, result in zip(cleaned_reviews, extraction_results):
        processed_reviews.append(
            review.model_copy(
                update={
                    "categories": result["categories"],
                    "sentiment": result["sentiment"],
                    "confidence": result["confidence"],
                    "theme": result.get("theme"),
                    "feature_mentioned": result.get("feature_mentioned"),
                    "user_segment_signal": result.get("user_segment_signal"),
                    "discovery_pain_point": result.get("discovery_pain_point"),
                    "representative_quote": result.get("representative_quote"),
                    "reasoning": result.get("reasoning"),
                }
            )
        )

    processed_dir = output_dir or (root / settings.paths.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    output_path = processed_dir / f"processed_{date_str}.jsonl"
    with output_path.open("w", encoding="utf-8") as f:
        for review in processed_reviews:
            f.write(review.model_dump_json() + "\n")

    stats = {
        "phase": "phase_2_gemini_processing",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "model": cfg.model,
        "provider": cfg.provider,
        "input_count": cleaning_stats["input_count"],
        "processed_count": len(processed_reviews),
        "filtered_count": cleaning_stats["filtered_count"],
        "deduped_count": cleaning_stats["deduped_count"],
    }
    manifest_path = processed_dir / f"phase2_manifest_{date_str}.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(tz=timezone.utc).isoformat(),
                **stats,
            },
            f,
            indent=2,
        )
    stats["manifest_path"] = str(manifest_path)
    logger.info("Wrote %d processed reviews to %s", len(processed_reviews), output_path)
    return output_path, stats


def run_cleaning(
    input_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """
    Run the cleaning pipeline on raw reviews.

    Args:
        input_path: Path to raw JSONL file. If None, uses the most recent file in raw_dir.
        config_path: Path to settings.yaml.
        output_dir: Output directory override.

    Returns:
        Tuple of (output_path, stats) where stats contains filtering statistics.
    """
    root = find_project_root()
    load_dotenv(root / ".env")

    settings = load_settings(config_path)
    cfg = settings.cleaning

    # Determine input file
    if input_path is None:
        raw_dir = root / settings.paths.raw_dir
        raw_files = sorted(raw_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not raw_files:
            raise FileNotFoundError(f"No raw JSONL files found in {raw_dir}")
        input_path = raw_files[0]
        logger.info("Using most recent raw file: %s", input_path)

    # Load raw reviews
    logger.info("Loading reviews from %s", input_path)
    raw_reviews = load_reviews(input_path)
    logger.info("Loaded %d raw reviews", len(raw_reviews))

    # Initialize cleaning components
    normalizer = TextNormalizer(remove_urls=cfg.remove_urls, remove_emojis=cfg.remove_emojis)
    deduplicator = ReviewDeduplicator(similarity_threshold=cfg.dedup_threshold)
    filter = ReviewFilter(min_word_count=cfg.min_word_count, language=cfg.language)

    # Step 1: Normalize text
    logger.info("Normalizing text...")
    normalized_texts = [normalizer.normalize(review.text) for review in raw_reviews]

    # Step 2: Filter reviews
    logger.info("Filtering reviews...")
    filter_results = [filter.filter(text) for text in normalized_texts]
    passed_filter_indices = [i for i, (passed, _) in enumerate(filter_results) if passed]
    filter_reasons = [reason for i, (passed, reason) in enumerate(filter_results) if not passed]

    logger.info("Passed filter: %d/%d reviews", len(passed_filter_indices), len(raw_reviews))

    # Step 3: Deduplicate
    logger.info("Deduplicating reviews...")
    kept_indices = deduplicator.deduplicate(
        [normalized_texts[i] for i in passed_filter_indices]
    )
    final_indices = [passed_filter_indices[i] for i in kept_indices]

    logger.info("After deduplication: %d reviews", len(final_indices))

    # Create cleaned reviews
    cleaned_reviews = []
    for idx in final_indices:
        review = raw_reviews[idx]
        cleaned_review = review.model_copy(update={"text": normalized_texts[idx]})
        cleaned_reviews.append(cleaned_review)

    # Save cleaned reviews
    clean_dir = output_dir or (root / settings.paths.clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    output_path = clean_dir / f"clean_{date_str}.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for review in cleaned_reviews:
            f.write(review.model_dump_json() + "\n")

    logger.info("Wrote %d cleaned reviews to %s", len(cleaned_reviews), output_path)

    # Save statistics
    stats = {
        "input_count": len(raw_reviews),
        "output_count": len(cleaned_reviews),
        "filtered_count": len(raw_reviews) - len(passed_filter_indices),
        "deduped_count": len(passed_filter_indices) - len(final_indices),
        "filter_reasons": filter_reasons,
    }

    stats_path = clean_dir / f"clean_stats_{date_str}.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("Saved statistics to %s", stats_path)

    return output_path, stats


def run_tagging(
    input_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """
    Run Google Gemini categorization on cleaned reviews.

    Args:
        input_path: Path to cleaned JSONL file. If None, uses the most recent file in clean_dir.
        config_path: Path to settings.yaml.
        output_dir: Output directory override.

    Returns:
        Tuple of (output_path, stats) where stats contains tagging statistics.
    """
    root = find_project_root()
    load_dotenv(root / ".env")

    settings = load_settings(config_path)
    cfg = settings.enrichment

    # Determine input file
    if input_path is None:
        clean_dir = root / settings.paths.clean_dir
        clean_files = sorted(clean_dir.glob("clean_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not clean_files:
            raise FileNotFoundError(f"No clean JSONL files found in {clean_dir}")
        input_path = clean_files[0]
        logger.info("Using most recent clean file: %s", input_path)

    # Load cleaned reviews
    logger.info("Loading reviews from %s", input_path)
    reviews = load_reviews(input_path)
    logger.info("Loaded %d reviews", len(reviews))

    # Initialize tagger
    tagger = LLMTagger(
        api_key=settings.gemini_api_key if cfg.provider == "gemini" else settings.openai_api_key,
        model=cfg.model,
        provider=cfg.provider,
        batch_size=cfg.batch_size,
        max_retries=cfg.max_retries,
        temperature=cfg.temperature,
    )

    # Tag reviews
    logger.info("Tagging reviews with %s...", cfg.provider)
    review_texts = [review.text for review in reviews]
    tagging_results = tagger.tag_reviews(review_texts)

    # Attach tags to reviews
    for review, result in zip(reviews, tagging_results):
        review.categories = result["categories"]
        review.sentiment = result["sentiment"]
        review.confidence = result["confidence"]

    # Save tagged reviews
    tagged_dir = output_dir or (root / settings.paths.tagged_dir)
    tagged_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    output_path = tagged_dir / f"tagged_{date_str}.jsonl"

    with output_path.open("w", encoding="utf-8") as f:
        for review in reviews:
            f.write(review.model_dump_json() + "\n")

    logger.info("Wrote %d tagged reviews to %s", len(reviews), output_path)

    # Calculate statistics
    category_counts = {}
    sentiment_counts = {}
    for review in reviews:
        for cat in review.categories:
            category_counts[cat] = category_counts.get(cat, 0) + 1
        if review.sentiment:
            sentiment_counts[review.sentiment] = sentiment_counts.get(review.sentiment, 0) + 1

    stats = {
        "input_count": len(reviews),
        "output_count": len(reviews),
        "category_distribution": category_counts,
        "sentiment_distribution": sentiment_counts,
    }

    # Save statistics
    stats_path = tagged_dir / f"tag_distribution_{date_str}.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logger.info("Saved statistics to %s", stats_path)

    return output_path, stats


def run_clustering(
    input_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """
    Run clustering on tagged reviews.

    Args:
        input_path: Path to tagged JSONL file. If None, uses the most recent file in tagged_dir.
        config_path: Path to settings.yaml.
        output_dir: Output directory override.

    Returns:
        Tuple of (output_path, stats) where stats contains clustering statistics.
    """
    root = find_project_root()
    load_dotenv(root / ".env")

    settings = load_settings(config_path)
    cfg = settings.clustering

    # Determine input file
    if input_path is None:
        tagged_dir = root / settings.paths.tagged_dir
        tagged_files = sorted(tagged_dir.glob("tagged_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not tagged_files:
            raise FileNotFoundError(f"No tagged JSONL files found in {tagged_dir}")
        input_path = tagged_files[0]
        logger.info("Using most recent tagged file: %s", input_path)

    # Load tagged reviews
    logger.info("Loading reviews from %s", input_path)
    reviews = load_reviews(input_path)
    logger.info("Loaded %d reviews", len(reviews))

    # Generate embeddings
    logger.info("Generating embeddings...")
    embedder = TextEmbedder(
        api_key=settings.openai_api_key,
        model=cfg.embedding_model,
    )
    review_texts = [review.text for review in reviews]
    embeddings = embedder.embed_texts(review_texts)

    # Attach embeddings to reviews
    for review, embedding in zip(reviews, embeddings):
        review.embedding = embedding

    # Cluster embeddings
    logger.info("Clustering reviews...")
    clusterer = ReviewClusterer(
        algorithm=cfg.algorithm,
        min_cluster_size=cfg.min_cluster_size,
    )
    cluster_labels = clusterer.cluster(embeddings)

    # Attach cluster IDs to reviews
    for review, label in zip(reviews, cluster_labels):
        review.cluster_id = label

    # Group reviews by cluster
    clusters: dict[int, list[str]] = {}
    for review, label in zip(reviews, cluster_labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(review.text)

    # Generate cluster summaries
    logger.info("Generating cluster summaries...")
    summarizer = ClusterSummarizer(
        api_key=settings.openai_api_key,
        top_n=cfg.summary_top_n,
    )
    cluster_summaries = summarizer.summarize_clusters(clusters)

    # Save clustered reviews
    clusters_dir = output_dir or (root / settings.paths.clusters_dir)
    clusters_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    
    # Save reviews with cluster assignments
    output_path = clusters_dir / f"cluster_assignments_{date_str}.jsonl"
    with output_path.open("w", encoding="utf-8") as f:
        for review in reviews:
            f.write(review.model_dump_json() + "\n")

    logger.info("Wrote %d clustered reviews to %s", len(reviews), output_path)

    # Save cluster definitions
    clusters_path = clusters_dir / f"clusters_{date_str}.json"
    with clusters_path.open("w", encoding="utf-8") as f:
        json.dump(cluster_summaries, f, indent=2)

    logger.info("Saved cluster definitions to %s", clusters_path)

    # Calculate statistics
    stats = {
        "input_count": len(reviews),
        "num_clusters": len([c for c in clusters.keys() if c != -1]),
        "noise_count": len(clusters.get(-1, [])),
        "cluster_sizes": {cid: len(revs) for cid, revs in clusters.items()},
    }

    return output_path, stats


def load_clusters(input_path: Path) -> dict[int, dict]:
    """Load cluster summaries and normalize JSON object keys back to integers when possible."""
    with input_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    clusters = {}
    for key, value in raw.items():
        try:
            clusters[int(key)] = value
        except (TypeError, ValueError):
            clusters[key] = value
    return clusters




def run_reporting(
    input_path: Path | None = None,
    clusters_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """
    Generate PM reports and exports from clustered reviews.

    Args:
        input_path: Path to clustered JSONL file. If None, uses most recent in clusters_dir.
        clusters_path: Path to cluster definitions JSON. If None, uses most recent in clusters_dir.
        config_path: Path to settings.yaml.
        output_dir: Output directory override.

    Returns:
        Tuple of (report_path, stats) where stats contains export information.
    """
    root = find_project_root()
    load_dotenv(root / ".env")

    settings = load_settings(config_path)
    cfg = settings.reporting

    # Determine input file
    if input_path is None:
        clusters_dir = root / settings.paths.clusters_dir
        cluster_files = sorted(clusters_dir.glob("cluster_assignments_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not cluster_files:
            raise FileNotFoundError(f"No clustered JSONL files found in {clusters_dir}")
        input_path = cluster_files[0]
        logger.info("Using most recent clustered file: %s", input_path)

    # Determine clusters file
    if clusters_path is None:
        clusters_dir = root / settings.paths.clusters_dir
        cluster_def_files = sorted(clusters_dir.glob("clusters_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if cluster_def_files:
            clusters_path = cluster_def_files[0]
            logger.info("Using cluster definitions: %s", clusters_path)

    # Load clustered reviews
    logger.info("Loading reviews from %s", input_path)
    reviews = load_reviews(input_path)
    logger.info("Loaded %d reviews", len(reviews))

    # Load cluster definitions
    clusters = {}
    if clusters_path and clusters_path.exists():
        with clusters_path.open(encoding="utf-8") as f:
            clusters = json.load(f)
        logger.info("Loaded %d cluster definitions", len(clusters))

    # Calculate category stats from reviews
    category_counts = {}
    sentiment_counts = {}
    for review in reviews:
        for cat in review.categories:
            category_counts[cat] = category_counts.get(cat, 0) + 1
        if review.sentiment:
            sentiment_counts[review.sentiment] = sentiment_counts.get(review.sentiment, 0) + 1

    category_stats = {
        "category_distribution": category_counts,
        "sentiment_distribution": sentiment_counts,
    }

    # Initialize exporter and report builder
    exporter = DataExporter()
    report_builder = ReportBuilder()

    reports_dir = output_dir or (root / settings.paths.reports_dir)
    exports_dir = output_dir or (root / settings.paths.exports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    exports_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")

    report_path = None
    export_paths = []

    # Generate markdown report
    if cfg.generate_markdown:
        logger.info("Generating markdown report...")
        report_path = reports_dir / f"pm_report_{date_str}.md"
        report_builder.build_report(reviews, clusters, category_stats, report_path)
        logger.info("Generated report: %s", report_path)

    # Export CSV
    if cfg.export_csv:
        logger.info("Exporting CSV...")
        csv_path = exports_dir / f"reviews_{date_str}.csv"
        exporter.export_csv(reviews, csv_path)
        export_paths.append(str(csv_path))

    # Export JSON
    if cfg.export_json:
        logger.info("Exporting JSON...")
        json_path = exports_dir / f"reviews_{date_str}.json"
        exporter.export_json(reviews, json_path)
        export_paths.append(str(json_path))

        # Export clusters JSON
        if clusters:
            clusters_export_path = exports_dir / f"clusters_{date_str}.json"
            exporter.export_clusters_json(clusters, clusters_export_path)
            export_paths.append(str(clusters_export_path))

    stats = {
        "input_count": len(reviews),
        "num_clusters": len(clusters),
        "report_path": str(report_path) if report_path else None,
        "export_paths": export_paths,
    }

    return report_path or export_paths[0] if export_paths else None, stats

def run_insight_report(
    input_path: Path | None = None,
    clusters_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """Generate a PM-facing report answering discovery and recommendation questions."""
    root = find_project_root()
    settings = load_settings(config_path)

    if input_path is None:
        tagged_dir = root / settings.paths.tagged_dir
        candidates = [
            *tagged_dir.glob("tagged_*.jsonl"),
            *(root / settings.paths.clusters_dir).glob("cluster_assignments_*.jsonl"),
        ]
        candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError("No tagged or clustered JSONL files found for insight reporting")
        input_path = candidates[0]
        logger.info("Using most recent insight input file: %s", input_path)

    if clusters_path is None:
        clusters_dir = root / settings.paths.clusters_dir
        cluster_files = sorted(clusters_dir.glob("clusters_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        clusters_path = cluster_files[0] if cluster_files else None

    reviews = load_reviews(input_path)
    clusters = load_clusters(clusters_path) if clusters_path else {}
    analyzer = InsightAnalyzer()
    answers = analyzer.answer_discovery_questions(reviews, clusters)
    segment_breakdown = analyzer.segment_breakdown(reviews)
    markdown = build_insight_markdown(answers, segment_breakdown)

    reports_dir = output_dir or (root / settings.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    output_path = reports_dir / f"discovery_insights_{date_str}.md"
    output_path.write_text(markdown, encoding="utf-8")

    stats = {
        "input_count": len(reviews),
        "questions_answered": len(answers),
        "segments": segment_breakdown,
    }
    return output_path, stats


def run_phase3_synthesis(
    input_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, dict]:
    """Run Phase 3: synthesize Gemini-processed reviews into PM-ready outputs."""
    root = find_project_root()
    settings = load_settings(config_path)

    if input_path is None:
        processed_dir = root / settings.paths.processed_dir
        input_path = _latest_jsonl_file(processed_dir)
        logger.info("Using most recent processed file for Phase 3: %s", input_path)

    reviews = load_reviews(input_path)
    builder = SynthesisBuilder()
    synthesis = builder.build(reviews)

    reports_dir = output_dir or (root / settings.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")

    markdown_path = reports_dir / f"phase3_synthesis_{date_str}.md"
    json_path = reports_dir / f"phase3_synthesis_{date_str}.json"
    rag_path = reports_dir / f"rag_ready_records_{date_str}.jsonl"

    markdown_path.write_text(builder.to_markdown(synthesis), encoding="utf-8")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(synthesis, f, indent=2, ensure_ascii=False)
    with rag_path.open("w", encoding="utf-8") as f:
        for record in synthesis["rag_ready_records"]:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    stats = {
        "phase": "phase_3_synthesis",
        "input_path": str(input_path),
        "markdown_path": str(markdown_path),
        "json_path": str(json_path),
        "rag_path": str(rag_path),
        "review_count": synthesis["summary"]["review_count"],
        "theme_count": synthesis["summary"]["theme_count"],
    }
    logger.info("Wrote Phase 3 synthesis to %s", markdown_path)
    return markdown_path, stats


def run_phase4_rag_query(
    question: str,
    input_path: Path | None = None,
    config_path: Path | None = None,
    output_dir: Path | None = None,
    top_k: int = 5,
) -> tuple[Path, dict]:
    """Run Phase 4: answer an analyst question from RAG-ready records."""
    root = find_project_root()
    settings = load_settings(config_path)

    if input_path is None:
        reports_dir = root / settings.paths.reports_dir
        input_path = _latest_jsonl_file(reports_dir)
        logger.info("Using most recent RAG-ready records file: %s", input_path)

    index = ReviewRAGIndex.from_jsonl(input_path)
    result = index.answer(question, top_k=top_k)

    reports_dir = output_dir or (root / settings.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(tz=timezone.utc).strftime("%Y%m%d")
    answer_path = reports_dir / f"phase4_rag_answer_{date_str}.md"
    json_path = reports_dir / f"phase4_rag_answer_{date_str}.json"

    answer_path.write_text(index.answer_markdown(result), encoding="utf-8")
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    stats = {
        "phase": "phase_4_rag_query",
        "input_path": str(input_path),
        "answer_path": str(answer_path),
        "json_path": str(json_path),
        "question": question,
        "evidence_count": len(result["evidence"]),
    }
    logger.info("Wrote Phase 4 RAG answer to %s", answer_path)
    return answer_path, stats
