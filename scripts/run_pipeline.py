#!/usr/bin/env python3
"""CLI entry point for the Spotify Review Intelligence pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from review_intelligence.config.settings import find_project_root
from review_intelligence.pipeline.runner import (
    run_cleaning,
    run_clustering,
    run_feedback_folder_import,
    run_feedback_import,
    run_insight_report,
    run_phase2_processing,
    run_phase3_synthesis,
    run_phase4_rag_query,
    run_play_store_ingestion,
    run_reporting,
    run_tagging,
)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Spotify Review Intelligence pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Scrape or import feedback from a source")
    ingest.add_argument(
        "--source",
        choices=["play_store", "app_store", "reddit", "community_forum", "social_media"],
        default="play_store",
    )
    ingest.add_argument("--input", type=Path, default=None, help="CSV, JSON, or JSONL export for non-Play Store sources")
    ingest.add_argument("--text-field", default=None, help="Text field name for imported exports (default: source preset)")
    ingest.add_argument("--source-id-field", default=None, help="ID field name for imported exports (default: source preset)")
    ingest.add_argument("--limit", type=int, default=None, help="Max reviews to fetch")
    ingest.add_argument("--sort", choices=["newest", "most_relevant", "rating"], default=None)
    ingest.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    ingest.add_argument("--output", type=Path, default=None, help="Output directory override")

    ingest_folder = subparsers.add_parser("ingest-folder", help="Import all feedback exports from a folder")
    ingest_folder.add_argument("--input-dir", type=Path, required=True, help="Folder containing source-named CSV/JSON/JSONL files")
    ingest_folder.add_argument("--limit-per-file", type=int, default=None, help="Max rows to import from each file")
    ingest_folder.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    ingest_folder.add_argument("--output", type=Path, default=None, help="Output directory override")

    process = subparsers.add_parser("process", help="Run Phase 2 Google Gemini processing on raw reviews")
    process.add_argument("--input", type=Path, default=None, help="Raw JSONL input (default: most recent raw file)")
    process.add_argument("--input-dir", type=Path, default=None, help="Directory to search for latest raw JSONL")
    process.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    process.add_argument("--output", type=Path, default=None, help="Output directory override")

    synthesize = subparsers.add_parser("synthesize", help="Run Phase 3 synthesis on Gemini-processed reviews")
    synthesize.add_argument("--input", type=Path, default=None, help="Processed JSONL input (default: most recent processed file)")
    synthesize.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    synthesize.add_argument("--output", type=Path, default=None, help="Output directory override")

    ask = subparsers.add_parser("ask", help="Run Phase 4 RAG analyst Q&A over review records")
    ask.add_argument("question", help="Question to ask the review corpus")
    ask.add_argument("--input", type=Path, default=None, help="RAG-ready JSONL input (default: most recent reports JSONL)")
    ask.add_argument("--top-k", type=int, default=5, help="Number of evidence records to retrieve")
    ask.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    ask.add_argument("--output", type=Path, default=None, help="Output directory override")

    clean = subparsers.add_parser("clean", help="Clean and normalize raw reviews")
    clean.add_argument("--input", type=Path, default=None, help="Input JSONL file (default: most recent in raw/)")
    clean.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    clean.add_argument("--output", type=Path, default=None, help="Output directory override")

    tag = subparsers.add_parser("tag", help="Tag reviews with Google Gemini categories and sentiment")
    tag.add_argument("--input", type=Path, default=None, help="Input JSONL file (default: most recent in clean/)")
    tag.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    tag.add_argument("--output", type=Path, default=None, help="Output directory override")

    cluster = subparsers.add_parser("cluster", help="Cluster tagged reviews and generate summaries")
    cluster.add_argument("--input", type=Path, default=None, help="Input JSONL file (default: most recent in tagged/)")
    cluster.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    cluster.add_argument("--output", type=Path, default=None, help="Output directory override")

    report = subparsers.add_parser("report", help="Answer PM discovery questions from tagged or clustered reviews")
    report.add_argument("--input", type=Path, default=None, help="Tagged or clustered JSONL input")
    report.add_argument("--clusters", type=Path, default=None, help="Cluster summary JSON input")
    report.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    report.add_argument("--output", type=Path, default=None, help="Output directory override")

    export = subparsers.add_parser("export", help="Generate PM reports and exports from clustered reviews")
    export.add_argument("--input", type=Path, default=None, help="Clustered JSONL input")
    export.add_argument("--clusters", type=Path, default=None, help="Cluster summary JSON input")
    export.add_argument("--config", type=Path, default=None, help="Path to settings.yaml")
    export.add_argument("--output", type=Path, default=None, help="Output directory override")

    args = parser.parse_args()

    if args.command == "ingest":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        if args.source == "play_store":
            output = run_play_store_ingestion(
                limit=args.limit,
                sort=args.sort,
                config_path=args.config,
                output_dir=args.output,
            )
        else:
            if args.input is None:
                raise SystemExit("--input is required when ingesting exported feedback sources")
            output = run_feedback_import(
                source=args.source,
                input_path=args.input,
                text_field=args.text_field,
                source_id_field=args.source_id_field,
                limit=args.limit,
                config_path=args.config,
                output_dir=args.output,
            )
        print(f"Done. Output: {output}")

    elif args.command == "clean":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_cleaning(
            input_path=args.input,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")

    elif args.command == "process":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_phase2_processing(
            input_path=args.input,
            input_dir=args.input_dir,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")

    elif args.command == "ingest-folder":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        outputs, manifest = run_feedback_folder_import(
            input_dir=args.input_dir,
            limit_per_file=args.limit_per_file,
            config_path=args.config,
            output_dir=args.output,
        )
        print("Done.")
        print(f"Manifest: {manifest}")
        for output in outputs:
            print(f"Output: {output}")

    elif args.command == "synthesize":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_phase3_synthesis(
            input_path=args.input,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")

    elif args.command == "ask":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_phase4_rag_query(
            question=args.question,
            input_path=args.input,
            config_path=args.config,
            output_dir=args.output,
            top_k=args.top_k,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")

    elif args.command == "tag":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_tagging(
            input_path=args.input,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")

    elif args.command == "cluster":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_clustering(
            input_path=args.input,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")

    elif args.command == "report":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_insight_report(
            input_path=args.input,
            clusters_path=args.clusters,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")




    elif args.command == "export":
        root = find_project_root()
        if root != Path.cwd().resolve():
            import os

            os.chdir(root)

        output, stats = run_reporting(
            input_path=args.input,
            clusters_path=args.clusters,
            config_path=args.config,
            output_dir=args.output,
        )
        print(f"Done. Output: {output}")
        print(f"Stats: {stats}")
if __name__ == "__main__":
    main()
