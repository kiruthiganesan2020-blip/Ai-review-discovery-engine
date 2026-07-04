from __future__ import annotations

import csv
import json
from pathlib import Path

from review_intelligence.ingestion.importer import FeedbackFileImporter, infer_source_from_path
from review_intelligence.models.review import Review
from review_intelligence.pipeline.runner import (
    run_feedback_folder_import,
    run_feedback_import,
    run_insight_report,
    run_phase3_synthesis,
    run_phase4_rag_query,
)
from review_intelligence.reporting.rag import ReviewRAGIndex
from review_intelligence.reporting.insights import InsightAnalyzer


def test_feedback_file_importer_reads_csv_exports(tmp_path: Path) -> None:
    input_path = tmp_path / "reddit.csv"
    with input_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "body", "author", "created_at", "subreddit"])
        writer.writeheader()
        writer.writerow(
            {
                "id": "r1",
                "body": "Discover Weekly keeps giving me the same songs every week.",
                "author": "listener42",
                "created_at": "2024-01-05T12:00:00Z",
                "subreddit": "spotify",
            }
        )

    importer = FeedbackFileImporter(source="reddit", text_field="body", source_id_field="id")
    reviews = importer.import_file(input_path)

    assert len(reviews) == 1
    assert reviews[0].source == "reddit"
    assert reviews[0].source_id == "r1"
    assert reviews[0].author == "listener42"
    assert reviews[0].metadata["subreddit"] == "spotify"


def test_run_feedback_import_writes_raw_jsonl(tmp_path: Path) -> None:
    input_path = tmp_path / "app_store.json"
    input_path.write_text(
        json.dumps(
            [
                {
                    "review_id": "a1",
                    "review": "I wish recommendations had a novelty slider.",
                    "rating": 3,
                }
            ]
        ),
        encoding="utf-8",
    )

    output = run_feedback_import(
        source="app_store",
        input_path=input_path,
        text_field="review",
        source_id_field="review_id",
        output_dir=tmp_path / "raw",
    )

    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert "novelty slider" in content


def test_feedback_importer_uses_source_field_presets(tmp_path: Path) -> None:
    input_path = tmp_path / "reddit_export.jsonl"
    input_path.write_text(
        json.dumps({"id": "r1", "body": "Radio recommendations keep repeating old songs."}) + "\n",
        encoding="utf-8",
    )

    importer = FeedbackFileImporter(source="reddit")
    reviews = importer.import_file(input_path)

    assert reviews[0].text == "Radio recommendations keep repeating old songs."
    assert reviews[0].source_id == "r1"
    assert infer_source_from_path(input_path) == "reddit"


def test_run_feedback_folder_import_writes_manifest(tmp_path: Path) -> None:
    imports_dir = tmp_path / "imports"
    imports_dir.mkdir()
    (imports_dir / "reddit.jsonl").write_text(
        json.dumps({"id": "r1", "body": "Discover Weekly repeats the same songs."}) + "\n",
        encoding="utf-8",
    )
    (imports_dir / "app_store.json").write_text(
        json.dumps([{"review_id": "a1", "review": "I need better discovery controls."}]),
        encoding="utf-8",
    )

    outputs, manifest = run_feedback_folder_import(
        input_dir=imports_dir,
        output_dir=tmp_path / "raw",
    )

    assert len(outputs) == 2
    assert manifest.exists()
    manifest_text = manifest.read_text(encoding="utf-8")
    assert "phase_1_collection" in manifest_text
    assert "reddit" in manifest_text
    assert "app_store" in manifest_text


def test_insight_analyzer_answers_discovery_questions() -> None:
    reviews = [
        Review(
            id="1",
            source="play_store",
            source_id="1",
            text="Discover Weekly repeats the same songs and I cannot find new music.",
            categories=["discovery_friction", "playlist_fatigue"],
            sentiment="negative",
            cluster_id=2,
        ),
        Review(
            id="2",
            source="reddit",
            source_id="2",
            text="Premium user here: I wish Spotify had a mood and novelty control.",
            categories=["feature_request", "habit_locking"],
            sentiment="mixed",
            cluster_id=3,
        ),
    ]
    clusters = {
        2: {"label": "Repeating Discovery Mixes", "description": "Discovery surfaces feel stale."},
        3: {"label": "Control Novelty Level", "description": "Users want to steer novelty."},
    }

    analyzer = InsightAnalyzer()
    answers = analyzer.answer_discovery_questions(reviews, clusters)
    segments = analyzer.segment_breakdown(reviews)

    assert answers["discover_new_music"].evidence_count >= 1
    assert "Repeating Discovery Mixes" in answers["discover_new_music"].answer
    assert segments["premium_users"]["feature_request"] == 1


def test_run_insight_report_writes_markdown(tmp_path: Path) -> None:
    tagged_path = tmp_path / "tagged.jsonl"
    review = Review(
        id="1",
        source="community_forum",
        source_id="1",
        text="Recommendations are stale and I need better ways to discover new artists.",
        categories=["recommendation_distrust", "discovery_friction"],
        sentiment="negative",
    )
    tagged_path.write_text(review.model_dump_json() + "\n", encoding="utf-8")

    output, stats = run_insight_report(input_path=tagged_path, output_dir=tmp_path / "reports")

    assert output.exists()
    report = output.read_text(encoding="utf-8")
    assert "Why do users struggle to discover new music?" in report
    assert stats["questions_answered"] == 6


def test_run_phase3_synthesis_writes_outputs(tmp_path: Path) -> None:
    processed_path = tmp_path / "processed.jsonl"
    review = Review(
        id="1",
        source="reddit",
        source_id="r1",
        text="The algorithm keeps boxing me into the same niche genre.",
        categories=["recommendation_distrust", "habit_locking"],
        sentiment="negative",
        confidence=0.9,
        theme="Algorithmic taste lock-in",
        user_segment_signal="niche_listener",
        representative_quote="boxing me into the same niche genre",
    )
    processed_path.write_text(review.model_dump_json() + "\n", encoding="utf-8")

    output, stats = run_phase3_synthesis(input_path=processed_path, output_dir=tmp_path / "reports")

    assert output.exists()
    assert "Theme Dashboard" in output.read_text(encoding="utf-8")
    assert stats["theme_count"] == 1
    assert list((tmp_path / "reports").glob("rag_ready_records_*.jsonl"))


def test_phase4_rag_query_returns_grounded_evidence(tmp_path: Path) -> None:
    rag_path = tmp_path / "rag.jsonl"
    rag_path.write_text(
        json.dumps(
            {
                "id": "r1",
                "source": "reddit",
                "source_id": "r1",
                "theme": "Algorithmic taste lock-in",
                "categories": ["recommendation_distrust"],
                "sentiment": "negative",
                "segment": "niche_listener",
                "quote": "the algorithm keeps boxing me into the same micro-genre",
                "text": "I use Spotify every day but the algorithm keeps boxing me into the same micro-genre.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    index = ReviewRAGIndex.from_jsonl(rag_path)
    answer = index.answer("Why do niche listeners feel boxed in?", top_k=1)
    output, stats = run_phase4_rag_query(
        question="Why do niche listeners feel boxed in?",
        input_path=rag_path,
        output_dir=tmp_path / "reports",
        top_k=1,
    )

    assert answer["evidence"][0]["id"] == "r1"
    assert output.exists()
    assert "Algorithmic taste lock-in" in output.read_text(encoding="utf-8")
    assert stats["evidence_count"] == 1
