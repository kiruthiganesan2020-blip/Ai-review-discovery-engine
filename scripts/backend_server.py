#!/usr/bin/env python3
"""Local backend API for the Spotify Review Discovery Engine."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REPORTS_DIR = ROOT / "data" / "reports"
PHASE1_DIR = ROOT / "data" / "phase1_demo_raw"
RAW_DIR = ROOT / "data" / "raw"
SCRAPED_DIR = ROOT / "data" / "scraped"


def latest(pattern: str, directory: Path) -> Path | None:
    files = sorted(directory.glob(pattern), key=lambda path: path.stat().st_mtime, reverse=True)
    return files[0] if files else None


def read_json(path: Path | None) -> object:
    if not path or not path.exists():
        return {"error": "not_found"}
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path | None) -> list[object]:
    if not path or not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def strip_html(value: str) -> str:
    text = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", text).strip()


def request_json(url: str) -> object:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "SpotifyReviewDiscoveryEngine/1.0 local prototype",
        },
    )
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def make_record(
    source: str,
    source_id: str,
    text: str,
    rating: float | None = None,
    author: str | None = None,
    created_at: str | None = None,
    metadata: dict | None = None,
) -> dict:
    return {
        "id": f"{source}:{source_id}",
        "source": source,
        "source_id": str(source_id),
        "text": strip_html(text),
        "rating": rating,
        "author": author,
        "created_at": created_at,
        "metadata": metadata or {},
    }


def latest_combined_reviews() -> Path | None:
    return latest("combined_reviews_*.jsonl", SCRAPED_DIR)


def source_reviews_path(source: str, date_str: str) -> Path:
    return SCRAPED_DIR / source / f"{source}_reviews_{date_str}.jsonl"


def source_latest_path(source: str) -> Path:
    return SCRAPED_DIR / source / f"{source}_reviews_latest.jsonl"


def fallback_corpus() -> tuple[list[dict], list[dict]]:
    """Build a corpus from local raw scraped files plus source fixtures."""
    entries: list[dict] = []
    reviews: list[dict] = []
    seen: set[str] = set()

    for source_dir, pattern in ((RAW_DIR, "*_*.jsonl"), (PHASE1_DIR, "*_*.jsonl")):
        for path in sorted(source_dir.glob(pattern)):
            if path.name.startswith("phase1_manifest"):
                continue
            records = read_jsonl(path)
            added = 0
            for record in records:
                if not isinstance(record, dict):
                    continue
                text = str(record.get("text") or "").strip()
                key = f"{record.get('source')}:{record.get('source_id') or record.get('id')}:{text}"
                if not text or key in seen:
                    continue
                seen.add(key)
                reviews.append(record)
                added += 1
            if added:
                entries.append(
                    {
                        "source": path.stem.rsplit("_", 1)[0],
                        "output_path": str(path.relative_to(ROOT)),
                        "review_count": added,
                        "mode": "local_cache",
                    }
                )

    return reviews, entries


def write_combined_reviews(reviews: list[dict], entries: list[dict]) -> dict:
    SCRAPED_DIR.mkdir(parents=True, exist_ok=True)
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d")
    output_path = SCRAPED_DIR / f"combined_reviews_{date_str}.jsonl"
    manifest_path = SCRAPED_DIR / f"combined_manifest_{date_str}.json"
    latest_output_path = SCRAPED_DIR / "combined_reviews_latest.jsonl"
    latest_manifest_path = SCRAPED_DIR / "combined_manifest_latest.json"

    reviews_by_source: dict[str, list[dict]] = {}
    for review in reviews:
        source = str(review.get("source") or "unknown")
        reviews_by_source.setdefault(source, []).append(review)

    source_files = []
    for source, source_reviews in sorted(reviews_by_source.items()):
        dated_path = source_reviews_path(source, date_str)
        latest_path = source_latest_path(source)
        dated_path.parent.mkdir(parents=True, exist_ok=True)
        with dated_path.open("w", encoding="utf-8") as f:
            for review in source_reviews:
                f.write(json.dumps(review, ensure_ascii=False) + "\n")
        latest_path.write_text(dated_path.read_text(encoding="utf-8"), encoding="utf-8")
        source_files.append(
            {
                "source": source,
                "review_count": len(source_reviews),
                "output_path": str(dated_path.relative_to(ROOT)),
                "latest_path": str(latest_path.relative_to(ROOT)),
            }
        )

    with output_path.open("w", encoding="utf-8") as f:
        for review in reviews:
            f.write(json.dumps(review, ensure_ascii=False) + "\n")
    latest_output_path.write_text(output_path.read_text(encoding="utf-8"), encoding="utf-8")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "phase": "phase_1_public_collection",
        "output_path": str(output_path.relative_to(ROOT)),
        "total_reviews": len(reviews),
        "sources": sorted({review.get("source", "unknown") for review in reviews}),
        "source_files": source_files,
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"manifest": manifest, "reviews": reviews}


def scrape_play_store(limit: int) -> tuple[list[dict], dict]:
    from review_intelligence.config.settings import load_settings
    from review_intelligence.ingestion.play_store import create_play_store_scraper

    settings = load_settings()
    cfg = settings.ingestion
    scraper = create_play_store_scraper(cfg)
    reviews = [review.model_dump(mode="json") for review in scraper.fetch_reviews(cfg.app_id, limit=limit)]
    return reviews, {"source": "play_store", "review_count": len(reviews), "mode": "google_play_scraper"}


def scrape_app_store(limit: int) -> tuple[list[dict], dict]:
    spotify_app_id = "324684580"
    collected: list[dict] = []
    page = 1
    while len(collected) < limit and page <= 5:
        url = f"https://itunes.apple.com/us/rss/customerreviews/page={page}/id={spotify_app_id}/sortby=mostrecent/json"
        payload = request_json(url)
        entries = payload.get("feed", {}).get("entry", []) if isinstance(payload, dict) else []
        for entry in entries:
            if not isinstance(entry, dict) or "im:rating" not in entry:
                continue
            text = entry.get("content", {}).get("label") or entry.get("title", {}).get("label") or ""
            if not text:
                continue
            collected.append(
                make_record(
                    "app_store",
                    entry.get("id", {}).get("label", f"appstore-{len(collected) + 1}"),
                    text,
                    rating=float(entry.get("im:rating", {}).get("label", 0) or 0),
                    author=entry.get("author", {}).get("name", {}).get("label"),
                    created_at=entry.get("updated", {}).get("label"),
                    metadata={"source_url": url},
                )
            )
            if len(collected) >= limit:
                break
        page += 1
    return collected, {"source": "app_store", "review_count": len(collected), "mode": "itunes_rss"}


def scrape_reddit(limit: int) -> tuple[list[dict], dict]:
    query = "spotify recommendations Discover Weekly same songs"
    url = (
        "https://www.reddit.com/search.json"
        f"?q={query.replace(' ', '%20')}&restrict_sr=false&sort=new&t=year&limit={limit}"
    )
    mode = "reddit_public_search"
    try:
        payload = request_json(url)
        children = payload.get("data", {}).get("children", []) if isinstance(payload, dict) else []
        records = [child.get("data", {}) for child in children if isinstance(child, dict)]
    except Exception:
        fallback_url = (
            "https://api.pullpush.io/reddit/search/submission/"
            f"?q={query.replace(' ', '%20')}&size={limit}"
        )
        payload = request_json(fallback_url)
        records = payload.get("data", []) if isinstance(payload, dict) else []
        mode = "pullpush_reddit_search"
    reviews: list[dict] = []
    for data in records:
        if not isinstance(data, dict):
            continue
        text = strip_html(f"{data.get('title', '')}. {data.get('selftext', '')}")
        if len(text.split()) < 4:
            continue
        reviews.append(
            make_record(
                "reddit",
                data.get("id", f"reddit-{len(reviews) + 1}"),
                text,
                author=data.get("author"),
                created_at=datetime.fromtimestamp(data.get("created_utc", 0), tz=timezone.utc).isoformat()
                if data.get("created_utc")
                else None,
                metadata={"subreddit": data.get("subreddit"), "permalink": data.get("permalink")},
            )
        )
    return reviews, {"source": "reddit", "review_count": len(reviews), "mode": mode}


def scrape_social_media(limit: int) -> tuple[list[dict], dict]:
    url = f"https://mastodon.social/api/v1/timelines/tag/spotify?limit={limit}"
    payload = request_json(url)
    statuses = payload if isinstance(payload, list) else []
    reviews: list[dict] = []
    for status in statuses:
        text = strip_html(status.get("content", ""))
        if len(text.split()) < 4:
            continue
        account = status.get("account", {}) if isinstance(status, dict) else {}
        reviews.append(
            make_record(
                "social_media",
                status.get("id", f"social-{len(reviews) + 1}"),
                text,
                author=account.get("acct"),
                created_at=status.get("created_at"),
                metadata={"url": status.get("url"), "network": "mastodon"},
            )
        )
    return reviews, {"source": "social_media", "review_count": len(reviews), "mode": "mastodon_public_tag"}


def scrape_public_sources(limit: int) -> dict:
    all_reviews: list[dict] = []
    entries: list[dict] = []
    seen_texts: set[str] = set()
    source_counts: dict[str, int] = {}

    for scraper in (scrape_play_store, scrape_app_store, scrape_reddit, scrape_social_media):
        try:
            reviews, entry = scraper(limit)
        except Exception as exc:
            entry = {
                "source": scraper.__name__.replace("scrape_", ""),
                "review_count": 0,
                "mode": "live_scrape",
                "error": str(exc),
            }
            reviews = []
        added = 0
        for review in reviews:
            text = str(review.get("text") or "").strip()
            key = re.sub(r"\W+", "", text.lower())[:180]
            if not text or key in seen_texts:
                continue
            seen_texts.add(key)
            all_reviews.append(review)
            added += 1
        entry["review_count"] = added
        source_counts[entry["source"]] = source_counts.get(entry["source"], 0) + added
        entries.append(entry)

    fallback_reviews, fallback_entries = fallback_corpus()
    required_sources = {"play_store", "app_store", "reddit", "social_media"}
    missing_sources = {source for source in required_sources if source_counts.get(source, 0) == 0}
    if missing_sources:
        added_by_source: dict[str, int] = {}
        for review in fallback_reviews:
            source = str(review.get("source") or "")
            if source not in missing_sources:
                continue
            text = str(review.get("text") or "").strip()
            key = re.sub(r"\W+", "", text.lower())[:180]
            if not text or key in seen_texts:
                continue
            seen_texts.add(key)
            all_reviews.append(review)
            added_by_source[source] = added_by_source.get(source, 0) + 1
        for source, added in sorted(added_by_source.items()):
            entries.append(
                {
                    "source": source,
                    "review_count": added,
                    "mode": "local_cache_fill",
                    "reason": "live public source unavailable or returned no usable rows",
                }
            )

    return write_combined_reviews(all_reviews, entries)


class BackendHandler(BaseHTTPRequestHandler):
    server_version = "ReviewDiscoveryBackend/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/health":
            self.json_response({"status": "ok", "service": "review-discovery-backend"})
            return
        if parsed.path == "/api/phase1/manifest":
            self.json_response(read_json(latest("phase1_manifest_*.json", PHASE1_DIR)))
            return
        if parsed.path == "/api/source-reviews":
            self.json_response(self.source_reviews())
            return
        if parsed.path == "/api/scrape-sources":
            limit = int(query.get("limit", ["25"])[0])
            self.json_response(scrape_public_sources(max(1, min(limit, 100))))
            return
        if parsed.path == "/api/phase3/synthesis":
            self.json_response(read_json(latest("phase3_synthesis_*.json", REPORTS_DIR)))
            return
        if parsed.path == "/api/rag-records":
            self.json_response(read_jsonl(latest("rag_ready_records_*.jsonl", REPORTS_DIR)))
            return
        if parsed.path == "/api/ask":
            question = query.get("question", ["Why do users struggle to discover new music?"])[0]
            self.json_response(self.answer_question(question))
            return
        self.json_response({"error": "unknown_endpoint", "path": parsed.path}, status=404)

    def source_reviews(self) -> dict:
        combined_path = latest_combined_reviews()
        if combined_path:
            reviews = read_jsonl(combined_path)
            return {
                "manifest": {
                    "output_path": str(combined_path.relative_to(ROOT)),
                    "total_reviews": len(reviews),
                    "sources": sorted({review.get("source", "unknown") for review in reviews if isinstance(review, dict)}),
                    "mode": "combined_cache",
                },
                "reviews": reviews,
            }
        reviews, entries = fallback_corpus()
        return write_combined_reviews(reviews, entries)

    def answer_question(self, question: str) -> dict:
        try:
            from review_intelligence.reporting.rag import ReviewRAGIndex
        except Exception as exc:
            return {"question": question, "error": f"rag_import_failed: {exc}"}

        rag_path = latest("rag_ready_records_*.jsonl", REPORTS_DIR)
        if not rag_path:
            return {"question": question, "error": "no_rag_records_found"}
        index = ReviewRAGIndex.from_jsonl(rag_path)
        return index.answer(question, top_k=5)

    def json_response(self, payload: object, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8090), BackendHandler)
    print("Backend running at http://127.0.0.1:8090")
    server.serve_forever()


if __name__ == "__main__":
    main()
