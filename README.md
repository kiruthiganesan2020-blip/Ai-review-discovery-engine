# Spotify Review Intelligence System

AI-powered pipeline that collects Spotify user reviews, tags them with Google Gemini categories, and surfaces product insights.

## Phase 1 — Ingestion (implemented)

Scrapes Google Play Store reviews for `com.spotify.music` and writes normalized JSONL to `data/raw/`.

### Supported providers

| Provider | Config value | Requires |
|---|---|---|
| Outscraper (default) | `outscraper` | `OUTSCRAPER_API_KEY` in `.env` |
| google-play-scraper | `google_play_scraper` | No API key (free, unofficial) |

The same ingestion command also imports exports from other listening-feedback channels:

| Source | CLI value | Input format |
|---|---|---|
| Apple App Store | `app_store` | CSV, JSON, JSONL export |
| Reddit | `reddit` | CSV, JSON, JSONL export |
| Community forums | `community_forum` | CSV, JSON, JSONL export |
| Social media | `social_media` | CSV, JSON, JSONL export |

Set provider in `config/settings.yaml`:

```yaml
ingestion:
  play_store:
    provider: outscraper   # or google_play_scraper
```

### Setup

```bash
cd Spotify
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"
copy .env.example .env          # add your OUTSCRAPER_API_KEY
```

### Run scraper

```bash
# Default: 1000 reviews, newest first
python scripts/run_pipeline.py ingest --source play_store

# Quick test with 10 reviews
python scripts/run_pipeline.py ingest --source play_store --limit 10

# Override sort order
python scripts/run_pipeline.py ingest --source play_store --sort most_relevant
```

### Import non-store feedback

Use exports from App Store tooling, Reddit search, community platforms, social listening tools, n8n, Zapier, Perplexity, or another workflow. The importer normalizes rows into the shared `Review` schema.

```bash
python scripts/run_pipeline.py ingest --source app_store --input data/imports/app_store.csv
python scripts/run_pipeline.py ingest --source reddit --input data/imports/reddit.jsonl
python scripts/run_pipeline.py ingest --source community_forum --input data/imports/community_forum.json
python scripts/run_pipeline.py ingest --source social_media --input data/imports/social_media.jsonl
```

Import every source-named export in a folder:

```bash
python scripts/run_pipeline.py ingest-folder --input-dir data/imports
```

Run Phase 2 Google Gemini processing on raw Phase 1 output:

```bash
python scripts/run_pipeline.py process --input data/raw/play_store_YYYYMMDD.jsonl
```

Run Phase 3 synthesis on Gemini-processed output:

```bash
python scripts/run_pipeline.py synthesize --input data/processed/processed_YYYYMMDD.jsonl
```

Run Phase 4 RAG analyst Q&A on synthesis records:

```bash
python scripts/run_pipeline.py ask "Why do niche listeners feel boxed in?" --input data/reports/rag_ready_records_YYYYMMDD.jsonl
```

### Output

Reviews are saved to:

```
data/raw/play_store_YYYYMMDD.jsonl
data/raw/phase1_manifest_YYYYMMDD.json
```

The Phase 1 manifest records every imported source, input file, output file, and review count.

Phase 3 synthesis writes:

```text
data/reports/phase3_synthesis_YYYYMMDD.md
data/reports/phase3_synthesis_YYYYMMDD.json
data/reports/rag_ready_records_YYYYMMDD.jsonl
```

Phase 4 RAG Q&A writes:

```text
data/reports/phase4_rag_answer_YYYYMMDD.md
data/reports/phase4_rag_answer_YYYYMMDD.json
```

Each line is a JSON object:

```json
{
  "id": "a1b2c3...",
  "source": "play_store",
  "source_id": "123456789",
  "text": "Discover Weekly always repeats the same artists.",
  "rating": 2.0,
  "author": "Test User",
  "created_at": "2023-11-14T22:13:20+00:00",
  "metadata": {
    "review_likes": 5,
    "app_version": "8.9.0",
    "owner_answer": null
  }
}
```

### Tests

```bash
pytest
```

## Discovery insight report

After cleaning and tagging feedback, generate a PM-facing report that answers:

- Why do users struggle to discover new music?
- What are the most common frustrations with recommendations?
- What listening behaviors are users trying to achieve?
- What causes users to repeatedly listen to the same content?
- Which user segments experience different discovery challenges?
- What unmet needs emerge consistently across reviews?

```bash
python scripts/run_pipeline.py clean
python scripts/run_pipeline.py tag
python scripts/run_pipeline.py cluster
python scripts/run_pipeline.py report
```

The report is written to `data/reports/discovery_insights_YYYYMMDD.md`.

## Workflow demo link

Run the local server, then open:

```text
http://127.0.0.1:8080/app/workflow.html
```

This page lets a reviewer upload CSV, JSON, or JSONL feedback and see the review analysis workflow run in the browser: ingestion, normalization, theme tagging, clustering, and answers to the PM discovery questions.

Sample upload file:

```text
http://127.0.0.1:8080/data/sample_feedback.csv
```

### Project layout

```
src/review_intelligence/
├── config/settings.py       # YAML + env config loader
├── models/review.py         # Shared Review schema
├── ingestion/
│   ├── base.py              # BaseScraper interface
│   └── play_store.py        # Outscraper + google-play-scraper adapters
└── pipeline/runner.py       # Ingestion orchestration + JSONL writer
```

## Next phases

- **Phase 2:** Cleaning & normalization
- **Phase 3:** Google Gemini categorization
- **Phase 4:** Clustering & insight generation
- **Phase 5:** PM reporting & export

See [Architecture.md](Architecture.md) for full system design.
