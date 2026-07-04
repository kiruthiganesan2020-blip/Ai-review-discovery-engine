# Part 1: AI-Powered Review Discovery Engine

## Goal

Build an AI-powered system that analyzes Spotify user feedback at scale before proposing any product solution.

The system analyzes:

- App Store reviews
- Play Store reviews
- Reddit discussions
- Community forums
- Social media conversations

## Architecture

```text
COLLECTION                         GOOGLE GEMINI AI PROCESSING              SYNTHESIS

App Store reviews                  Shared review schema                     Theme dashboard
Play Store reviews                 Cleaning and deduplication               Frequency ranking
Reddit discussions                 Gemini theme extraction                  Sentiment breakdown
Community forum posts              Gemini sentiment tagging                 Segment-to-need matrix
Social media conversations         Segment signal extraction                Evidence snippets
                                    Embedding clustering                     Discovery Q&A answers
                                    RAG-ready records
```

## Layer 1: Collection

The collection layer accepts both scraped and exported feedback.

| Source | Current Implementation | Input |
|---|---|---|
| Play Store reviews | `google-play-scraper` / Outscraper adapter | Scraped JSONL |
| App Store reviews | Generic importer | CSV, JSON, JSONL |
| Reddit discussions | Generic importer, PRAW-ready export path | CSV, JSON, JSONL |
| Community forums | Generic importer | CSV, JSON, JSONL |
| Social media conversations | Generic importer | CSV, JSON, JSONL |

Each record is normalized into one shared `Review` schema:

```text
id
source
source_id
text
rating
author
created_at
metadata
categories
sentiment
confidence
cluster_id
```

## Layer 2: Google Gemini AI Processing

Google Gemini is the LLM used for the review intelligence layer.

Gemini extracts structured fields from each review:

- Theme
- Sentiment
- Feature or product surface mentioned
- User segment signal
- Discovery pain point
- Representative evidence quote
- Confidence score

The taxonomy is focused on music discovery:

| Category | Meaning |
|---|---|
| `discovery_friction` | Users struggle to find new music |
| `recommendation_distrust` | Recommendations feel wrong, repetitive, or opaque |
| `playlist_fatigue` | Mixes, radios, or playlists feel stale |
| `habit_locking` | Users repeatedly return to familiar tracks |
| `feature_request` | Users ask for controls, filters, mood, or novelty tools |
| `ui_ux_issue` | Interface friction blocks discovery or listening |
| `other` | Feedback outside the discovery taxonomy |

The clustering layer groups semantically similar reviews to surface recurring patterns without relying only on predefined categories.

## Layer 3: Synthesis

The synthesis layer turns tagged and clustered feedback into PM-ready outputs:

- Theme dashboard ranked by frequency
- Sentiment breakdown by theme
- Segment-to-need matrix
- Representative evidence snippets
- Answers to the core discovery questions
- RAG-ready records for follow-up analyst questions

## Product Questions Answered

The engine is designed to answer:

1. Why do users struggle to discover new music?
2. What are the most common frustrations with recommendations?
3. What listening behaviors are users trying to achieve?
4. What causes users to repeatedly listen to the same content?
5. Which user segments experience different discovery challenges?
6. What unmet needs emerge consistently across reviews?

## Implementation Links

When the local server is running:

```text
Workflow tester: http://127.0.0.1:8080/app/workflow.html
Sample CSV:      http://127.0.0.1:8080/data/sample_feedback.csv
1-slide PDF:     http://127.0.0.1:8080/output/pdf/part1_review_analysis_workflow.pdf
```

## Current Implementation Status

| Component | Status |
|---|---|
| Multi-source upload workflow | Implemented |
| Play Store scraper | Implemented |
| CSV/JSON/JSONL importer | Implemented |
| Shared Review schema | Implemented |
| Cleaning and deduplication modules | Implemented |
| Gemini tagging configuration | Implemented |
| Phase 2 Gemini processing command | Implemented |
| Phase 3 synthesis command | Implemented |
| Phase 4 RAG analyst Q&A command | Implemented |
| Theme dashboard in browser workflow | Implemented |
| Segment-to-need matrix in browser workflow | Implemented |
| 1-slide architecture PDF | Implemented |

This is Part 1 only: the AI review discovery engine. It does not include user interviews, problem framing, or product design.
