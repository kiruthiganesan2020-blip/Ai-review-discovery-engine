# Spotify Review Intelligence System

## Context

This is a product management case study focused on **music discovery and listening habits**. Spotify users frequently report difficulty finding new music and tend to replay the same tracks. To inform product decisions, we need a systematic way to understand *why*—grounded in real user feedback, not assumptions.

## Problem

User reviews and discussions across app stores and communities contain rich, unstructured signal about discovery friction, recommendation quality, playlist fatigue, and habit-forming behavior. Today, that signal is scattered, noisy, and hard to act on at scale.

**We need an AI-powered pipeline that turns raw user feedback into structured, cluster-level insights a PM can use.**

## Goals

1. **Collect** Spotify-related feedback from multiple sources (Google Play Store, Apple App Store, Reddit).
2. **Clean & standardize** text data for consistent downstream analysis.
3. **Classify** each review with an LLM into meaningful product categories, such as:
   - Discovery friction
   - Recommendation distrust
   - Playlist fatigue
   - Habit locking (repeating the same songs)
   - Feature requests
4. **Cluster** similar feedback to surface recurring patterns and themes.
5. **Output** structured insights suitable for product prioritization and roadmap decisions.

## Technical Approach

Build a **production-like Python pipeline** that is modular, testable, and extensible—not a one-off notebook script.

### Architecture principles

- Clear separation of concerns: ingestion → cleaning → enrichment (LLM tagging) → clustering → reporting
- Source-specific scrapers with a shared data model
- Config-driven settings (API keys, source URLs, model choice)
- Logging, error handling, and reproducible outputs (CSV/JSON + summary reports)

### Initial scope

**Phase 1:** Google Play Store review scraper module  
**Phase 2:** Data cleaning & normalization layer  
**Phase 3:** LLM-based categorization  
**Phase 4:** Clustering & insight generation  

## Deliverables

| Deliverable | Description |
|---|---|
| Project scaffold | Python package layout, dependencies, config, README |
| Play Store scraper | First ingestion module, production-quality and modular |
| Pipeline modules | Cleaning, LLM tagging, clustering (subsequent phases) |
| Structured output | Tagged reviews + cluster summaries for PM use |

## Working agreement

- Propose appropriate libraries and architecture before implementation.
- Build step by step, starting with the Play Store scraper.
- Ask clarifying questions only when blocked; otherwise proceed with sensible defaults.
- Prioritize code quality, modularity, and maintainability throughout.
