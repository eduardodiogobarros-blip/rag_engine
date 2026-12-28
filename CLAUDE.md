# CLAUDE.md — AI Coding & Review Guardrails for RAG Engine

## Project Overview
100% offline, code-aware FastAPI Retrieval-Augmented Generation (RAG) engine for multi-module Python codebases and technical PDFs powered by local Ollama models.

## Mandatory Engineering & Security Rules
1. **Offline-First Architecture:** Do not introduce external cloud APIs, telemetry, or external CDN dependencies. All inference must route through local Ollama (`127.0.0.1:11434`).
2. **Retrieval & Chunking Integrity:** Preserve function/class-level boundary chunking for `.py` files so coupled control logic is never split mid-function.
3. **DevSecOps Gate:** All changes must pass `.github/workflows/ci-devsecops.yml` (`ruff`, `bandit` SAST scan, and `pytest`) before merging.
4. **Zero Hallucination & Strict Citations:** System prompts must enforce grounded answers citing exact `[Source: filename]` tags.
