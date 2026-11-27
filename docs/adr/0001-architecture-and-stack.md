# ADR 0001: Architecture and stack

Status: accepted (LLM hosting partly superseded by ADR 0002)

## Decision
- Modular monolith: one FastAPI process, packages with clear boundaries. No microservices.
- SQLite (via SQLAlchemy, added in Phase 1) instead of PostgreSQL: zero setup for a
  single-user local tool; can switch later.
- ChromaDB for vectors, Tree-sitter for structure, Ollama for local LLM and embeddings.
- Python-only code analysis for the MVP.
- CLI/API first; a minimal UI once question answering works.
- Default model is small (qwen2.5-coder:3b) so it runs on a 16 GB CPU-only laptop.
  Configurable via CODESENSE_LLM_MODEL. Verify model licenses when changing it.

## Why
Structure (Tree-sitter + relational tables) gives exact answers for callers and
dependencies. Embeddings give fuzzy recall for "where is X". The LLM only explains
what retrieval found, and citations are verified against real code.

## Constraints
No paid APIs or SaaS. Local-first. No secrets in code.
