# ADR 0003: Indexing and retrieval design

Status: accepted

## Chunking
- One chunk per function, method or class, using the symbol boundaries from Tree-sitter.
  A class chunk holds its header, docstring and method signatures only (each method is its
  own chunk). Very long symbols are split into line windows ("part" chunks).
- One "module" chunk per Python file (imports and top-level code); Markdown files are
  chunked by heading ("doc" chunks).
- Each chunk's text starts with a short header (`path | qualified name | kind`) so the
  embedding knows where the code lives. Chunk text is capped (about 6,000 characters) to stay
  inside the embedding model's context window.
- Chunk text is stored in SQLite, so results always match the cited line numbers.

## Three searches, fused
- Vector: embed the question, compare with chunk embeddings (good for meaning).
- Lexical: SQLite FTS5 over label, path and text (good for exact identifiers). The unicode61
  tokenizer splits `verify_token` into `verify` and `token`; camelCase is not split.
- Symbol-name match: a word in the question equal to a symbol name goes straight to it.
- Merge with Reciprocal Rank Fusion (rank-based, needs no score tuning).
- Optional 1-hop graph expansion: callers/callees of the top hits at high/medium
  confidence. Kept only if the evaluation shows it helps.

## Embeddings and vector store
- `nomic-embed-text` through Ollama (Apache 2.0). It needs the prefixes `search_document: `
  (chunks) and `search_query: ` (questions). The model name is stored with the index; a
  different model means a full re-index.
- ChromaDB (Apache 2.0) persisted under the data directory, with its anonymous telemetry
  disabled (local-first). We always pass our own embeddings; Chroma never computes any.
- Measured cost (ChromaDB 1.5.9, Windows, Python 3.12): installing it added 64 packages to a
  venv that had 32. A scan of the installed package metadata found none under GPL/LGPL/AGPL
  or proprietary terms; a few are MPL-2.0 (certifi, orjson, tqdm, pathspec), a file-level
  weak copyleft that is fine when used as a library. Metadata only, not a legal review.
- Reconciliation: SQLite may reuse chunk ids after deletions, so before embedding the vector
  store is compared with the database by (chunk id, owning file), not by id alone. Stale
  vectors are pruned and files whose vectors went missing are embedded again.
- Alternative considered: vectors in SQLite compared with numpy. One store and no sync
  problems, fine to ~100k chunks, but not the tool we want to learn. The vector-store code is
  kept in one small module so it can be swapped.

## Incremental indexing
Per-file keys in the `files` table decide what to redo:
- `parsed_hash`: "v<analysis version>:<content hash>" (Phase 2)
- `chunked_hash`: "c<chunker version>:<content hash>"
- `embedded_key`: "<embedding model>:<chunk key>"
A file whose key already matches is skipped. Embedding is the slow step on a CPU-only
laptop, so it is never repeated for unchanged files. Chunks are replaced per file.

## Evaluation comes with the feature
A golden set of about 25 questions about this project's own code, each with the files or
symbols a good answer must retrieve. Metrics: recall@k and MRR for vector-only, lexical-only,
hybrid, and hybrid plus graph expansion. Retrieval changes are judged by these numbers.

## Constraints
- The Windows development machine cannot run local models. Embedding code is tested with a
  fake embedder and a mocked Ollama client; embedding *quality* is judged on the MacBook.
- No schema migrations yet: after pulling a schema change, delete `backend/data/codesense.db`
  (and, once it exists, `backend/data/chroma`) and re-run `scan` and `index`.
