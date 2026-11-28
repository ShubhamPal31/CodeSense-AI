# Phase 3 real-model check (run on the MacBook)

The Windows machine can't run models, so everything so far was tested with a fake embedder.
This checklist runs the real thing once. Total time: about 15 minutes, most of it the first
embedding run.

## 1. Get the code and install

```bash
git pull
cd backend
python3 -m venv .venv            # skip if it already exists
source .venv/bin/activate
pip install -e ".[dev]"          # now includes ChromaDB (about 64 extra packages)
```

## 2. Run the tests (includes the 3 symlink tests that were skipped on Windows)

```bash
python -m pytest -q
```

Expected: everything passes with **0 skipped**. Note any failure.

## 3. Install Ollama and the embedding model

Install Ollama from https://ollama.com/download, start it, then:

```bash
ollama pull nomic-embed-text     # about 270 MB
ollama list                      # nomic-embed-text must be listed
```

## 4. Remove old data (the database schema changed in Phase 3)

```bash
rm -rf data/codesense.db data/chroma
```

## 5. Index this project's own code, with timing

Run from `backend/`:

```bash
time python -m app.cli index .
```

Expected: the Analysis and Index lines, then `Embeddings: N embedded, ...` with about 600
chunks. Note the total time. Then run it again; it should be fast and send nothing to Ollama:

```bash
time python -m app.cli index .
```

Expected: `Embeddings: 0 embedded, N unchanged`.

## 6. Measure search quality

```bash
python -m app.cli eval . --misses 5
```

On Windows the keyword-only baseline was:

| system | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| keyword (FTS) | 0.14 | 0.36 | 0.52 | 0.59 | 0.320 |
| keyword+symbol | 0.14 | 0.36 | 0.38 | 0.59 | 0.298 |

Now there should also be rows for `vector`, `hybrid` and `hybrid+graph(3)`.
The questions to answer: does `vector` beat keyword? Is `hybrid` better than both?
Does the graph row help at R@10?

## 7. Try a few searches by hand

```bash
python -m app.cli search . "how are stored vectors cleaned up when files are deleted"
python -m app.cli search . "where is the path checked for escaping the repo" --limit 5
python -m app.cli search . "verify_token" --mode lexical
```

Each result shows which searches found it, for example `[vector+lexical]`.

## 8. What to send back

Paste me:
1. The pytest summary line (passed / skipped / failed) and any failure text.
2. The `index` output, both runs, with the `time` results.
3. The full `eval` table (and the `--misses` list if long, just the `vector` and `hybrid` parts).
4. Any error message, exactly as printed.

## Things that might go wrong

- `Could not get a reply from Ollama`: Ollama isn't running (open the app or run `ollama serve`).
- `model ... is not installed`: run `ollama pull nomic-embed-text`.
- Embedding is slow or runs out of memory: tell me the numbers; the batch size
  (`CODESENSE_EMBEDDING_BATCH_SIZE`) and context size (`CODESENSE_EMBEDDING_NUM_CTX`) can be lowered.
  The `num_ctx` setting has never been tested against a real Ollama, so this is the most likely
  place for a surprise.
- A ChromaDB error such as "Nothing found on disk" once in a while: note when it happened.
  It appeared once on Windows in a test and could not be reproduced.
