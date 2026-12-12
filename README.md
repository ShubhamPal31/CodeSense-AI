# CodeSense AI

Local-first codebase intelligence. Ask questions about a repository and get answers grounded
in its source code, with file and line citations. Ask "who calls this?", "what depends on this
file?" or "what would break if I change it?" and get exact answers from the code's structure.

No paid services. Embeddings run locally through Ollama. Answers use a free-tier hosted model
(Groq by default). Decisions are recorded in [`docs/adr/`](docs/adr/).

## What it looks like

Shown on [Flask](https://github.com/pallets/flask), a project the tool was never tuned on.

**1. Index a folder.** Scanning, structure analysis, chunking and local embeddings.

![Indexing a folder](docs/images/indexed.png)

**2. Search by meaning and by words.** Each result says which searches found it.

![Hybrid search](docs/images/search.png)

**3. Ask a question.** The answer cites the code it came from, with file and line.

![A question with citations](docs/images/ask.png)

**4. Who calls this?** Exact callers from the call graph, each with its location.

![Callers of url_for](docs/images/callers.png)

**5. What would a change reach?** Affected files, how far away, and the tests to run.

![Impact of changing helpers.py](docs/images/impact.png)

## Setup

The database (`backend/data/`) and the settings file (`backend/.env`) are always found in the
`backend/` folder, whichever folder you run a command from. A `.env` in the folder you run from
overrides `backend/.env`, and environment variables override both. The commands below assume you
are in `backend/`.

### macOS

```bash
cd CodeSense-AI/backend
python3.12 -m venv .venv          # Python 3.12 or newer
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
```

### Windows (PowerShell)

```powershell
cd CodeSense-AI\backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q
```

### Optional: local embeddings and hosted answers

1. **Embeddings (Ollama).** Install Ollama, then:
   ```bash
   ollama pull nomic-embed-text
   ```
   Keep Ollama running when you index with embeddings.
2. **Answers (Groq).** Create a free key at https://console.groq.com, then:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and put your key after `CODESENSE_LLM_API_KEY=`. The file is git-ignored.
   Never commit it or paste it anywhere.

## Using the command line

```bash
python -m app.cli index <repo>              # scan, analyse, chunk, embed (--no-embed to skip embedding)
python -m app.cli search <repo> "question"  # hybrid search (keyword only without embeddings)
python -m app.cli ask <repo> "question"     # answer with citations (uses the hosted model)
python -m app.cli callers <repo> <name>     # who calls a function, method or class
python -m app.cli callees <repo> <name>     # what it calls
python -m app.cli flow <repo> <name>        # the call tree below it
python -m app.cli imports <repo> <file>     # what a file imports
python -m app.cli dependents <repo> <file>  # which files import it, directly or through others
python -m app.cli impact <repo> <name>      # what a change reaches, and the tests to run
python -m app.cli eval <repo>               # search quality on the golden questions
python -m app.cli eval-graph <repo>         # call-graph and impact answers against known truth
```

`<repo>` is a folder path. `<name>` can be a full name (`app.core.paths.resolve_within`) or
its end (`resolve_within`). A file can be named by path, end of path or dotted module.
Ambiguous names list the candidates.

Index a repository once, then ask as often as you like. Re-running `index` only redoes the
files that changed. Commands other than `index` need the repository to be indexed first.

## Running the HTTP API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive list of endpoints. They mirror the
commands: `POST /index`, `GET /search`, `POST /ask`, `GET /callers`, `GET /callees`,
`GET /flow`, `GET /imports`, `GET /dependents` and `GET /impact`.

Keep `--host 127.0.0.1` unless you have set an API token (below). Without a token the API has
no authentication, so it must not be reachable from other machines.

**API token.** Set `CODESENSE_API_TOKEN` in `backend/.env` to require
`Authorization: Bearer <token>` on every API call (the web page has a field for it). Make one with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

The page itself, `/health` and `/docs` stay public; every endpoint that reads or changes
repository data needs the token. There is no TLS and no per-user accounts, so a token is a shared
secret for you and people you trust, not protection on an open network. Put it behind HTTPS
(for example a reverse proxy) before exposing it beyond your own machine.

### The web page

With the server running, open http://127.0.0.1:8000/ for a simple page: index a folder, ask
questions, search, and look up callers, callees, imports, dependents and impact. It is a single
HTML page with plain JavaScript (no Node or build step) that calls the API above. Text from the
repository or the model is always shown as plain text, never as HTML, and the page sends a strict
Content-Security-Policy so only its own script runs.

The API only works with folders on an allowlist. Set it in `backend/.env`:

```
CODESENSE_API_ALLOWED_ROOTS=["/Users/you/Desktop/CodeSense-AI"]
```

The default is an empty list, which refuses every folder. The command line is not limited by
this setting.

## Settings

Every setting can be set in the environment or in `backend/.env`, with the `CODESENSE_` prefix.
See `backend/.env.example` for the common ones.

| Setting | Default | What it does |
|---|---|---|
| `CODESENSE_DATA_DIR` | `data` | Where the database and vector store are kept |
| `CODESENSE_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama address for embeddings |
| `CODESENSE_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model |
| `CODESENSE_LLM_API_KEY` | none | Key for the hosted model. Required for `ask` |
| `CODESENSE_LLM_BASE_URL` | Groq's endpoint | Any OpenAI-compatible endpoint, for example `http://localhost:11434/v1` |
| `CODESENSE_LLM_MODEL` | a Groq model | Model name; check the provider's current free list |
| `CODESENSE_API_ALLOWED_ROOTS` | `[]` | Folders the API may use |
| `CODESENSE_API_TOKEN` | none | Shared secret the API requires, if set |

## Data and upgrades

The database and the vector store live in `backend/data/`. There are no migrations yet, so
after a change to the database layout, delete the old data and index again:

```bash
rm -rf backend/data/codesense.db backend/data/chroma
```

## How well does it work?

Measured, not guessed. The numbers come from golden question sets in [`eval/`](eval/) that the
`eval` and `eval-graph` commands score.

| What | Result |
|---|---|
| Finding the right code for a plain-English question (28 questions about this project) | hybrid search finds it in the top 5 for 71% of questions; keyword search alone, 55% (details in [ADR 0003](docs/adr/0003-retrieval-design.md)) |
| Exact "who calls / what imports / what would break" answers (16 questions, ground truth from plain text search) | 16 of 16 exactly right, with no false alarms on ordinary questions |
| A project it was never tuned on (Flask) | all 7 callers of `url_for` in its examples found, none invented; one method call missed (a known limit) |
| Automated tests | over 700, using fake models so they need neither Ollama nor an API key |

Two honest caveats: the question sets are small and some fixes were chosen by looking at them, so
accuracy on other code is likely lower; and a checked citation proves the answer points at real
code that was shown to the model, not that the code supports the claim.

## Known limits

- **Python is analysed in depth.** Functions, classes, calls, imports and inheritance are
  extracted for Python only. Other files (JavaScript, TypeScript, Markdown, YAML, TOML) are
  searchable as text but have no call graph.
- **Dynamic calls are missed.** Calls made through variables, `getattr`, callbacks, decorators
  applied at runtime, or `importlib` are not linked. Every graph answer says so.
- **Graph answers are only as good as the resolver.** Links are shown with a confidence
  (`high`, `medium`, `low`). Standard-library and third-party calls have no target in the
  repository.
- **Citations are checked, meaning is not.** The app checks that each citation points at a
  real source it sent. It cannot check that the source supports the claim. Read the cited
  code before relying on an answer.
- **Search is measured on one small golden set.** The 28 questions and 16 graph questions
  describe this project's own code, and some search fixes were chosen by looking at them. Real
  accuracy on other code is likely lower. The current numbers are in
  [`docs/adr/0003-retrieval-design.md`](docs/adr/0003-retrieval-design.md).
- **Hosted answers send code to a third party.** `ask` sends the retrieved code to the hosted
  model. Use it only on code you are happy to share. Free tiers have rate limits; a long wait
  is reported with the time to wait.
- **Embeddings need Ollama.** Without it, `index` still builds the keyword and call-graph
  indexes, and `search` and `ask` fall back to keyword search.
- **Single user, single machine.** SQLite and the local vector store are not designed for
  concurrent writers or several users.
- **The API is for one trusted user.** Its only protection is an optional shared token and a
  folder allowlist: no TLS, no accounts, no rate limiting. Keep it on localhost.

## Project layout

```
backend/app/
  ingestion/     scanning files, hashing, ignore rules
  parsing/       Tree-sitter extraction and call-reference resolution (Python)
  analysis/      call graph, import graph, impact analysis and their reports
  indexing/      chunking, embeddings, the Chroma vector store
  retrieval/     keyword, symbol and hybrid search
  qa/            prompts, citation checking, graph facts for answers
  llm/           the hosted-model client (OpenAI-compatible, with retries)
  evaluation/    golden-set evaluations
  api/           the HTTP API
  cli.py         the command line
eval/            golden question sets (search and graph)
docs/adr/        architecture decision records
```

## Tests

```bash
cd backend
python -m pytest -q
python -m ruff check .
```

The tests use fake embedding and language models, so they need neither Ollama nor an API key.

## License

[MIT](LICENSE). The dependencies are open source under permissive or file-level licenses (the
licence scan is recorded in [ADR 0003](docs/adr/0003-retrieval-design.md)). The hosted-model and
Ollama services you connect it to have their own terms.
