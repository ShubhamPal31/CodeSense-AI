# Phase 7 end-to-end check: a repository that is not ours

The tools so far were tuned on this project. This check runs them on Flask, a different Python
project, and compares the answers with what `grep` finds in Flask's own source. The
ground truth comes from `grep`, not from the tool, so a mistake in the analysis shows up here.

Run everything on the MacBook, from `backend/`, with the venv active.

## 1. Get Flask (outside the CodeSense folder)

```bash
git clone --depth 1 https://github.com/pallets/flask.git ~/Desktop/flask-check
```

## 2. Index it without embeddings (no Ollama needed)

```bash
time python -m app.cli index ~/Desktop/flask-check --no-embed
```

Expected: a few seconds, with the analysis and index summaries. Note the time and the numbers.
Errors are the most important result here, so paste any `error:` or traceback line.

## 3. Ground truth, by plain text search (run these first, keep the output)

```bash
cd ~/Desktop/flask-check
grep -rn "url_for(" src | grep -v "def url_for"          # call sites of url_for
grep -rn "^from .helpers import\|^from flask.helpers import" src tests   # who imports helpers
```

`grep` also finds mentions in strings and comments; ignore those when comparing.

## 4. The tool's answers (run from `backend/`)

```bash
python -m app.cli callers ~/Desktop/flask-check url_for --no-tests
python -m app.cli dependents ~/Desktop/flask-check src/flask/helpers.py --no-tests --depth 1
python -m app.cli imports ~/Desktop/flask-check src/flask/app.py --external
python -m app.cli search ~/Desktop/flask-check "how are session cookies signed" --mode lexical --limit 5
```

**What to expect, so you know what counts as a failure:**
- `callers url_for` may report that the name is ambiguous. Flask has a function `url_for` in
  `helpers.py` and a method `Flask.url_for`. An ambiguous answer is correct behaviour. Paste the
  candidates the tool lists.
- Calls through `self.` or `app.` methods are often missed, because Python's dynamic dispatch
  cannot be resolved statically. A missed method call is a known limit, not a bug. Paste the
  missed sites so we can see which kind they are.
- `dependents` on `helpers.py` should list files that import it. Compare with the grep output.

## 5. Ask a question (only if you have a Groq key set up)

```bash
python -m app.cli ask ~/Desktop/flask-check "What would break if I change src/flask/helpers.py?" --show-sources
```

Check the answer against the `impact` output, not against your memory of Flask.

## 6. What to send back

1. The timing and summary lines from step 2.
2. The grep output from step 3, and the tool output from step 4.
3. Any `error:` or traceback text, exactly as printed.
4. Your own list: calls the tool missed that grep found, and calls the tool listed that grep did
   not find. Say which of these are method calls (`self.`, `app.`) and which are plain names.

We judge the result by these two lists. Plain-name calls that the tool misses are real
problems. Method-call misses are the known limit and should be recorded, not hidden.
