# Final check: everything in one pass (MacBook)

Run once, after `git pull`, from `backend/`. Each block prints only a few lines. Paste the
output (or just the marked lines) back.

## 1. Tests and style

```bash
python -m pytest -q 2>&1 | tail -3
python -m ruff check . | tail -2
```

Expect: ruff clean; pytest all passed except possibly one known item:
`backend/tests/test_web.py::test_the_endpoints_the_page_calls_exist` (not yet investigated).
If it fails, send this so it can be fixed:

```bash
python -m pytest -q tests/test_web.py -k endpoints 2>&1 | grep -E "^E" | head -8
```

## 2. The tools on this project

```bash
python -m app.cli index . --no-embed | tail -3
python -m app.cli eval-graph . | tail -4          # expect 16/16 exactly right, 0/3 false alarms
python -m app.cli impact . resolve_within | head -12
```

## 3. The web page

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ and check:

1. Folder: your `backend` path. Press **Index this folder**: "Indexed" appears.
2. **Search** for `session`: results with file and line.
3. **Code graph**: `impact` for `resolve_within`: a report with "Tests to run".
4. **Ask** "What would break if I change resolve_within?": a complete answer (not cut off), with
   bold names and bullets shown as formatting, a source cited, no warning.

## 4. The API token (optional, 2 minutes)

Stop the server, add `CODESENSE_API_TOKEN=<any long random text>` to `backend/.env`, start it
again, then:

```bash
curl -s -o /dev/null -w "%{http_code}\n" "http://127.0.0.1:8000/search?root=/tmp&q=x"
curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer <the token>" "http://127.0.0.1:8000/health"
```

Expect `401` for the first, `200` for the second (`/health` is public). In the page, a call
without the token shows "(401) A valid API token is required"; after pasting the token into the
page's token field, calls work. Remove the token line again if you do not want it.

## 5. A different project (already done once, optional repeat)

See `docs/phase7-e2e-check.md` (Flask). Before the last changes: 7/7 callers matched, 0 false.
