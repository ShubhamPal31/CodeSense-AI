# CodeSense AI

Local-first codebase intelligence: ask questions about a repository and get answers
grounded in real source code, with file and line references. No paid APIs.

## Dev setup (backend)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
uvicorn app.main:app --reload
```

Architecture decisions live in `docs/adr/`.
