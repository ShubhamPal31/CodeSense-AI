"""HTTP API: a thin layer over the functions the command line already uses.

Each endpoint names the repository by its `root` path, as the CLI does, checks its inputs,
calls existing code and returns what it found. Reports come back as the same plain text the
CLI prints, next to structured fields, so the two stay in step.

Authentication is an optional shared token (CODESENSE_API_TOKEN). Without one, run it on
localhost only.
"""

import hmac
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.analysis.dependencies import FileRef, find_files, imports_of, trace_files
from app.analysis.graph import SymbolRef, find_symbols, trace
from app.analysis.impact import file_impact, find_targets, symbol_impact
from app.analysis.impact_render import render_impact
from app.analysis.queries import count_chunks, find_repository
from app.analysis.render import render_call_trace, render_file_trace
from app.cli import _open_vectors
from app.config import Settings, get_settings
from app.core.paths import PathSecurityError, resolve_repo_root
from app.db.models import Repository
from app.db.session import engine_from_settings, init_db, make_session_factory
from app.indexing.embedding_service import embed_repository
from app.indexing.embeddings import EmbeddingError, create_embedder
from app.indexing.service import index_repository
from app.indexing.vector_store import VectorStore, VectorStoreError
from app.ingestion.scanner import ScanLimitError
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.llm.client import LLMConfigError, LLMError, create_llm_client
from app.qa.render import warnings
from app.qa.service import ask
from app.retrieval.hybrid import hybrid_search

MAX_TEXT_CHARS = 2000  # questions and search text
MAX_PATH_CHARS = 1024
MAX_NAME_CHARS = 200
MAX_RESULTS = 50
MAX_DEPTH = 10
MAX_CANDIDATES = 10

_bearer = HTTPBearer(auto_error=False, description="The value of CODESENSE_API_TOKEN, if one is set")


def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """If CODESENSE_API_TOKEN is set, refuse any call that does not carry it.

    The comparison takes the same time whatever part of the token matches, and the token is
    never written to a log or a response. With no token configured the API is open, which is
    only acceptable on localhost.
    """
    secret = settings.api_token.get_secret_value() if settings.api_token else ""
    if not secret:
        return
    supplied = credentials.credentials if credentials else ""
    if not hmac.compare_digest(supplied.encode(), secret.encode()):
        raise HTTPException(
            status_code=401,
            detail="A valid API token is required",
            headers={"WWW-Authenticate": "Bearer"},
        )


# The page and /health live outside this router, so they stay public; every endpoint that reads
# or changes repository data is inside it.
router = APIRouter(dependencies=[Depends(require_token)])


def get_session() -> Iterator[Session]:
    """A session per request. The engine is disposed afterwards, so nothing is held open."""
    engine = engine_from_settings(get_settings())
    init_db(engine)
    try:
        with make_session_factory(engine)() as session:
            yield session
    finally:
        engine.dispose()


SessionDep = Annotated[Session, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
RootQuery = Annotated[str, Query(min_length=1, max_length=MAX_PATH_CHARS)]
NameQuery = Annotated[str, Query(min_length=1, max_length=MAX_NAME_CHARS)]
DepthQuery = Annotated[int, Query(ge=1, le=MAX_DEPTH)]
Confidence = Literal["high", "medium", "low"]


# --- lookups shared by the endpoints ------------------------------------------------------


def _guard(root: Path) -> None:
    """Refuse any folder outside CODESENSE_API_ALLOWED_ROOTS. Paths are already resolved, so a
    symlink that points outside an allowed folder is refused too."""
    try:
        listed = get_settings().allowed_roots()
    except ValueError as exc:  # a malformed setting is a configuration problem, not a request error
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    allowed = [p.expanduser().resolve() for p in listed]
    if not any(root.is_relative_to(a) for a in allowed):
        raise HTTPException(
            status_code=403,
            detail="This folder is not on the API's allowed list (CODESENSE_API_ALLOWED_ROOTS)",
        )


def _checked_root(path: str) -> Path:
    try:
        root = resolve_repo_root(path)
    except PathSecurityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _guard(root)
    return root


def _indexed_repo(session: Session, path: str) -> Repository:
    root = _checked_root(path)
    repo = find_repository(session, str(root))
    if repo is None:
        raise HTTPException(status_code=404, detail=f"{root} has not been indexed; POST /index first")
    if count_chunks(session, repo.id) == 0:
        raise HTTPException(status_code=409, detail="Nothing is indexed yet; POST /index first")
    return repo


def _ambiguous(message: str, lines: list[str]) -> HTTPException:
    return HTTPException(status_code=409, detail={"message": message, "candidates": lines})


def _one_symbol(session: Session, repo_id: int, name: str) -> SymbolRef:
    found = find_symbols(session, repo_id, name, limit=MAX_CANDIDATES + 1)
    if not found:
        raise HTTPException(status_code=404, detail=f"No function, method or class named '{name}'")
    if len(found) > 1:
        lines = [f"{s.qualified_name}  ({s.location})" for s in found[:MAX_CANDIDATES]]
        raise _ambiguous(f"'{name}' is ambiguous; use a longer name", lines)
    return found[0]


def _one_target(session: Session, repo_id: int, name: str) -> SymbolRef | FileRef:
    found = find_targets(session, repo_id, name, limit=MAX_CANDIDATES + 1)
    if not found:
        raise HTTPException(status_code=404, detail=f"No function, class or file matching '{name}'")
    if len(found) > 1:
        lines = [
            t.path if isinstance(t, FileRef) else f"{t.qualified_name}  ({t.location})"
            for t in found[:MAX_CANDIDATES]
        ]
        raise _ambiguous(f"'{name}' is ambiguous; use a longer name or path", lines)
    return found[0]


def _one_file(session: Session, repo_id: int, name: str) -> FileRef:
    found = find_files(session, repo_id, name, limit=MAX_CANDIDATES + 1)
    if not found:
        raise HTTPException(status_code=404, detail=f"No file matching '{name}'")
    if len(found) > 1:
        lines = [f.path for f in found[:MAX_CANDIDATES]]
        raise _ambiguous(f"'{name}' is ambiguous; use a longer path", lines)
    return found[0]


def _embed(session: Session, settings: Settings, repo_id: int) -> str:
    embedder = create_embedder(settings)
    store = VectorStore(settings.data_dir / "chroma")
    try:
        return str(embed_repository(session, repo_id, embedder, store))
    except (EmbeddingError, VectorStoreError) as exc:
        raise HTTPException(status_code=502, detail=f"embedding failed: {exc}") from exc
    finally:
        embedder.close()
        store.close()


# --- endpoints ----------------------------------------------------------------------------


class IndexRequest(BaseModel):
    root: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    embed: bool = False  # the embedding step needs Ollama; off by default, as in the CLI


@router.post("/index")
def index_route(body: IndexRequest, session: SessionDep, settings: SettingsDep) -> dict[str, Any]:
    """Scan, analyse and chunk a repository; optionally embed it too."""
    _guard(_checked_root(body.root))
    try:
        scan = scan_and_store(session, body.root)
    except (PathSecurityError, ScanLimitError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    analysis = analyse_repository(session, scan.repo_id)
    indexed = index_repository(session, scan.repo_id)
    embeddings = _embed(session, settings, scan.repo_id) if body.embed else None
    return {
        "repository_id": scan.repo_id,
        "scan": str(scan),
        "analysis": str(analysis),
        "index": str(indexed),
        "embeddings": embeddings,
    }


@router.get("/search")
def search_route(
    session: SessionDep,
    settings: SettingsDep,
    root: RootQuery,
    q: Annotated[str, Query(min_length=1, max_length=MAX_TEXT_CHARS)],
    limit: Annotated[int, Query(ge=1, le=MAX_RESULTS)] = 10,
) -> dict[str, Any]:
    """Hybrid search when embeddings exist, keyword search otherwise. Same as `search`."""
    repo = _indexed_repo(session, root)
    if not q.strip():
        raise HTTPException(status_code=400, detail="The search text is empty")
    store, embedder, vectors = _open_vectors(settings, repo.id)
    mode = "hybrid" if vectors is not None else "lexical"
    try:
        found = hybrid_search(
            session, repo.id, q, mode=mode, embedder=embedder, vectors=vectors, limit=limit
        )
    except (EmbeddingError, VectorStoreError) as exc:
        raise HTTPException(status_code=502, detail=f"vector search failed: {exc}") from exc
    finally:
        if embedder is not None:
            embedder.close()
        if store is not None:
            store.close()
    return {
        "mode": mode,
        "results": [
            {
                "path": h.hit.path,
                "start_line": h.hit.start_line,
                "end_line": h.hit.end_line,
                "kind": h.hit.kind,
                "label": h.hit.label,
                "found_by": list(h.sources),
                "text": h.hit.text,
            }
            for h in found
        ],
    }


class AskRequest(BaseModel):
    root: str = Field(min_length=1, max_length=MAX_PATH_CHARS)
    question: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


@router.post("/ask")
def ask_route(body: AskRequest, session: SessionDep, settings: SettingsDep) -> dict[str, Any]:
    """Answer a question with citations, using the configured hosted model."""
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="The question is empty")
    repo = _indexed_repo(session, body.root)
    try:
        llm = create_llm_client(settings)
    except LLMConfigError as exc:  # the message names the setting to fix; it never holds the key
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    store, embedder, vectors = _open_vectors(settings, repo.id)
    try:
        answer = ask(
            session, repo.id, body.question, llm,
            embedder=embedder, vectors=vectors,
            max_sources=settings.qa_max_sources, max_context_chars=settings.qa_max_context_chars,
        )  # fmt: skip
    except (LLMError, EmbeddingError, VectorStoreError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        llm.close()
        if embedder is not None:
            embedder.close()
        if store is not None:
            store.close()
    return {
        "text": answer.text,
        "citations": [
            {"number": s.number, "location": s.citation, "label": s.label, "kind": s.kind}
            for s in answer.citations
        ],
        "warnings": warnings(answer),
        "model": answer.model,
        "truncated": answer.truncated,
        "no_context": answer.no_context,
    }


def _call_report(
    session: Session,
    root: str,
    name: str,
    direction: Literal["callers", "callees"],
    depth: int,
    min_confidence: str,
    include_tests: bool,
) -> dict[str, Any]:
    repo = _indexed_repo(session, root)
    symbol = _one_symbol(session, repo.id, name)
    result = trace(
        session, repo.id, symbol, direction, depth=depth,
        min_confidence=min_confidence, include_tests=include_tests,
    )  # fmt: skip
    return {
        "target": symbol.qualified_name,
        "location": symbol.location,
        "report": render_call_trace(result, min_confidence=min_confidence),
    }


@router.get("/callers")
def callers_route(
    session: SessionDep,
    root: RootQuery,
    name: NameQuery,
    depth: DepthQuery = 1,
    min_confidence: Confidence = "medium",
    include_tests: bool = True,
) -> dict[str, Any]:
    """Who calls a function, method or class. Same report as `callers`."""
    return _call_report(session, root, name, "callers", depth, min_confidence, include_tests)


@router.get("/callees")
def callees_route(
    session: SessionDep,
    root: RootQuery,
    name: NameQuery,
    depth: DepthQuery = 1,
    min_confidence: Confidence = "medium",
    include_tests: bool = True,
) -> dict[str, Any]:
    """What a function calls. Same report as `callees`."""
    return _call_report(session, root, name, "callees", depth, min_confidence, include_tests)


@router.get("/flow")
def flow_route(
    session: SessionDep,
    root: RootQuery,
    name: NameQuery,
    depth: DepthQuery = 3,
    min_confidence: Confidence = "medium",
    include_tests: bool = True,
) -> dict[str, Any]:
    """The call tree below a function: callees, three levels by default. Same as `flow`."""
    return _call_report(session, root, name, "callees", depth, min_confidence, include_tests)


def _file_report(
    session: Session,
    root: str,
    name: str,
    direction: Literal["imports", "imported_by"],
    depth: int,
    include_tests: bool,
    external: bool = False,
) -> dict[str, Any]:
    repo = _indexed_repo(session, root)
    file = _one_file(session, repo.id, name)
    result = trace_files(
        session, repo.id, file, direction, depth=depth, include_tests=include_tests
    )
    outside = None
    if external:
        outside = list(
            dict.fromkeys(  # one entry per module and line, not per imported name
                (e.module, e.line)
                for e in imports_of(session, repo.id, file.id, "imports", include_external=True)
                if e.imported is None
            )
        )
    return {"target": file.path, "report": render_file_trace(result, outside)}


@router.get("/imports")
def imports_route(
    session: SessionDep,
    root: RootQuery,
    name: NameQuery,
    depth: DepthQuery = 1,
    include_tests: bool = True,
    external: bool = False,
) -> dict[str, Any]:
    """What a file imports; `external=true` also lists standard-library and third-party imports."""
    return _file_report(session, root, name, "imports", depth, include_tests, external)


@router.get("/dependents")
def dependents_route(
    session: SessionDep,
    root: RootQuery,
    name: NameQuery,
    depth: DepthQuery = 2,
    include_tests: bool = True,
) -> dict[str, Any]:
    """Which files import a file, directly or through others. Same as `dependents`."""
    return _file_report(session, root, name, "imported_by", depth, include_tests)


@router.get("/impact")
def impact_route(
    session: SessionDep,
    root: RootQuery,
    name: NameQuery,
    depth: DepthQuery = 3,
    min_confidence: Confidence = "medium",
) -> dict[str, Any]:
    """What a change to a function, class or file reaches, and the tests to run. Same as `impact`."""
    repo = _indexed_repo(session, root)
    target = _one_target(session, repo.id, name)
    if isinstance(target, FileRef):
        result = file_impact(session, repo.id, target, depth=depth)
    else:
        result = symbol_impact(
            session, repo.id, target, depth=depth, min_confidence=min_confidence
        )
    return {
        "kind": result.kind,
        "target": result.target,
        "location": result.location,
        "affected_files": result.production_files,
        "tests_to_run": result.tests_to_run,
        "direct_tests": result.direct_tests,
        "report": render_impact(result),
    }
