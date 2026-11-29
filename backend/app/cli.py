"""Command line entry point.

    python -m app.cli scan <path>             scan a repo, then parse its Python files
    python -m app.cli symbols <path>          list the functions/classes/methods found
    python -m app.cli index <path>            scan + parse + chunk + embed (--no-embed: skip last)
    python -m app.cli search <path> "text"    hybrid (or keyword) search over the indexed chunks
    python -m app.cli ask <path> "question"   answer with citations (needs a configured model)
    python -m app.cli callers|callees|flow <path> <name>    call graph (see app/graph_cli.py)
    python -m app.cli imports|dependents <path> <file>      file dependencies
    python -m app.cli eval-graph <path>       graph answers vs hand-checked ground truth
    python -m app.cli eval <path>         recall@k / MRR of each search system on eval/golden.json
"""

import argparse
import sys
from pathlib import Path

from sqlalchemy.orm import Session

from app import graph_cli
from app.analysis.queries import count_chunks, find_repository, list_symbols
from app.config import Settings, get_settings
from app.core.logging import setup_logging
from app.core.paths import PathSecurityError, resolve_repo_root
from app.db.session import engine_from_settings, init_db, make_session_factory
from app.evaluation.graph_eval import (
    evaluate_graph,
    format_graph_report,
    load_graph_golden,
    unknown_graph_names,
)
from app.evaluation.harness import (
    DEFAULT_KS,
    GoldenSetError,
    evaluate_system,
    format_misses,
    format_report,
    load_golden,
    unknown_expected,
)
from app.indexing.embedding_service import embed_repository
from app.indexing.embeddings import EmbeddingError, create_embedder
from app.indexing.service import index_repository
from app.indexing.vector_store import VectorStore, VectorStoreError
from app.ingestion.scanner import ScanLimitError
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.llm.client import LLMConfigError, LLMError, create_llm_client
from app.qa.render import render_answer, render_sources_given
from app.qa.service import Answer, ask
from app.retrieval.hybrid import hybrid_search
from app.retrieval.lexical import lexical_search

DEFAULT_GOLDEN = Path(__file__).resolve().parents[2] / "eval" / "golden.json"
DEFAULT_GRAPH_GOLDEN = Path(__file__).resolve().parents[2] / "eval" / "graph_golden.json"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codesense", description="CodeSense AI")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="Scan a local repository and analyse its Python code")
    scan.add_argument("path", help="Path to the repository root")

    symbols = sub.add_parser("symbols", help="List symbols found in an already scanned repository")
    symbols.add_argument("path", help="Path to the repository root")
    symbols.add_argument("--file", dest="file", help="Only files whose path contains this text")
    symbols.add_argument("--limit", type=int, default=200, help="Maximum rows (default 200)")

    index = sub.add_parser("index", help="Scan, analyse and chunk a repository for searching")
    index.add_argument("path", help="Path to the repository root")
    index.add_argument(
        "--no-embed", action="store_true", help="Keyword index only: skip the embedding step"
    )

    search = sub.add_parser("search", help="Search an indexed repository")
    search.add_argument("path", help="Path to the repository root")
    search.add_argument("question", help="What to look for, in plain words")
    search.add_argument("--limit", type=int, default=10, help="Maximum results (default 10)")
    search.add_argument(
        "--mode",
        choices=["auto", "hybrid", "lexical", "vector"],
        default="auto",
        help="auto = hybrid when embeddings exist, else keyword (default)",
    )
    search.add_argument(
        "--graph", type=int, default=0, metavar="N", help="Add up to N callers/callees of the top hits"
    )
    search.add_argument(
        "--include-tests", action="store_true", help="Don't rank test files below source files"
    )

    ask_cmd = sub.add_parser("ask", help="Answer a question about an indexed repository")
    ask_cmd.add_argument("path", help="Path to the repository root")
    ask_cmd.add_argument("question", help="Your question, in plain words")
    ask_cmd.add_argument(
        "--show-sources", action="store_true", help="Print exactly what the model was shown"
    )
    ask_cmd.add_argument(
        "--graph", type=int, default=3, metavar="N", help="Callers/callees to add to the sources"
    )
    ask_cmd.add_argument(
        "--include-tests", action="store_true", help="Don't rank test files below source files"
    )

    graph_cli.add_parsers(sub)

    eg = sub.add_parser("eval-graph", help="Check graph answers (who calls X...) against known truth")
    eg.add_argument("path", help="Path to the (already indexed) repository root")
    eg.add_argument(
        "--golden", default=str(DEFAULT_GRAPH_GOLDEN), help="Graph golden questions JSON file"
    )

    ev = sub.add_parser("eval", help="Measure search quality on a golden question set")
    ev.add_argument("path", help="Path to the (already indexed) repository root")
    ev.add_argument("--golden", default=str(DEFAULT_GOLDEN), help="Golden questions JSON file")
    ev.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_KS), help="Cut-offs for recall@k")
    ev.add_argument("--graph", type=int, default=3, metavar="N", help="Graph neighbours to try (0 = off)")
    ev.add_argument(
        "--include-tests", action="store_true", help="Don't rank test files below source files"
    )
    ev.add_argument(
        "--misses", type=int, default=0, metavar="K", help="List questions not fully found in the top K"
    )
    return parser


def _embed(session: Session, settings: Settings, repo_id: int) -> int:
    """The embedding step of `index`. The keyword index is complete before this runs, so a
    failure here (Ollama down, model not pulled) leaves `search` fully usable."""
    embedder = create_embedder(settings)
    store = VectorStore(settings.data_dir / "chroma")

    def progress(done: int, total: int) -> None:
        if done % 10 == 0 or done == total:
            print(f"  embedded {done}/{total} files", flush=True)

    try:
        print(f"Embeddings: {embed_repository(session, repo_id, embedder, store, progress=progress)}")
    except (EmbeddingError, VectorStoreError) as exc:
        print(
            f"error: embedding failed: {exc}\n"
            "The keyword index is ready and `search` works. Fix the problem and run `index` "
            "again (finished files are kept), or pass --no-embed.",
            file=sys.stderr,
        )
        return 2
    finally:
        embedder.close()
        store.close()
    return 0


def _open_vectors(settings: Settings, repo_id: int):
    """(store, embedder, vectors) for read-only use; all None when there are no embeddings.

    The embedder is returned too because queries must be embedded with the same model. The
    caller closes the store and embedder when they are not None.
    """
    chroma_dir = settings.data_dir / "chroma"
    if not chroma_dir.exists():  # don't create an empty vector database just to look
        return None, None, None
    store = VectorStore(chroma_dir)
    embedder = create_embedder(settings)  # makes no network call until used
    vectors = store.find_repository(repo_id, embedder.model)
    if vectors is not None and vectors.count() == 0:
        vectors = None
    return store, embedder, vectors


def _eval(session: Session, settings: Settings, repo_id: int, args: argparse.Namespace) -> int:
    """Run the golden questions against each search system and print recall@k and MRR."""
    try:
        questions = load_golden(Path(args.golden))
        unknown = unknown_expected(session, repo_id, questions)
    except GoldenSetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if unknown:
        print(
            "error: the golden set names chunks that are not in this index (wrong repository "
            "root, or the code changed):\n  " + "\n  ".join(unknown),
            file=sys.stderr,
        )
        return 2

    ks = sorted(set(args.k))
    depth = max(ks)
    graph = min(args.graph, depth - 1)
    store, embedder, vectors = _open_vectors(settings, repo_id)

    def lexical(q: str, n: int):
        return lexical_search(session, repo_id, q, limit=n)

    def hybrid(mode: str, extra: int = 0):
        # graph neighbours are part of the `depth` results, not on top of them: that makes
        # "hybrid+graph" a fair trade of a few fused results for call-graph neighbours
        def run(q: str, n: int):
            found = hybrid_search(
                session, repo_id, q, mode=mode, embedder=embedder, vectors=vectors,
                limit=n - extra, graph=extra, include_tests=args.include_tests,
            )
            return [h.hit for h in found]

        return run

    systems = {"keyword (FTS)": lexical, "keyword+symbol": hybrid("lexical")}
    if vectors is not None:
        systems["vector"] = hybrid("vector")
        systems["hybrid"] = hybrid("hybrid")
        if graph > 0:
            systems[f"hybrid+graph({graph})"] = hybrid("hybrid", graph)
    elif graph > 0:
        systems[f"keyword+symbol+graph({graph})"] = hybrid("lexical", graph)

    try:
        reports = [evaluate_system(name, fn, questions, ks=ks) for name, fn in systems.items()]
    except (EmbeddingError, VectorStoreError) as exc:
        print(f"error: vector search failed: {exc}", file=sys.stderr)
        return 2
    finally:
        if embedder is not None:
            embedder.close()
        if store is not None:
            store.close()

    print(format_report(reports, ks, len(questions)))
    if vectors is None:
        print("\n(no embeddings for this repository: vector and hybrid systems skipped)")
    if args.misses:
        for report in reports:
            print("\n" + format_misses(report, args.misses))
    return 0


def _eval_graph(session: Session, repo_id: int, args: argparse.Namespace) -> int:
    """Score the graph answers against the hand-checked ground truth. Needs no model."""
    try:
        entries = load_graph_golden(Path(args.golden))
    except GoldenSetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    unknown = unknown_graph_names(session, repo_id, entries)
    if unknown:
        print(
            "error: the graph golden set names things that are not in this index (wrong "
            "repository root, or the code changed):\n  " + "\n  ".join(unknown),
            file=sys.stderr,
        )
        return 2
    print(format_graph_report(evaluate_graph(session, repo_id, entries)))
    return 0


def _search(session: Session, settings: Settings, repo_id: int, args: argparse.Namespace) -> int:
    """Run `search`. Embeddings are optional: `auto` falls back to keyword search."""
    mode = args.mode
    embedder = store = vectors = None
    if mode != "lexical":
        store, embedder, vectors = _open_vectors(settings, repo_id)
    try:
        if vectors is None:
            if mode in ("hybrid", "vector"):
                print(
                    "error: no embeddings for this repository and model; run `index` "
                    "(Ollama must be running) or use --mode lexical",
                    file=sys.stderr,
                )
                return 2
            mode = "lexical"
            if args.mode == "auto":
                print("(no embeddings found: keyword search only)", file=sys.stderr)
        elif mode == "auto":
            mode = "hybrid"
        try:
            hits = hybrid_search(
                session, repo_id, args.question, mode=mode, embedder=embedder,
                vectors=vectors, limit=args.limit, graph=args.graph,
                include_tests=args.include_tests,
            )
        except (EmbeddingError, VectorStoreError) as exc:
            print(f"error: vector search failed: {exc}\nTry --mode lexical.", file=sys.stderr)
            return 2
    finally:
        if embedder is not None:
            embedder.close()
        if store is not None:
            store.close()

    if not hits:
        print("No matches.")
    for rank, h in enumerate(hits, 1):
        print(
            f"{rank:2d}. {h.hit.path}:{h.hit.start_line}-{h.hit.end_line}  "
            f"{h.hit.kind}  {h.hit.label}  [{'+'.join(h.sources)}]"
        )
        print(_snippet(h.hit.text))
    return 0


def _ask(session: Session, settings: Settings, repo_id: int, args: argparse.Namespace) -> int:
    """Run `ask`: retrieve, ask the model, print the answer and the sources it cited."""
    try:
        llm = create_llm_client(settings)  # fails here, before any code leaves the machine
    except LLMConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    store, embedder, vectors = _open_vectors(settings, repo_id)
    if vectors is None:
        print("(no embeddings found: keyword search only)", file=sys.stderr)

    def run(use_vectors: bool) -> Answer:
        return ask(
            session, repo_id, args.question, llm,
            embedder=embedder if use_vectors else None,
            vectors=vectors if use_vectors else None,
            max_sources=settings.qa_max_sources,
            max_context_chars=settings.qa_max_context_chars,
            graph=args.graph,
            include_tests=args.include_tests,
        )

    try:
        try:
            answer = run(vectors is not None)
        except (EmbeddingError, VectorStoreError) as exc:
            # failed while embedding the question, before anything was sent to the model
            print(f"warning: vector search failed ({exc}); using keyword search", file=sys.stderr)
            answer = run(False)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        llm.close()
        if embedder is not None:
            embedder.close()
        if store is not None:
            store.close()

    if args.show_sources and answer.sources:
        print(render_sources_given(answer) + "\n")
    print(render_answer(answer))
    return 0


def _snippet(text: str, lines: int = 3, width: int = 100) -> str:
    shown = [line.rstrip()[:width] for line in text.splitlines() if line.strip()][:lines]
    return "\n".join(f"      {line}" for line in shown)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)

    engine = engine_from_settings(settings)
    init_db(engine)

    try:
        with make_session_factory(engine)() as session:
            if args.command in ("scan", "index"):
                scan = scan_and_store(session, args.path)
                print(f"Repository #{scan.repo_id} files: {scan}")
                print(f"Analysis: {analyse_repository(session, scan.repo_id)}")
                if args.command == "index":
                    print(f"Index: {index_repository(session, scan.repo_id)}")
                    if not args.no_embed:
                        return _embed(session, settings, scan.repo_id)
                return 0

            root = resolve_repo_root(args.path)
            repo = find_repository(session, str(root))
            if repo is None:
                print(f"error: {root} has not been scanned; run `index` first", file=sys.stderr)
                return 2

            if args.command == "symbols":
                for s in list_symbols(session, repo.id, path_contains=args.file, limit=args.limit):
                    print(f"{s.path}:{s.start_line}-{s.end_line}  {s.kind:<8} {s.qualified_name}")
            elif args.command == "eval":
                if count_chunks(session, repo.id) == 0:
                    print("error: nothing is indexed yet; run `index` first", file=sys.stderr)
                    return 2
                return _eval(session, settings, repo.id, args)
            elif args.command == "eval-graph":
                return _eval_graph(session, repo.id, args)
            elif args.command in graph_cli.GRAPH_COMMANDS:
                if count_chunks(session, repo.id) == 0:  # same "not indexed" check as the others
                    print("error: nothing is indexed yet; run `index` first", file=sys.stderr)
                    return 2
                return graph_cli.handle(session, repo.id, args)
            elif args.command in ("search", "ask"):
                if count_chunks(session, repo.id) == 0:
                    print("error: nothing is indexed yet; run `index` first", file=sys.stderr)
                    return 2
                handler = _search if args.command == "search" else _ask
                return handler(session, settings, repo.id, args)
    except (PathSecurityError, ScanLimitError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
