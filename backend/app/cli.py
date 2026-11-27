"""Command line entry point.

    python -m app.cli scan <path>      scan a repo, then parse its Python files
    python -m app.cli symbols <path>   list the functions/classes/methods found
"""

import argparse
import sys

from app.analysis.queries import find_repository, list_symbols
from app.config import get_settings
from app.core.logging import setup_logging
from app.core.paths import PathSecurityError, resolve_repo_root
from app.db.session import engine_from_settings, init_db, make_session_factory
from app.ingestion.scanner import ScanLimitError
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codesense", description="CodeSense AI")
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="Scan a local repository and analyse its Python code")
    scan.add_argument("path", help="Path to the repository root")

    symbols = sub.add_parser("symbols", help="List symbols found in an already scanned repository")
    symbols.add_argument("path", help="Path to the repository root")
    symbols.add_argument("--file", dest="file", help="Only files whose path contains this text")
    symbols.add_argument("--limit", type=int, default=200, help="Maximum rows (default 200)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)

    engine = engine_from_settings(settings)
    init_db(engine)

    try:
        with make_session_factory(engine)() as session:
            if args.command == "scan":
                scan = scan_and_store(session, args.path)
                print(f"Repository #{scan.repo_id} files: {scan}")
                print(f"Analysis: {analyse_repository(session, scan.repo_id)}")
            elif args.command == "symbols":
                root = resolve_repo_root(args.path)
                repo = find_repository(session, str(root))
                if repo is None:
                    print(f"error: {root} has not been scanned; run `scan` first", file=sys.stderr)
                    return 2
                for s in list_symbols(session, repo.id, path_contains=args.file, limit=args.limit):
                    print(f"{s.path}:{s.start_line}-{s.end_line}  {s.kind:<8} {s.qualified_name}")
    except (PathSecurityError, ScanLimitError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
