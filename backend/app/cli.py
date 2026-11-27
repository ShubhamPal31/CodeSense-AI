"""Command line entry point: `python -m app.cli scan <path>`."""

import argparse
import sys

from app.config import get_settings
from app.core.logging import setup_logging
from app.core.paths import PathSecurityError
from app.db.session import engine_from_settings, init_db, make_session_factory
from app.ingestion.scanner import ScanLimitError
from app.ingestion.service import scan_and_store


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codesense", description="CodeSense AI")
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan", help="Scan a local repository into the database")
    scan.add_argument("path", help="Path to the repository root")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)

    engine = engine_from_settings(settings)
    init_db(engine)

    if args.command == "scan":
        try:
            with make_session_factory(engine)() as session:
                summary = scan_and_store(session, args.path)
        except (PathSecurityError, ScanLimitError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(f"Repository #{summary.repo_id}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
