"""Turn scanned Python files into symbols, imports and references, then link them up.

Two phases:
  1. Parse only files whose content changed since they were last parsed (cheap, per file).
  2. Resolve imports and references across the WHOLE repository, because adding or removing
     one file can change what a call in an unchanged file refers to.

All reads of existing rows use column queries (not ORM entities) so we never act on stale
in-memory objects after the database has cascaded deletes.
"""

import hashlib
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.core.paths import PathSecurityError, resolve_repo_root, resolve_within
from app.db.models import File, Import, Reference, Repository, Symbol
from app.parsing.imports import ExtractedImport, ModuleIndex, extract_imports
from app.parsing.parser import parse
from app.parsing.references import extract_references
from app.parsing.resolver import SymbolInfo, build_bindings, make_resolver
from app.parsing.symbols import extract_symbols, module_name_from_path

logger = logging.getLogger(__name__)

# Bump whenever the extractors in app/parsing change what they store (new reference forms,
# different names, ...). Files parsed under an older version are re-parsed on the next scan,
# even if their content did not change.
ANALYSIS_VERSION = 3  # 3: module names drop a leading src/ folder, so stored names must be redone


def parse_key(content_hash: str) -> str:
    return f"v{ANALYSIS_VERSION}:{content_hash}"


@dataclass(frozen=True)
class AnalysisSummary:
    files_parsed: int
    files_unchanged: int
    files_failed: int
    symbols: int
    imports: int
    references: int
    by_confidence: dict[str, int] = field(default_factory=dict)

    def __str__(self) -> str:
        conf = ", ".join(f"{k}={v}" for k, v in sorted(self.by_confidence.items())) or "none"
        return (
            f"{self.files_parsed} parsed, {self.files_unchanged} unchanged, "
            f"{self.files_failed} failed; {self.symbols} symbols, {self.imports} imports, "
            f"{self.references} references ({conf})"
        )


def _store_file(session: Session, file: File, data: bytes) -> None:
    """Replace everything we know about one file with a fresh parse of `data`."""
    tree = parse("python", data)
    syms = extract_symbols(tree, data, module_name_from_path(file.path))
    imports = extract_imports(tree, data)
    refs = extract_references(tree, data, syms)

    session.execute(delete(Reference).where(Reference.file_id == file.id))
    session.execute(delete(Import).where(Import.file_id == file.id))
    session.execute(delete(Symbol).where(Symbol.file_id == file.id))

    rows = [
        Symbol(
            file_id=file.id,
            name=s.name,
            qualified_name=s.qualified_name,
            kind=s.kind,
            start_line=s.start_line,
            end_line=s.end_line,
            signature=s.signature,
            docstring=s.docstring,
        )
        for s in syms
    ]
    session.add_all(rows)
    session.flush()  # assigns ids, so parents and references can point at them
    for row, s in zip(rows, syms, strict=True):
        if s.parent_index is not None:
            row.parent_symbol_id = rows[s.parent_index].id

    session.add_all(
        Import(
            file_id=file.id,
            module=i.module,
            imported_name=i.imported_name,
            alias=i.alias,
            level=i.level,
            line=i.line,
        )
        for i in imports
    )
    session.add_all(
        Reference(
            file_id=file.id,
            from_symbol_id=rows[r.from_symbol_index].id if r.from_symbol_index is not None else None,
            to_name=r.to_name,
            kind=r.kind,
            line=r.line,
            confidence="unresolved",
        )
        for r in refs
    )
    file.parsed_hash = parse_key(hashlib.sha256(data).hexdigest())


def _parse_changed_files(session: Session, repo: Repository) -> tuple[int, int, int]:
    root = resolve_repo_root(repo.root_path)
    files = session.scalars(
        select(File).where(File.repo_id == repo.id, File.language == "python").order_by(File.path)
    ).all()
    parsed = unchanged = failed = 0
    for file in files:
        if file.parsed_hash == parse_key(file.content_hash):
            unchanged += 1
            continue
        try:
            data = resolve_within(root, file.path).read_bytes()
            _store_file(session, file, data)
        except (OSError, PathSecurityError) as exc:
            logger.warning("Could not parse %s: %s", file.path, exc)
            failed += 1
            continue
        parsed += 1
    session.flush()
    return parsed, unchanged, failed


def _resolve_repository(session: Session, repo_id: int) -> None:
    """Re-link every import and reference in the repository; write only what changed."""
    paths = dict(
        session.execute(
            select(File.id, File.path).where(File.repo_id == repo_id, File.language == "python")
        ).all()
    )
    id_by_path = {p: i for i, p in paths.items()}
    index = ModuleIndex(paths.values())

    import_rows = session.execute(
        select(
            Import.id, Import.file_id, Import.module, Import.imported_name,
            Import.alias, Import.level, Import.line, Import.resolved_file_id,
        )
        .join(File, Import.file_id == File.id)
        .where(File.repo_id == repo_id)
    ).all()  # fmt: skip

    imports_by_file: dict[int, list[ExtractedImport]] = defaultdict(list)
    import_updates = []
    for row in import_rows:
        ext = ExtractedImport(row.module, row.imported_name, row.alias, row.level, row.line)
        imports_by_file[row.file_id].append(ext)
        target = index.resolve(paths[row.file_id], row.module, row.imported_name, row.level)
        target_id = id_by_path.get(target) if target else None
        if target_id != row.resolved_file_id:
            import_updates.append({"id": row.id, "resolved_file_id": target_id})
    if import_updates:
        session.execute(update(Import), import_updates)

    symbols = [
        SymbolInfo(r.id, paths[r.file_id], r.name, r.kind, r.parent_symbol_id)
        for r in session.execute(
            select(Symbol.id, Symbol.file_id, Symbol.name, Symbol.kind, Symbol.parent_symbol_id)
            .join(File, Symbol.file_id == File.id)
            .where(File.repo_id == repo_id)
        )
    ]
    bindings = {
        paths[file_id]: build_bindings(paths[file_id], imps, index)
        for file_id, imps in imports_by_file.items()
    }
    ref_rows = session.execute(
        select(
            Reference.id, Reference.file_id, Reference.from_symbol_id, Reference.kind,
            Reference.to_name, Reference.to_symbol_id, Reference.confidence,
        )
        .join(File, Reference.file_id == File.id)
        .where(File.repo_id == repo_id)
        .order_by(Reference.id)  # ids ascend in source order within a file: base-class order
    ).all()  # fmt: skip

    inherits = [
        (paths[r.file_id], r.from_symbol_id, r.to_name)
        for r in ref_rows
        if r.kind == "inherit" and r.from_symbol_id is not None
    ]
    resolver = make_resolver(symbols, bindings, inherits)

    ref_updates = []
    for r in ref_rows:
        target_id, confidence = resolver.resolve(paths[r.file_id], r.from_symbol_id, r.to_name)
        if (target_id, confidence) != (r.to_symbol_id, r.confidence):
            ref_updates.append({"id": r.id, "to_symbol_id": target_id, "confidence": confidence})
    if ref_updates:
        session.execute(update(Reference), ref_updates)


def _count(session: Session, model, repo_id: int) -> int:
    return session.scalar(
        select(func.count()).select_from(model).join(File, model.file_id == File.id)
        .where(File.repo_id == repo_id)
    ) or 0  # fmt: skip


def analyse_repository(session: Session, repo_id: int) -> AnalysisSummary:
    """Parse changed Python files, then re-link the whole repository. Commits on success."""
    repo = session.get(Repository, repo_id)
    if repo is None:
        raise ValueError(f"Unknown repository id: {repo_id}")

    parsed, unchanged, failed = _parse_changed_files(session, repo)
    _resolve_repository(session, repo_id)
    repo.status = "analysed"
    session.commit()

    by_confidence = Counter(
        dict(
            session.execute(
                select(Reference.confidence, func.count())
                .join(File, Reference.file_id == File.id)
                .where(File.repo_id == repo_id)
                .group_by(Reference.confidence)
            ).all()
        )
    )
    summary = AnalysisSummary(
        files_parsed=parsed,
        files_unchanged=unchanged,
        files_failed=failed,
        symbols=_count(session, Symbol, repo_id),
        imports=_count(session, Import, repo_id),
        references=_count(session, Reference, repo_id),
        by_confidence=dict(by_confidence),
    )
    logger.info("Analysed repository %d: %s", repo_id, summary)
    return summary
