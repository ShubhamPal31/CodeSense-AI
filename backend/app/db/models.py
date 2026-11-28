"""Relational schema. Phase 1 covers repositories and files only."""

from datetime import UTC, datetime
from typing import ClassVar

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Repository(Base):
    __tablename__ = "repositories"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    root_path: Mapped[str] = mapped_column(String(1024), unique=True)
    git_url: Mapped[str | None] = mapped_column(String(1024), default=None)
    status: Mapped[str] = mapped_column(String(32), default="new")
    last_indexed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    files: Mapped[list["File"]] = relationship(
        back_populates="repository", cascade="all, delete-orphan"
    )


class File(Base):
    __tablename__ = "files"
    __table_args__ = (UniqueConstraint("repo_id", "path", name="uq_files_repo_path"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    repo_id: Mapped[int] = mapped_column(ForeignKey("repositories.id", ondelete="CASCADE"))
    path: Mapped[str] = mapped_column(String(1024))  # relative to repo root, '/' separators
    language: Mapped[str | None] = mapped_column(String(32), default=None)
    size: Mapped[int] = mapped_column(Integer)
    line_count: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))  # SHA-256 hex
    # "v<analysis version>:<content hash>" of what was last parsed into symbols/imports/
    # references. A file needs (re)parsing whenever this differs from the current key.
    parsed_hash: Mapped[str | None] = mapped_column(String(80), default=None)
    # Same idea for chunking ("c<chunker version>:<content hash>") and for embedding
    # ("<embedding model>:<chunk key>"): a file is redone only when its key changes.
    chunked_hash: Mapped[str | None] = mapped_column(String(80), default=None)
    embedded_key: Mapped[str | None] = mapped_column(String(200), default=None)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    repository: Mapped[Repository] = relationship(back_populates="files")
    # Deleting a file removes its parsed facts; the database does the cascading (ON DELETE).
    symbols: Mapped[list["Symbol"]] = relationship(
        back_populates="file", cascade="all, delete-orphan", passive_deletes=True
    )
    imports: Mapped[list["Import"]] = relationship(
        back_populates="file",
        cascade="all, delete-orphan",
        passive_deletes=True,
        foreign_keys="Import.file_id",
    )
    references: Mapped[list["Reference"]] = relationship(
        back_populates="file",
        cascade="all, delete-orphan",
        passive_deletes=True,
        foreign_keys="Reference.file_id",
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="file", cascade="all, delete-orphan", passive_deletes=True
    )


class Symbol(Base):
    """A function, class or method defined in a file."""

    __tablename__ = "symbols"
    # A class's methods are deleted by the DB cascade (parent_symbol_id) before the ORM gets to
    # them, so the ORM seeing fewer deleted rows than expected is normal here.
    __mapper_args__: ClassVar[dict] = {"confirm_deleted_rows": False}

    id: Mapped[int] = mapped_column(primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("files.id", ondelete="CASCADE"), index=True)
    parent_symbol_id: Mapped[int | None] = mapped_column(
        ForeignKey("symbols.id", ondelete="CASCADE"), default=None
    )
    name: Mapped[str] = mapped_column(String(255), index=True)
    qualified_name: Mapped[str] = mapped_column(String(1024))  # e.g. shop.cart.Cart.add
    kind: Mapped[str] = mapped_column(String(16))  # function | class | method
    start_line: Mapped[int] = mapped_column(Integer)  # 1-based, inclusive
    end_line: Mapped[int] = mapped_column(Integer)
    signature: Mapped[str | None] = mapped_column(Text, default=None)
    docstring: Mapped[str | None] = mapped_column(Text, default=None)

    file: Mapped[File] = relationship(back_populates="symbols")


class Import(Base):
    """One imported name (or module) in a file: `import a.b`, `from a import b as c`."""

    __tablename__ = "imports"

    id: Mapped[int] = mapped_column(primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("files.id", ondelete="CASCADE"), index=True)
    module: Mapped[str] = mapped_column(String(1024))  # 'a.b' (empty for `from . import x`)
    imported_name: Mapped[str | None] = mapped_column(String(255), default=None)  # None for `import a.b`
    alias: Mapped[str | None] = mapped_column(String(255), default=None)
    level: Mapped[int] = mapped_column(Integer, default=0)  # leading dots of a relative import
    line: Mapped[int] = mapped_column(Integer)
    # Target file inside the repo, if we could find it (stays NULL for stdlib/third-party).
    resolved_file_id: Mapped[int | None] = mapped_column(
        ForeignKey("files.id", ondelete="SET NULL"), default=None, index=True
    )

    file: Mapped[File] = relationship(back_populates="imports", foreign_keys=[file_id])


class Reference(Base):
    """A call or inheritance edge: some code mentions `to_name`. Resolution is approximate."""

    __tablename__ = "references"

    id: Mapped[int] = mapped_column(primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("files.id", ondelete="CASCADE"), index=True)
    # Enclosing function/class; NULL for module-level code.
    from_symbol_id: Mapped[int | None] = mapped_column(
        ForeignKey("symbols.id", ondelete="CASCADE"), default=None, index=True
    )
    to_name: Mapped[str] = mapped_column(String(512), index=True)  # as written, e.g. 'self.save'
    to_symbol_id: Mapped[int | None] = mapped_column(
        ForeignKey("symbols.id", ondelete="SET NULL"), default=None, index=True
    )
    kind: Mapped[str] = mapped_column(String(16))  # call | inherit | decorate
    line: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[str] = mapped_column(String(16), default="unresolved")
    # confidence: high | medium | low | unresolved (see parsing/resolver.py; Python is dynamic)

    file: Mapped[File] = relationship(back_populates="references", foreign_keys=[file_id])


class Chunk(Base):
    """A retrievable piece of a file: one function/method/class, a part of a long one,
    a file's module-level overview, or a section of a document.

    The text is stored here so search results always match the line numbers we cite, even if
    the file on disk has changed since. `chunks_fts` (see db/fts.py) indexes this table.
    """

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    file_id: Mapped[int] = mapped_column(ForeignKey("files.id", ondelete="CASCADE"), index=True)
    symbol_id: Mapped[int | None] = mapped_column(
        ForeignKey("symbols.id", ondelete="SET NULL"), default=None, index=True
    )
    path: Mapped[str] = mapped_column(String(1024))  # copy of the file path, for search results
    kind: Mapped[str] = mapped_column(String(16))  # function | method | class | part | module | doc
    label: Mapped[str] = mapped_column(String(1024))  # qualified symbol name, or a section title
    start_line: Mapped[int] = mapped_column(Integer)  # 1-based, inclusive
    end_line: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    text_hash: Mapped[str] = mapped_column(String(64))  # SHA-256 of text

    file: Mapped[File] = relationship(back_populates="chunks")
