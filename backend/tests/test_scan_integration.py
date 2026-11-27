"""End-to-end: a realistic project layout -> scanner -> database, then an edit and re-scan."""

import hashlib

import pytest
from sqlalchemy import select

from app.db.models import File
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store

CODE_FILES = {
    "README.md": "# Shop\n",
    "pyproject.toml": "[project]\nname = 'shop'\n",
    "src/shop/__init__.py": "",
    "src/shop/cart.py": "def add(cart, item):\n    cart.append(item)\n    return cart\n",
    "src/shop/auth/login.py": "def login(user, pw):\n    return True\n",
    "tests/test_cart.py": "def test_add():\n    pass\n",
    "docs/guide.md": "# Guide\n\ntext\n",
    "web/app.tsx": "export const App = () => null;\n",
}

# Things that must never be indexed.
NOISE_FILES = {
    ".gitignore": "*.log\nbuild_output/\n.env\n",
    ".env": "API_KEY=do-not-index\n",
    "debug.log": "log line\n",
    "build_output/generated.py": "x = 1\n",
    "web/app.min.js": "var a=1;",
    "node_modules/lib/index.js": "module.exports = 1;\n",
    "package-lock.json": "{}",
    ".git/config": "[core]\n",
    "src/shop/__pycache__/cart.cpython-312.pyc": "junk",
    "logo.png": b"\x89PNG\r\n\x1a\n\x00\x00",
    "data.bin": b"\x00\x01\x02",
    "notes.txt": "not a supported type\n",
}


def _write(root, files):
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "shop"
    _write(root, CODE_FILES)
    _write(root, NOISE_FILES)
    return root


def _rows(session, repo_id):
    return {f.path: f for f in session.scalars(select(File).where(File.repo_id == repo_id))}


def test_only_real_source_files_are_stored(session, project) -> None:
    summary = scan_and_store(session, project)
    rows = _rows(session, summary.repo_id)
    assert set(rows) == set(CODE_FILES)
    assert summary.added == len(CODE_FILES)


def test_stored_metadata_matches_disk(session, project) -> None:
    summary = scan_and_store(session, project)
    rows = _rows(session, summary.repo_id)
    for rel, content in CODE_FILES.items():
        data = content.encode()
        assert rows[rel].content_hash == hashlib.sha256(data).hexdigest()
        assert rows[rel].size == len(data)
    assert rows["src/shop/cart.py"].language == "python"
    assert rows["src/shop/cart.py"].line_count == 3
    assert rows["web/app.tsx"].language == "typescript"
    assert rows["docs/guide.md"].language == "markdown"


def test_edit_and_rescan_updates_only_what_changed(session, project) -> None:
    first = scan_and_store(session, project)
    before = {p: f.content_hash for p, f in _rows(session, first.repo_id).items()}

    _write(project, {"src/shop/cart.py": "def add(cart, item):\n    return cart + [item]\n"})
    _write(project, {"src/shop/payment.py": "def pay():\n    pass\n"})
    (project / "docs" / "guide.md").unlink()
    _write(project, {"debug.log": "more noise\n", "build_output/more.py": "y = 2\n"})

    second = scan_and_store(session, project)
    assert (second.added, second.changed, second.removed) == (1, 1, 1)
    assert second.unchanged == len(CODE_FILES) - 2

    after = {p: f.content_hash for p, f in _rows(session, second.repo_id).items()}
    assert set(after) == (set(CODE_FILES) - {"docs/guide.md"}) | {"src/shop/payment.py"}
    assert after["src/shop/cart.py"] != before["src/shop/cart.py"]
    assert after["README.md"] == before["README.md"]
