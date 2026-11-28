import pytest
from fakes import FakeEmbedder
from sqlalchemy import select

from app.db.models import Chunk, File
from app.db.session import create_db_engine, init_db, make_session_factory
from app.indexing.embedding_service import embed_repository
from app.indexing.embeddings import EmbeddingModelMissingError, OllamaUnavailableError
from app.indexing.service import index_repository
from app.indexing.vector_store import VectorStore
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def store(tmp_path):
    s = VectorStore(tmp_path / "chroma")
    yield s
    s.close()


@pytest.fixture
def embedder():
    return FakeEmbedder()


def write(root, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())


SHOP = {
    "shop/auth.py": "def verify_token(token):\n    return decode(token)\n",
    "shop/cart.py": "def add_item(cart, item):\n    cart.append(item)\n",
    "README.md": "# Shop\n\nA small demo shop for learning.\n",
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "shop_repo"
    write(root, SHOP)
    return root


def prepare(session, root) -> int:
    scan = scan_and_store(session, root)
    analyse_repository(session, scan.repo_id)
    index_repository(session, scan.repo_id)
    return scan.repo_id


def chunk_ids(session, repo_id) -> set[int]:
    return set(
        session.scalars(select(Chunk.id).join(File, Chunk.file_id == File.id).where(File.repo_id == repo_id))
    )


def stored(store, repo_id, model="fake-embed"):
    vectors, _ = store.open_repository(repo_id, model)
    return vectors


def assert_consistent(session, store, repo_id, model="fake-embed") -> None:
    """The vector store holds exactly the repository's chunks, each owned by the right file."""
    expected = dict(
        session.execute(
            select(Chunk.id, Chunk.file_id).join(File, Chunk.file_id == File.id).where(File.repo_id == repo_id)
        ).all()
    )
    assert stored(store, repo_id, model).owners() == expected


def test_first_run_embeds_every_chunk(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    summary = embed_repository(session, repo_id, embedder, store)

    n = len(chunk_ids(session, repo_id))
    assert (summary.files_embedded, summary.files_unchanged) == (3, 0)
    assert summary.chunks_embedded == n == summary.vectors == embedder.documents_embedded
    assert (summary.pruned, summary.repaired, summary.reset) == (0, 0, False)
    assert_consistent(session, store, repo_id)
    assert all(
        f.embedded_key == f"fake-embed:{f.chunked_hash}"
        for f in session.scalars(select(File).where(File.repo_id == repo_id))
    )


def test_stored_vectors_answer_a_question_with_the_right_chunk(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)

    hits = stored(store, repo_id).query(embedder.embed_query("verify the token"), 3)
    top = session.get(Chunk, hits[0].chunk_id)
    assert top.label == "shop.auth.verify_token"


def test_embedded_text_carries_the_location_header(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    texts = [t for batch in embedder.document_calls for t in batch]
    assert any(t.startswith("shop/auth.py:1-2 | shop.auth.verify_token (function)\n") for t in texts)


def test_second_run_sends_nothing_to_the_model(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    calls = len(embedder.document_calls)
    summary = embed_repository(session, repo_id, embedder, store)
    assert (summary.files_embedded, summary.files_unchanged, summary.chunks_embedded) == (0, 3, 0)
    assert len(embedder.document_calls) == calls


def test_changed_file_is_embedded_again_and_its_old_vectors_disappear(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    before = embedder.documents_embedded

    write(repo, {"shop/auth.py": "def issue_session(user):\n    return make_cookie(user)\n"})
    prepare(session, repo)
    summary = embed_repository(session, repo_id, embedder, store)

    assert summary.files_embedded == 1 and summary.files_unchanged == 2
    assert embedder.documents_embedded - before == summary.chunks_embedded
    assert_consistent(session, store, repo_id)
    top = session.get(Chunk, stored(store, repo_id).query(embedder.embed_query("issue session cookie"), 1)[0].chunk_id)
    assert top.label == "shop.auth.issue_session"


def test_deleted_file_leaves_no_vectors_behind(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    (repo / "shop" / "cart.py").unlink()
    prepare(session, repo)
    summary = embed_repository(session, repo_id, embedder, store)
    assert summary.pruned >= 1 and summary.files_embedded == 0
    assert_consistent(session, store, repo_id)


def test_reused_chunk_ids_do_not_inherit_a_deleted_files_vectors(session, tmp_path, store, embedder) -> None:
    """Delete the only file and add another: SQLite hands the new chunks the same ids."""
    root = tmp_path / "r"
    write(root, {"old.py": "def old_function():\n    return 'unique-old-words'\n"})
    repo_id = prepare(session, root)
    embed_repository(session, repo_id, embedder, store)
    old_ids = chunk_ids(session, repo_id)

    (root / "old.py").unlink()
    write(root, {"new.py": "def new_function():\n    return 'brand-new-text'\n"})
    prepare(session, root)
    assert chunk_ids(session, repo_id) & old_ids, "scenario needs SQLite to reuse a chunk id"

    embed_repository(session, repo_id, embedder, store)
    assert_consistent(session, store, repo_id)
    top = session.get(Chunk, stored(store, repo_id).query(embedder.embed_query("new function brand new text"), 1)[0].chunk_id)
    assert top.label == "new.new_function"


def test_a_new_embedding_model_re_embeds_everything(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    other = FakeEmbedder(model="other-model", dimension=32)  # different model and vector size
    summary = embed_repository(session, repo_id, other, store)

    assert summary.reset is True and summary.files_embedded == 3
    assert other.documents_embedded == embedder.documents_embedded
    assert_consistent(session, store, repo_id, model="other-model")


def test_vectors_lost_from_the_store_are_rebuilt(session, repo, store, embedder) -> None:
    """The database says 'embedded' but the Chroma folder was wiped or replaced."""
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    store.drop_repository(repo_id)

    summary = embed_repository(session, repo_id, embedder, store)
    assert summary.repaired == 3 and summary.files_embedded == 3
    assert_consistent(session, store, repo_id)


def test_a_partly_lost_file_is_repaired_but_others_are_left_alone(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    embed_repository(session, repo_id, embedder, store)
    some = next(iter(chunk_ids(session, repo_id)))
    stored(store, repo_id).delete_ids([some])
    before = embedder.documents_embedded

    summary = embed_repository(session, repo_id, embedder, store)
    assert summary.repaired == 1 and summary.files_embedded == 1
    assert embedder.documents_embedded > before
    assert_consistent(session, store, repo_id)


def test_interrupted_run_resumes_with_only_the_unfinished_files(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)

    class Breaks(FakeEmbedder):
        def embed_documents(self, texts):
            if len(self.document_calls) == 1:  # the second file fails
                raise OllamaUnavailableError("connection lost")
            return super().embed_documents(texts)

    with pytest.raises(OllamaUnavailableError):
        embed_repository(session, repo_id, Breaks(), store)
    done = session.scalars(select(File).where(File.repo_id == repo_id, File.embedded_key.is_not(None))).all()
    assert len(done) == 1  # the first file's progress was saved

    summary = embed_repository(session, repo_id, embedder, store)
    assert (summary.files_embedded, summary.files_unchanged) == (2, 1)
    assert_consistent(session, store, repo_id)


def test_model_problems_are_reported_before_anything_is_touched(session, repo, store) -> None:
    repo_id = prepare(session, repo)

    class NoModel(FakeEmbedder):
        def ensure_ready(self) -> None:
            raise EmbeddingModelMissingError("not installed")

    with pytest.raises(EmbeddingModelMissingError):
        embed_repository(session, repo_id, NoModel(), store)
    assert session.scalars(select(File.embedded_key).where(File.repo_id == repo_id)).all() == [None] * 3


def test_progress_is_reported_per_file(session, repo, store, embedder) -> None:
    repo_id = prepare(session, repo)
    seen: list[tuple[int, int]] = []
    embed_repository(session, repo_id, embedder, store, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_files_without_chunks_yet_are_skipped(session, repo, store, embedder) -> None:
    scan = scan_and_store(session, repo)  # scanned, never analysed or chunked
    summary = embed_repository(session, scan.repo_id, embedder, store)
    assert (summary.files_embedded, summary.files_unchanged, summary.vectors) == (0, 0, 0)


def test_unknown_repository_id_raises(session, store, embedder) -> None:
    with pytest.raises(ValueError):
        embed_repository(session, 999, embedder, store)
