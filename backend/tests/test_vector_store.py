import pytest

from app.indexing.vector_store import VectorStore, VectorStoreError

X, Y, Z = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


@pytest.fixture
def store(tmp_path):
    s = VectorStore(tmp_path / "chroma")
    yield s
    s.close()


@pytest.fixture
def vectors(store):
    repo_vectors, reset = store.open_repository(1, "model-a")
    assert reset is False
    return repo_vectors


def test_replace_file_and_query_return_best_first_with_similarity(vectors) -> None:
    vectors.replace_file(1, [10, 11], [X, [0.9, 0.1, 0.0]])
    vectors.replace_file(2, [20], [Y])
    hits = vectors.query(X, 3)
    assert [h.chunk_id for h in hits] == [10, 11, 20]
    assert hits[0].similarity == pytest.approx(1.0)
    assert hits[0].similarity > hits[1].similarity > hits[2].similarity
    assert hits[2].similarity == pytest.approx(0.0, abs=1e-6)  # orthogonal = unrelated


def test_replace_file_replaces_only_that_files_vectors(vectors) -> None:
    vectors.replace_file(1, [10, 11], [X, Y])
    vectors.replace_file(2, [20], [Z])
    vectors.replace_file(1, [12], [X])  # file 1 was re-chunked
    assert vectors.owners() == {12: 1, 20: 2}


def test_replacing_with_nothing_removes_the_files_vectors(vectors) -> None:
    vectors.replace_file(1, [10], [X])
    vectors.replace_file(2, [20], [Y])
    vectors.replace_file(1, [], [])
    assert vectors.owners() == {20: 2}


def test_replace_file_on_an_empty_collection_is_fine(vectors) -> None:
    vectors.replace_file(5, [], [])
    assert vectors.count() == 0


def test_chunk_id_can_move_to_another_file(vectors) -> None:
    """SQLite may reuse an id; upsert must overwrite rather than duplicate or fail."""
    vectors.replace_file(1, [10], [X])
    vectors.replace_file(2, [10], [Y])
    assert vectors.owners() == {10: 2}
    assert vectors.query(Y, 1)[0].similarity == pytest.approx(1.0)


def test_query_edge_cases(vectors) -> None:
    assert vectors.query(X, 5) == []  # empty collection
    vectors.replace_file(1, [10], [X])
    assert len(vectors.query(X, 50)) == 1  # more requested than stored
    assert vectors.query(X, 0) == []


def test_delete_ids(vectors) -> None:
    vectors.replace_file(1, [10, 11, 12], [X, Y, Z])
    vectors.delete_ids([10, 12])
    assert set(vectors.owners()) == {11}
    vectors.delete_ids([])  # no-op


def test_many_vectors_are_written_in_batches(vectors) -> None:
    n = 2500
    vectors.replace_file(1, list(range(n)), [[1.0, float(i % 7), 0.5] for i in range(n)])
    assert vectors.count() == n


def test_wrong_vector_size_is_a_clear_error(vectors) -> None:
    vectors.replace_file(1, [10], [X])
    with pytest.raises(VectorStoreError, match="different size"):
        vectors.replace_file(2, [20], [[1.0, 0.0]])
    with pytest.raises(VectorStoreError, match="different size"):
        vectors.query([1.0, 0.0], 3)


def test_mismatched_lengths_are_rejected(vectors) -> None:
    with pytest.raises(ValueError):
        vectors.replace_file(1, [10, 11], [X])


def test_vectors_survive_closing_and_reopening(tmp_path) -> None:
    first = VectorStore(tmp_path / "chroma")
    repo_vectors, _ = first.open_repository(1, "model-a")
    repo_vectors.replace_file(1, [10], [X])
    first.close()

    second = VectorStore(tmp_path / "chroma")
    try:
        reopened, reset = second.open_repository(1, "model-a")
        assert reset is False
        assert reopened.owners() == {10: 1}
    finally:
        second.close()


def test_a_different_model_discards_the_old_vectors(store) -> None:
    old, _ = store.open_repository(1, "model-a")
    old.replace_file(1, [10], [X])
    new, reset = store.open_repository(1, "model-b")
    assert reset is True and new.count() == 0
    _, reset = store.open_repository(1, "model-b")
    assert reset is False  # settled


def test_repositories_do_not_share_vectors(store) -> None:
    one, _ = store.open_repository(1, "m")
    two, _ = store.open_repository(2, "m")
    one.replace_file(1, [10], [X])
    assert two.count() == 0 and two.query(X, 5) == []


def test_drop_repository(store) -> None:
    repo_vectors, _ = store.open_repository(1, "m")
    repo_vectors.replace_file(1, [10], [X])
    store.drop_repository(1)
    store.drop_repository(1)  # dropping twice is fine
    fresh, reset = store.open_repository(1, "m")
    assert fresh.count() == 0 and reset is False


def test_telemetry_is_off(store) -> None:
    assert store._client.get_settings().anonymized_telemetry is False
