import pytest
from fakes import FakeEmbedder

from app.db.session import create_db_engine, init_db, make_session_factory
from app.indexing.embedding_service import embed_repository
from app.indexing.service import index_repository
from app.indexing.vector_store import VectorStore
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.retrieval.hybrid import (
    graph_neighbours,
    hybrid_search,
    reciprocal_rank_fusion,
    symbol_search,
    vector_search,
)

SHOP = {
    "shop/auth.py": (
        "def verify_token(token):\n"
        '    """Check that a login token is valid."""\n'
        "    return decode_token(token)\n"
        "\n"
        "def decode_token(token):\n"
        "    return token.strip()\n"
    ),
    "shop/cart.py": "def add_item(cart, item):\n    cart.append(item)\n",
    "shop/api.py": (
        "from shop.auth import verify_token\n"
        "from shop.cart import add_item\n"
        "\n"
        "def handle_request(req):\n"
        "    verify_token(req.token)\n"
        "    add_item(req.cart, req.item)\n"
    ),
    "README.md": "# Shop\n\nA small demo shop.\n",
}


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


@pytest.fixture
def ready(session, tmp_path, store, embedder):
    """(repo_id, RepoVectors): a fully scanned, chunked and embedded repository."""
    root = tmp_path / "shop_repo"
    for rel, content in SHOP.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    repo_id = scan_and_store(session, root).repo_id
    analyse_repository(session, repo_id)
    index_repository(session, repo_id)
    embed_repository(session, repo_id, embedder, store)
    vectors, _ = store.open_repository(repo_id, embedder.model)
    return repo_id, vectors


def labels(hits) -> list[str]:
    return [h.hit.label if hasattr(h, "hit") else h.label for h in hits]


# --- Reciprocal Rank Fusion ---------------------------------------------------------------


def test_rrf_rewards_agreement_between_lists() -> None:
    fused = reciprocal_rank_fusion({"a": [1, 2, 3], "b": [2, 3, 9]})
    # 2 and 3 are in both lists and beat 1, which only one list ranked first
    assert [i for i, _, _ in fused][:3] == [2, 3, 1]
    assert {i: s for i, _, s in fused}[2] == ("a", "b")


def test_rrf_scores_follow_the_formula() -> None:
    (only,) = reciprocal_rank_fusion({"a": [7]}, k=10)
    assert only[0] == 7 and only[1] == pytest.approx(1 / 11)


def test_rrf_is_stable_on_ties_and_handles_empty() -> None:
    assert [i for i, _, _ in reciprocal_rank_fusion({"a": [5], "b": [4]})] == [4, 5]
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"a": []}) == []


# --- the individual searches --------------------------------------------------------------


def test_symbol_search_matches_names_in_any_case(session, ready) -> None:
    repo_id, _ = ready
    assert labels(symbol_search(session, repo_id, "what does VERIFY_TOKEN do")) == [
        "shop.auth.verify_token"
    ]
    assert symbol_search(session, repo_id, "nothing like that here") == []
    assert symbol_search(session, repo_id, "") == []


def test_symbol_search_orders_by_position_in_the_question(session, ready) -> None:
    repo_id, _ = ready
    hits = symbol_search(session, repo_id, "add_item then verify_token")
    assert labels(hits) == ["shop.cart.add_item", "shop.auth.verify_token"]


def test_vector_search_finds_meaning_and_loads_chunk_text(session, ready, embedder) -> None:
    repo_id, vectors = ready
    hits = vector_search(session, repo_id, "add item to the cart", embedder, vectors, limit=3)
    assert hits[0].label == "shop.cart.add_item"
    assert "cart.append(item)" in hits[0].text
    assert hits[0].score > hits[-1].score


def test_vector_hits_for_chunks_missing_from_the_database_are_dropped(
    session, ready, embedder
) -> None:
    repo_id, vectors = ready
    vectors.replace_file(999, [424242], [embedder.embed_query("add item cart")])  # no such chunk
    hits = vector_search(session, repo_id, "add item cart", embedder, vectors, limit=10)
    assert 424242 not in [h.chunk_id for h in hits]


# --- the combined search ------------------------------------------------------------------


def test_hybrid_reports_which_searches_found_each_chunk(session, ready, embedder) -> None:
    repo_id, vectors = ready
    hits = hybrid_search(
        session, repo_id, "verify_token", embedder=embedder, vectors=vectors, limit=5
    )
    assert hits[0].hit.label == "shop.auth.verify_token"
    assert set(hits[0].sources) == {"vector", "lexical", "symbol"}
    assert hits[0].score > hits[-1].score or len(hits) == 1


def test_hybrid_finds_a_chunk_that_keywords_miss_and_vectors_catch(session, ready) -> None:
    """A word-for-word question works for vectors even when FTS sees different stems."""
    repo_id, vectors = ready

    class Fixed:  # a query vector pointing exactly at add_item's chunk
        def embed_query(self, text: str) -> list[float]:
            return FakeEmbedder()._vector("shop/cart.py:1-2 | shop.cart.add_item (function) add_item cart item")

    hits = hybrid_search(session, repo_id, "qqq zzz", embedder=Fixed(), vectors=vectors, limit=3)
    assert hits[0].hit.label == "shop.cart.add_item"
    assert hits[0].sources == ("vector",)


def test_lexical_mode_needs_no_embeddings(session, ready) -> None:
    repo_id, _ = ready
    hits = hybrid_search(session, repo_id, "add_item", mode="lexical")
    assert hits[0].hit.label == "shop.cart.add_item"
    assert "vector" not in hits[0].sources


def test_hybrid_without_embeddings_quietly_becomes_lexical(session, ready) -> None:
    repo_id, _ = ready
    hits = hybrid_search(session, repo_id, "add_item")
    assert hits[0].hit.label == "shop.cart.add_item"


def test_vector_mode_without_embeddings_is_an_error(session, ready) -> None:
    repo_id, _ = ready
    with pytest.raises(ValueError, match="needs an embedder"):
        hybrid_search(session, repo_id, "anything", mode="vector")


def test_vector_mode_uses_only_the_vector_search(session, ready, embedder) -> None:
    repo_id, vectors = ready
    hits = hybrid_search(
        session, repo_id, "add item cart", mode="vector", embedder=embedder, vectors=vectors
    )
    assert hits and all(h.sources == ("vector",) for h in hits)


def test_limit_is_respected(session, ready, embedder) -> None:
    repo_id, vectors = ready
    assert len(hybrid_search(session, repo_id, "token", embedder=embedder, vectors=vectors, limit=2)) == 2


def test_results_are_scoped_to_one_repository(session, ready, tmp_path, store, embedder) -> None:
    repo_id, vectors = ready
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.py").write_bytes(b"def verify_token_elsewhere():\n    return 1\n")
    other_id = scan_and_store(session, other).repo_id
    analyse_repository(session, other_id)
    index_repository(session, other_id)
    embed_repository(session, other_id, embedder, store)

    hits = hybrid_search(session, repo_id, "verify_token", embedder=embedder, vectors=vectors, limit=20)
    assert all(not h.hit.path.startswith("x.py") for h in hits)


# --- graph expansion ----------------------------------------------------------------------


def test_graph_adds_callers_and_callees_after_the_fused_results(session, ready) -> None:
    repo_id, _ = ready
    plain = hybrid_search(session, repo_id, "verify_token", mode="lexical", limit=1)
    assert [h.hit.label for h in plain] == ["shop.auth.verify_token"]

    expanded = hybrid_search(session, repo_id, "verify_token", mode="lexical", limit=1, graph=5)
    extra = [h for h in expanded if h.sources == ("graph",)]
    assert expanded[0].hit.label == "shop.auth.verify_token"  # fused hit stays first
    assert {h.hit.label for h in extra} == {"shop.auth.decode_token", "shop.api.handle_request"}


def test_graph_never_repeats_a_result_and_respects_its_limit(session, ready) -> None:
    repo_id, _ = ready
    hits = hybrid_search(session, repo_id, "verify_token decode_token", mode="lexical", limit=5, graph=1)
    ids = [h.hit.chunk_id for h in hits]
    assert len(ids) == len(set(ids))
    assert sum(h.sources == ("graph",) for h in hits) <= 1


def test_graph_with_no_seeds_or_zero_limit_adds_nothing(session, ready) -> None:
    repo_id, _ = ready
    assert graph_neighbours(session, repo_id, [], limit=5) == []
    hit = hybrid_search(session, repo_id, "verify_token", mode="lexical", limit=1)[0].hit
    assert graph_neighbours(session, repo_id, [hit], limit=0) == []
