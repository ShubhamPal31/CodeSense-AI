import pytest
from fakes import FakeEmbedder, FakeLLM

from app.db.session import create_db_engine, init_db, make_session_factory
from app.indexing.embedding_service import embed_repository
from app.indexing.service import index_repository
from app.indexing.vector_store import VectorStore
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.llm.client import (
    LLMAuthError,
    LLMContextTooLongError,
    LLMRateLimitedError,
)
from app.qa.prompt import Source
from app.qa.service import NOTHING_FOUND, ask, link_citations


def src(number: int, path: str = "a.py") -> Source:
    return Source(number, number * 10, path, 1, 5, f"mod.f{number}", "function", "code")


# --- citation checking (no database, no model) --------------------------------------------


def test_valid_citations_are_kept_in_order_of_first_appearance() -> None:
    text, cited, invalid = link_citations("B is used [2], then A [1][2].", [src(1), src(2)])
    assert text == "B is used [2], then A [1][2]."
    assert cited == [2, 1] and invalid == []


def test_numbers_that_were_never_offered_are_removed_and_reported() -> None:
    text, cited, invalid = link_citations("It works [1] [9]. Also [9] here.", [src(1), src(2)])
    assert text == "It works [1]. Also here."  # each bad marker goes, with the space before it
    assert (cited, invalid) == ([1], [9])


def test_groups_keep_only_their_valid_numbers() -> None:
    text, cited, invalid = link_citations("See [1, 9, 2] and [8, 7].", [src(1), src(2)])
    assert text == "See [1, 2] and."
    assert (cited, invalid) == ([1, 2], [9, 8, 7])


def test_numbers_inside_code_are_not_citations() -> None:
    original = "Use `items[1]` or\n```python\nx = data[2]\n```\nthen see [1]."
    text, cited, invalid = link_citations(original, [src(1), src(2)])
    assert text == original and cited == [1] and invalid == []


def test_indexing_in_prose_is_not_a_citation() -> None:
    text, cited, invalid = link_citations("The value of arr[1] and f(x)[2] matter.", [src(1)])
    assert text.count("[") == 2 and cited == [] and invalid == []


def test_text_without_markers_is_unchanged() -> None:
    assert link_citations("No sources cited.", [src(1)]) == ("No sources cited.", [], [])


def test_words_and_empty_brackets_are_left_alone() -> None:
    text, cited, invalid = link_citations("See [note] and [] and [a-b].", [src(1)])
    assert text == "See [note] and [] and [a-b]." and cited == [] and invalid == []


# Real citation styles seen from gpt-oss-120b on Groq (and the cases around them).


def test_fullwidth_brackets_with_line_references_are_understood_and_normalised() -> None:
    sources = [src(n) for n in range(1, 9)]
    text, cited, invalid = link_citations(
        "(`IGNORED_DIRS` is defined in the header)【1†L19-L28】 and the loader【5†L58-L66】.", sources
    )
    assert text == "(`IGNORED_DIRS` is defined in the header)[1] and the loader[5]."
    assert (cited, invalid) == ([1, 5], [])


def test_fullwidth_markers_inside_a_table_cell() -> None:
    text, cited, _ = link_citations("| `index_repository` | 【7†L98-L108】 |", [src(n) for n in range(1, 9)])
    assert text == "| `index_repository` | [7] |" and cited == [7]


def test_bare_fullwidth_number_without_a_line_reference() -> None:
    text, cited, _ = link_citations("The reset flag tells the caller【2】.", [src(1), src(2)])
    assert text == "The reset flag tells the caller[2]." and cited == [2]


def test_invented_fullwidth_citations_are_removed_like_any_other() -> None:
    text, cited, invalid = link_citations("It works【1】 and more 【99†L1-L2】.", [src(1)])
    assert text == "It works[1] and more." and (cited, invalid) == ([1], [99])


@pytest.mark.parametrize("dash", ["-", "‑", "–", "—"])
def test_ranges_with_any_dash_are_expanded(dash) -> None:
    sources = [src(n) for n in range(1, 9)]
    text, cited, invalid = link_citations(f"The tests confirm it [6{dash}8].", sources)
    assert text == "The tests confirm it [6, 7, 8]." and cited == [6, 7, 8] and invalid == []


def test_a_range_reaching_past_the_offered_sources_keeps_only_the_real_ones() -> None:
    text, cited, invalid = link_citations("See [2-4].", [src(1), src(2), src(3)])
    assert text == "See [2, 3]." and (cited, invalid) == ([2, 3], [4])


def test_mixed_lists_of_numbers_and_ranges() -> None:
    text, cited, _ = link_citations("See [1, 3-4, 6] and 【2，5】.", [src(n) for n in range(1, 8)])
    assert text == "See [1, 3, 4, 6] and [2, 5]." and cited == [1, 3, 4, 6, 2, 5]


def test_an_absurd_range_is_not_a_citation_of_hundreds_of_sources() -> None:
    text, cited, invalid = link_citations("See [1-500].", [src(1), src(2)])
    assert cited == [1] and invalid == [500] and text == "See [1]."


def test_fullwidth_markers_inside_code_are_left_alone() -> None:
    original = "`x【1】` and\n```\ny【2】\n```\nthen【1】"
    text, cited, _ = link_citations(original, [src(1), src(2)])
    assert text == original[:-3] + "[1]" and cited == [1]


# --- the full flow ------------------------------------------------------------------------

SHOP = {
    "shop/auth.py": (
        "def verify_token(token):\n"
        "    return decode_token(token)\n"
        "\n"
        "def decode_token(token):\n"
        "    return token.strip()\n"
    ),
    "shop/cart.py": "def add_item(cart, item):\n    cart.append(item)\n",
}


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_id(session, tmp_path):
    root = tmp_path / "shop"
    for rel, content in SHOP.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    index_repository(session, rid)
    return rid


def test_answer_cites_real_locations(session, repo_id) -> None:
    llm = FakeLLM("`verify_token` delegates to decode_token [1][2].")
    answer = ask(session, repo_id, "How is a token verified?", llm)

    assert answer.text == "`verify_token` delegates to decode_token [1][2]."
    assert answer.model == "served-model" and not answer.truncated and not answer.no_context
    assert answer.has_citations and answer.invalid_citations == []
    first = answer.citations[0]
    assert first.number == 1
    assert first.citation.startswith("shop/auth.py:") and first.label.startswith("shop.auth.")
    assert [s.number for s in answer.sources] == list(range(1, len(answer.sources) + 1))


def test_the_prompt_holds_the_question_and_the_retrieved_code(session, repo_id) -> None:
    llm = FakeLLM("ok [1]")
    ask(session, repo_id, "How is a token verified?", llm)
    (messages,) = llm.calls
    user = messages[1]["content"]
    assert "def verify_token(token):" in user and 'path="shop/auth.py"' in user
    assert user.rstrip().endswith("Question: How is a token verified?")


def test_invented_citations_never_reach_the_user(session, repo_id) -> None:
    llm = FakeLLM("It validates input [1] and logs the user in [42].")
    answer = ask(session, repo_id, "token verify", llm)
    assert "[42]" not in answer.text and "[1]" in answer.text
    assert answer.invalid_citations == [42]


def test_an_answer_with_no_citations_is_flagged(session, repo_id) -> None:
    answer = ask(session, repo_id, "token verify", FakeLLM("The sources do not say."))
    assert not answer.has_citations and answer.citations == []


def test_a_cut_off_answer_is_flagged(session, repo_id) -> None:
    answer = ask(session, repo_id, "token verify", FakeLLM(("Partial answer [1]", "length")))
    assert answer.truncated is True


def test_nothing_retrieved_means_the_model_is_not_called(session, repo_id) -> None:
    llm = FakeLLM("should not be used")
    answer = ask(session, repo_id, "zebra giraffe", llm)  # keyword search only: no match
    assert answer.no_context and answer.text == NOTHING_FOUND
    assert answer.sources == [] and llm.calls == []


def test_empty_question_is_rejected_before_anything_happens(session, repo_id) -> None:
    llm = FakeLLM("x")
    with pytest.raises(ValueError, match="empty"):
        ask(session, repo_id, "   ", llm)
    assert llm.calls == []


def test_a_too_large_prompt_is_retried_once_with_less_context(session, repo_id) -> None:
    llm = FakeLLM(LLMContextTooLongError("too big"), "Shorter works [1].")
    question = "token verify decode add item cart"
    answer = ask(session, repo_id, question, llm, max_sources=8, max_context_chars=6000, graph=0)
    first, second = (call[1]["content"].count("<source ") for call in llm.calls)
    assert first > 2 and second == first // 2  # the retry offers half as many sources
    assert answer.text == "Shorter works [1]."
    assert len(answer.sources) == second


def test_a_single_oversized_source_is_halved_on_retry(session, repo_id) -> None:
    llm = FakeLLM(LLMContextTooLongError("too big"), "ok [1]")
    ask(session, repo_id, "verify_token", llm, max_sources=1, graph=0)
    first, second = (len(call[1]["content"]) for call in llm.calls)
    assert second < first


def test_if_the_smaller_prompt_also_fails_the_error_propagates(session, repo_id) -> None:
    llm = FakeLLM(LLMContextTooLongError("too big"))
    with pytest.raises(LLMContextTooLongError):
        ask(session, repo_id, "token verify", llm)
    assert len(llm.calls) == 2


@pytest.mark.parametrize("error", [LLMAuthError("bad key"), LLMRateLimitedError("slow down")])
def test_other_model_errors_are_not_swallowed(session, repo_id, error) -> None:
    with pytest.raises(type(error)):
        ask(session, repo_id, "token verify", FakeLLM(error))


def test_call_graph_neighbours_count_inside_the_source_limit(session, repo_id) -> None:
    llm = FakeLLM("ok [1]")
    answer = ask(session, repo_id, "verify_token", llm, max_sources=3, graph=2)
    labels = [s.label for s in answer.sources]
    assert len(labels) <= 3
    assert "shop.auth.verify_token" in labels and "shop.auth.decode_token" in labels  # a callee


def test_vector_search_is_used_when_embeddings_are_given(session, repo_id, tmp_path) -> None:
    embedder = FakeEmbedder()
    store = VectorStore(tmp_path / "chroma")
    try:
        embed_repository(session, repo_id, embedder, store)
        vectors, _ = store.open_repository(repo_id, embedder.model)
        answer = ask(
            session, repo_id, "append an item to the shopping cart", FakeLLM("ok [1]"),
            embedder=embedder, vectors=vectors, graph=0,
        )
    finally:
        store.close()
    assert embedder.query_calls == ["append an item to the shopping cart"]
    assert any(s.label == "shop.cart.add_item" for s in answer.sources)


# --- graph questions ----------------------------------------------------------------------


@pytest.fixture
def calls_repo_id(session, tmp_path):
    root = tmp_path / "calls"
    (root / "shop").mkdir(parents=True)
    (root / "shop" / "auth.py").write_bytes(b"def verify_token(token):\n    return token\n")
    (root / "shop" / "api.py").write_bytes(
        b"from shop.auth import verify_token\n\ndef handle(req):\n    verify_token(req.token)\n"
    )
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    index_repository(session, rid)
    return rid


def test_a_who_calls_question_gets_the_exact_result_as_source_one(session, calls_repo_id) -> None:
    llm = FakeLLM("It is called from handle at shop/api.py:4 [1].")
    answer = ask(session, calls_repo_id, "Who calls verify_token?", llm)

    user = llm.calls[0][1]["content"]
    assert '<source id="1" kind="call-graph" name="Callers of shop.auth.verify_token">' in user
    assert "shop.api.handle  (shop/api.py:4)" in user
    assert 'path="shop/auth.py"' in user  # ordinary retrieved code follows the fact

    assert answer.sources[0].is_fact and not answer.sources[1].is_fact
    assert [c.citation for c in answer.citations] == ["(call-graph result)"]
    assert answer.has_citations and answer.invalid_citations == []


def test_ordinary_questions_get_no_graph_fact(session, calls_repo_id) -> None:
    llm = FakeLLM("It returns the token [1].")
    ask(session, calls_repo_id, "What does verify_token return?", llm)
    assert 'kind="call-graph"' not in llm.calls[0][1]["content"]


def test_graph_facts_survive_the_smaller_retry(session, calls_repo_id) -> None:
    llm = FakeLLM(LLMContextTooLongError("too big"), "ok [1]")
    ask(session, calls_repo_id, "Who calls verify_token?", llm)
    assert len(llm.calls) == 2
    assert all('kind="call-graph"' in call[1]["content"] for call in llm.calls)


def test_a_graph_fact_is_enough_even_if_search_finds_nothing(session, calls_repo_id) -> None:
    """Keyword search needs at least one matching word; the graph fact does not."""
    llm = FakeLLM("Only handle calls it [1].")
    answer = ask(session, calls_repo_id, "Who calls `verify_token`?", llm, max_sources=1, graph=0)
    assert not answer.no_context and answer.sources[0].is_fact


@pytest.fixture
def many_repo_id(session, tmp_path):
    root = tmp_path / "many"
    root.mkdir()
    functions = [f"def alpha_{i}():\n    return 'common'\n" for i in range(1, 7)]
    functions.append("def caller():\n    alpha_1()\n")
    (root / "many.py").write_bytes("\n".join(functions).encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    index_repository(session, rid)
    return rid


def test_a_graph_fact_replaces_most_of_the_code_context(session, many_repo_id) -> None:
    """Many mostly irrelevant chunks used to accompany the exact answer; now at most three."""
    answer = ask(session, many_repo_id, "Who calls alpha_1? common alpha", FakeLLM("ok [1]"), max_sources=8)
    code = [s for s in answer.sources if not s.is_fact]
    assert answer.sources[0].is_fact and 1 <= len(code) <= 3


def test_ordinary_questions_keep_the_full_context(session, many_repo_id) -> None:
    answer = ask(session, many_repo_id, "common alpha", FakeLLM("ok [1]"), max_sources=8, graph=0)
    assert not any(s.is_fact for s in answer.sources)
    assert len(answer.sources) >= 6


def test_a_what_would_break_question_gets_the_impact_report_as_source_one(session, calls_repo_id) -> None:
    llm = FakeLLM("The handler is affected; no tests cover it [1].")
    answer = ask(session, calls_repo_id, "What would break if I change verify_token?", llm)
    user = llm.calls[0][1]["content"]
    assert '<source id="1" kind="impact-report" name="Impact of changing shop.auth.verify_token">' in user
    assert "Directly (call or use it):" in user and "shop.api.handle" in user
    assert answer.sources[0].is_fact and [c.citation for c in answer.citations] == ["(impact-report result)"]
    assert len([s for s in answer.sources if not s.is_fact]) <= 3  # the report is the answer
