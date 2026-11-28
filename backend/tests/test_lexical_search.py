import pytest

from app.db.models import Chunk, File, Repository
from app.db.session import create_db_engine, init_db, make_session_factory
from app.retrieval.lexical import lexical_search, query_terms


@pytest.mark.parametrize(
    ("question", "terms"),
    [
        ("Where is authentication implemented?", ["authentication"]),
        ("verify_token", ["verify", "token"]),
        ("how does verifyToken work", ["verifytoken", "verify", "token"]),
        ("ExtractedSymbol", ["extractedsymbol", "extracted", "symbol"]),
        ("explain the login flow", ["login", "flow"]),
        ("x a 1 ?!", []),
        ("", []),
        ("login login LOGIN", ["login"]),
    ],
)
def test_query_terms(question, terms) -> None:
    assert query_terms(question) == terms


def test_query_terms_are_capped() -> None:
    assert len(query_terms(" ".join(f"word{i}" for i in range(100)))) == 30


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


def _add(session, repo: Repository, path: str, label: str, body: str, kind: str = "function") -> None:
    f = next((f for f in repo.files if f.path == path), None)
    if f is None:
        f = File(path=path, language="python", size=1, line_count=1, content_hash="h" * 64)
        repo.files.append(f)
        session.flush()
    session.add(Chunk(file_id=f.id, path=path, kind=kind, label=label, start_line=1, end_line=3,
                      text=body, text_hash="t" * 64))  # fmt: skip


@pytest.fixture
def repo(session):
    r = Repository(name="a", root_path="/a")
    session.add(r)
    session.flush()
    _add(session, r, "auth.py", "auth.verify_token", "def verify_token(t):\n    return decode(t)")
    _add(session, r, "auth.py", "auth.login", "def login(user):\n    # also calls verify_token\n    pass")
    _add(session, r, "docs.md", "Notes", "We mention the token once in passing.", "doc")
    session.commit()
    return r


def test_label_match_outranks_a_passing_mention(session, repo) -> None:
    hits = lexical_search(session, repo.id, "verify token")
    assert hits[0].label == "auth.verify_token"
    assert {h.label for h in hits} == {"auth.verify_token", "auth.login", "Notes"}
    assert hits[0].score > hits[-1].score > 0


def test_hit_carries_everything_needed_to_cite_it(session, repo) -> None:
    hit = lexical_search(session, repo.id, "login")[0]
    assert (hit.path, hit.kind, hit.label) == ("auth.py", "function", "auth.login")
    assert (hit.start_line, hit.end_line) == (1, 3)
    assert "def login" in hit.text


def test_stemming_matches_word_forms(session, repo) -> None:
    assert lexical_search(session, repo.id, "decoding")[0].label == "auth.verify_token"
    assert lexical_search(session, repo.id, "verifying tokens")


def test_limit_is_respected(session, repo) -> None:
    assert len(lexical_search(session, repo.id, "token", limit=1)) == 1


@pytest.mark.parametrize("question", ["", "the of a", 'quote " and * star ) paren', "AND OR NOT NEAR"])
def test_odd_questions_never_break_the_query(session, repo, question) -> None:
    lexical_search(session, repo.id, question)  # no exception, whatever comes back


def test_unmatched_question_returns_nothing(session, repo) -> None:
    assert lexical_search(session, repo.id, "zebra") == []


def test_other_repositories_are_not_searched(session, repo) -> None:
    other = Repository(name="b", root_path="/b")
    session.add(other)
    session.flush()
    _add(session, other, "x.py", "x.verify_token_elsewhere", "def verify_token_elsewhere(): ...")
    session.commit()
    labels = {h.label for h in lexical_search(session, repo.id, "verify token")}
    assert "x.verify_token_elsewhere" not in labels
    assert [h.label for h in lexical_search(session, other.id, "verify token")] == [
        "x.verify_token_elsewhere"
    ]
