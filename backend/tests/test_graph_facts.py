import pytest

from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.qa.graph_facts import detect_intents, graph_facts


@pytest.mark.parametrize(
    ("question", "intents"),
    [
        ("Who calls verify_token?", ["callers"]),
        ("Which functions call resolve_within?", ["callers"]),
        ("what calls handle", ["callers"]),
        ("What functions invoke render?", ["callers"]),
        ("Where is verify_token called?", ["callers"]),
        ("callers of handle", ["callers"]),
        ("who all calls handle", ["callers"]),
        ("What does handle call?", ["callees"]),
        ("What does the ask function call?", ["callees"]),  # a name of several words
        ("Which of the helpers does the scanner call?", ["callees"]),
        ("Which functions does handle call?", ["callees"]),  # not also "callers"
        ("what functions does `handle` call", ["callees"]),
        ("calls made by handle", ["callees"]),
        ("Show the call flow of handle", ["flow"]),
        ("trace the calls from handle", ["flow"]),
        ("walk me through handle", ["flow"]),
        ("What depends on shop/auth.py?", ["dependents"]),
        ("Which files import shop.auth?", ["dependents"]),
        ("who imports auth.py", ["dependents"]),
        ("What would break if I change auth.py?", ["impact"]),
        ("What is the impact of changing shop/auth.py?", ["impact"]),
        ("What happens if I rename verify_token?", ["impact"]),
        ("Is it safe to change handle?", ["impact"]),
        ("What is the blast radius of handle?", ["impact"]),
        ("Which tests should I run after changing auth.py?", ["impact"]),
        ("What would you change about it?", []),  # not about the impact of a change
        ("What does shop/api.py import?", ["imports"]),
        ("What files does api.py depend on?", ["imports"]),
        ("dependencies of shop/api.py", ["imports"]),
        ("How does the scanner decide which files to ignore?", []),
        ("What happens when the embedding model is changed?", []),
        ("Explain verify_token", []),
        ("How are results from several searches merged?", []),
        ("Which tests cover the cart?", []),
        ("What does the scanner do when it is called?", []),
        ("What does the function do?", []),
        ("", []),
    ],
)
def test_detect_intents(question, intents) -> None:
    assert detect_intents(question) == intents


FILES = {
    "shop/auth.py": (
        "def verify_token(token):\n"
        "    return decode_token(token)\n"
        "\n"
        "def decode_token(token):\n"
        "    return token.strip()\n"
    ),
    "shop/api.py": (
        "from shop.auth import verify_token\n"  # 1
        "\n"
        "def handle(req):\n"  # 3
        "    verify_token(req.token)\n"  # 4
        "    return render(req)\n"
        "\n"
        "def render(req):\n"
        "    return req\n"
        "\n"
        "def other():\n"
        '    verify_token("x")\n'  # 11
        '    verify_token("y")\n'  # 12
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",
    "tests/test_auth.py": "from shop.auth import verify_token\n\ndef test_it():\n    verify_token('t')\n",
    "one/util.py": "def helper():\n    pass\n",
    "two/util.py": "def helper():\n    pass\n",
}


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_id(session, tmp_path):
    root = tmp_path / "shop_repo"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    return rid


def test_callers_question_gets_the_exact_call_sites(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "Who calls verify_token?")
    assert (fact.kind, fact.title) == ("call-graph", "Callers of shop.auth.verify_token")
    assert fact.text.startswith("EXACT RESULT of static analysis")
    assert "shop.api.handle  (shop/api.py:4)" in fact.text
    assert "shop.api.other  (shop/api.py:11, 12)" in fact.text
    assert "Python is dynamic" in fact.text  # the honesty note travels with the fact


def test_test_callers_are_left_out_but_counted(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "Who calls verify_token?")
    assert "tests/" not in fact.text.split("note:")[0]
    assert "1 more call site(s) in test files were left out." in fact.text


def test_callees_and_flow_questions(session, repo_id) -> None:
    (callees,) = graph_facts(session, repo_id, "What does handle call?")
    assert callees.title == "Calls made by shop.api.handle"
    assert "shop.auth.verify_token" in callees.text and "decode_token" not in callees.text

    (flow,) = graph_facts(session, repo_id, "Show the call flow of handle")
    assert "shop.auth.decode_token" in flow.text  # three levels deep


def test_which_functions_does_x_call_is_about_callees_only(session, repo_id) -> None:
    facts = graph_facts(session, repo_id, "Which functions does handle call?")
    assert [f.title for f in facts] == ["Calls made by shop.api.handle"]


def test_dependents_question_names_files_and_counts_omitted_tests(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What depends on shop/auth.py?")
    assert (fact.kind, fact.title) == ("import-graph", "Files that depend on shop/auth.py")
    assert "shop/api.py" in fact.text and "shop/cli.py" in fact.text  # depth 2
    assert "tests/test_auth.py" not in fact.text.split("note: 1")[0]
    assert "1 direct import(s) in test files were left out." in fact.text


@pytest.mark.parametrize(
    "question",
    [
        "Which files import shop.auth?",  # dotted module name
        "who imports auth.py",  # end of a path
        "What depends on the auth module?",  # plain word: tries 'auth' then 'auth.py'
        "Who imports `shop/auth.py`?",  # backticked
    ],
)
def test_a_file_can_be_named_in_several_ways(session, repo_id, question) -> None:
    (fact,) = graph_facts(session, repo_id, question)
    assert fact.title == "Files that depend on shop/auth.py"


def test_imports_question(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What does shop/api.py import?")
    assert fact.title == "Imports of shop/api.py" and "shop/auth.py" in fact.text


def test_an_ambiguous_name_becomes_a_fact_that_lists_the_candidates(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "Who calls helper?")
    assert fact.title == "Ambiguous function name"
    assert "one.util.helper" in fact.text and "two.util.helper" in fact.text
    assert "Ask the user which one" in fact.text

    (files,) = graph_facts(session, repo_id, "what depends on util.py")
    assert "one/util.py" in files.text and "two/util.py" in files.text


@pytest.mark.parametrize(
    "question",
    [
        "Who calls no_such_function?",  # nothing by that name
        "Explain how verify_token works",  # not a graph question
        "Who imports nothing_here.py?",
        "",
    ],
)
def test_no_fact_when_nothing_resolves_or_the_question_is_ordinary(session, repo_id, question) -> None:
    assert graph_facts(session, repo_id, question) == []


def test_at_most_max_facts(session, repo_id) -> None:
    facts = graph_facts(session, repo_id, "Who calls handle and what depends on shop/api.py?", max_facts=1)
    assert len(facts) == 1
    both = graph_facts(session, repo_id, "Who calls handle and what depends on shop/api.py?")
    assert [f.kind for f in both] == ["call-graph", "import-graph"]
