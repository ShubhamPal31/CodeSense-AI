"""Impact questions ("what would break if I change X?") get the impact report as their fact."""

import pytest

from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository
from app.qa.graph_facts import graph_facts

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
        "def handle(req):\n"
        "    verify_token(req.token)\n"  # 4
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",
    "tests/test_auth.py": "from shop.auth import verify_token\n\ndef test_it():\n    verify_token('t')\n",
    "shop/lonely.py": "def lonely():\n    return 1\n",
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


def test_a_function_impact_question_gets_the_impact_report(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What would break if I change verify_token?")
    assert (fact.kind, fact.title) == ("impact-report", "Impact of changing shop.auth.verify_token")
    assert fact.text.startswith("EXACT RESULT of static analysis")
    assert "Directly (call or use it):" in fact.text
    assert "shop.api.handle  (shop/api.py:4)" in fact.text
    assert "Tests to run (1):" in fact.text and "tests/test_auth.py" in fact.text
    assert fact.items == ("shop.api.handle", "<module level of shop/cli.py>")  # production only


def test_a_file_impact_question_gets_the_file_report(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What is the impact of changing shop/auth.py?")
    assert fact.title == "Impact of changing shop/auth.py"
    assert fact.items == ("shop/api.py", "shop/cli.py")
    assert "Directly (import it):" in fact.text and "dynamic imports" in fact.text


@pytest.mark.parametrize(
    "question",
    [
        "Is it safe to change `shop/auth.py`?",  # backticked path
        "What happens if I remove shop.auth?",  # dotted module
        "Which tests should I run after changing auth.py?",  # end of a path
        "What would break if I change the auth module?",  # plain word: 'auth' then 'auth.py'
    ],
)
def test_a_file_can_be_named_in_several_ways(session, repo_id, question) -> None:
    (fact,) = graph_facts(session, repo_id, question)
    assert (fact.kind, fact.title) == ("impact-report", "Impact of changing shop/auth.py")


def test_nothing_depends_on_it_is_still_a_clear_fact(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "Is it safe to change lonely?")
    assert fact.kind == "impact-report" and fact.items == ()
    assert "No callers, subclasses or decorator uses were found" in fact.text
    assert "may be untested" in fact.text


def test_an_ambiguous_name_lists_the_candidates(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What would break if I change helper?")
    assert fact.kind == "impact-report" and fact.title == "Ambiguous name"
    assert set(fact.items) == {"one.util.helper", "two.util.helper"}
    assert "Ask the user which one" in fact.text


def test_unknown_names_and_questions_without_a_target_give_no_fact(session, repo_id) -> None:
    assert graph_facts(session, repo_id, "What would break if I change no_such_thing?") == []
    assert graph_facts(session, repo_id, "What would break?") == []


def test_dependents_questions_still_get_the_import_graph_fact(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What depends on shop/auth.py?")
    assert fact.kind == "import-graph"


def test_the_fact_reports_which_tests_call_the_target_directly(session, repo_id) -> None:
    (fact,) = graph_facts(session, repo_id, "What would break if I change verify_token?")
    assert fact.direct_tests == ("tests/test_auth.py",)
    (file_fact,) = graph_facts(session, repo_id, "What is the impact of changing shop/auth.py?")
    assert file_fact.direct_tests == ("tests/test_auth.py",)
    (calls,) = graph_facts(session, repo_id, "Who calls verify_token?")
    assert calls.direct_tests == ()  # only impact reports carry it


def test_the_report_given_to_the_model_names_only_the_closest_tests(session, tmp_path) -> None:
    from app.qa.graph_facts import FACT_TESTS_SHOWN

    root = tmp_path / "many_tests"
    (root / "tests").mkdir(parents=True)
    (root / "core.py").write_bytes(b"def target():\n    return 1\n")
    for i in range(FACT_TESTS_SHOWN + 6):
        (root / "tests" / f"test_{i:02}.py").write_bytes(
            f"from core import target\n\ndef test_{i}():\n    target()\n".encode()
        )
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)

    (fact,) = graph_facts(session, rid, "What would break if I change target?")
    total = FACT_TESTS_SHOWN + 6
    assert f"Tests to run ({total}):" in fact.text  # the total is always stated
    assert fact.text.count("tests/test_") == FACT_TESTS_SHOWN
    assert "... and 6 more" in fact.text
    assert len(fact.direct_tests) == total  # the evaluation still sees every direct test
