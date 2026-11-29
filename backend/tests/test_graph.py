import pytest

from app.analysis.graph import edges_of, find_symbols, trace
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository

# Line numbers matter: the tests assert exact call sites.
FILES = {
    "shop/auth.py": (
        "def verify_token(token):\n"  # 1
        "    return decode_token(token)\n"  # 2
        "\n"
        "def decode_token(token):\n"  # 4
        "    return token.strip()\n"
    ),
    "shop/api.py": (
        "from shop.auth import verify_token\n"  # 1
        "\n"
        "def handle(req):\n"  # 3
        "    verify_token(req.token)\n"  # 4
        "    return render(req)\n"  # 5
        "\n"
        "def render(req):\n"  # 7
        "    return handle(req)\n"  # 8   handle <-> render is a cycle
        "\n"
        "def other():\n"  # 10
        '    verify_token("x")\n'  # 11
        '    verify_token("y")\n'  # 12
        '    print("done")\n'  # 13  a call the analysis cannot link to the repo
    ),
    "shop/cli.py": "from shop.api import handle\n\nhandle(None)\n",  # module-level call on line 3
    "tests/test_api.py": (
        "from shop.api import handle\n\ndef test_handle():\n    handle(1)\n"  # call on line 4
    ),
    "shop/models.py": "class Base:\n    pass\n\nclass Child(Base):\n    pass\n",
    "shop/util_a.py": "def helper():\n    return 1\n",
    "shop/util_b.py": "def helper():\n    return 2\n",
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


def one(session, repo_id, name):
    (symbol,) = find_symbols(session, repo_id, name)
    return symbol


# --- finding symbols ----------------------------------------------------------------------


def test_find_by_qualified_name_short_name_or_any_trailing_part(session, repo_id) -> None:
    for name in ("shop.auth.verify_token", "auth.verify_token", "verify_token"):
        (symbol,) = find_symbols(session, repo_id, name)
        assert symbol.qualified_name == "shop.auth.verify_token"
        assert (symbol.kind, symbol.path, symbol.start_line) == ("function", "shop/auth.py", 1)
        assert symbol.location == "shop/auth.py:1-2"


def test_an_ambiguous_name_returns_every_candidate_in_a_stable_order(session, repo_id) -> None:
    found = find_symbols(session, repo_id, "helper")
    assert [s.qualified_name for s in found] == ["shop.util_a.helper", "shop.util_b.helper"]
    assert [s.qualified_name for s in find_symbols(session, repo_id, "util_b.helper")] == [
        "shop.util_b.helper"
    ]


def test_an_exact_qualified_name_wins_over_suffix_matches(session, repo_id) -> None:
    found = find_symbols(session, repo_id, "shop.util_a.helper")
    assert [s.qualified_name for s in found] == ["shop.util_a.helper"]


def test_unknown_blank_and_partial_words_find_nothing(session, repo_id) -> None:
    assert find_symbols(session, repo_id, "nope") == []
    assert find_symbols(session, repo_id, "  ") == []
    assert find_symbols(session, repo_id, "verify") == []  # a name must match whole segments
    assert find_symbols(session, repo_id, "_token") == []


def test_underscore_and_percent_are_not_wildcards(session, repo_id) -> None:
    assert find_symbols(session, repo_id, "verify_tok_n") == []  # '_' would match 'e' in LIKE
    assert find_symbols(session, repo_id, "%token") == []


def test_methods_and_classes_are_found_too(session, repo_id) -> None:
    assert one(session, repo_id, "Child").kind == "class"


def test_symbols_are_scoped_to_one_repository(session, repo_id, tmp_path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.py").write_bytes(b"def verify_token():\n    pass\n")
    other_id = scan_and_store(session, other).repo_id
    analyse_repository(session, other_id)
    assert [s.path for s in find_symbols(session, other_id, "verify_token")] == ["x.py"]
    assert [s.path for s in find_symbols(session, repo_id, "verify_token")] == ["shop/auth.py"]


# --- direct callers and callees -----------------------------------------------------------


def test_callers_list_every_call_site_with_its_location(session, repo_id) -> None:
    target = one(session, repo_id, "verify_token")
    edges = edges_of(session, repo_id, target.id, "callers")
    assert [(e.caller.qualified_name, e.site) for e in edges] == [
        ("shop.api.handle", "shop/api.py:4"),
        ("shop.api.other", "shop/api.py:11"),  # two calls from one function: two sites
        ("shop.api.other", "shop/api.py:12"),
    ]
    assert all(e.callee == target and e.kind == "call" and e.confidence == "high" for e in edges)
    assert edges[0].to_name == "verify_token"


def test_module_level_calls_have_no_caller_symbol_and_tests_can_be_left_out(session, repo_id) -> None:
    target = one(session, repo_id, "handle")
    everything = edges_of(session, repo_id, target.id, "callers")
    assert [(e.caller.qualified_name if e.caller else None, e.site) for e in everything] == [
        ("shop.api.render", "shop/api.py:8"),
        (None, "shop/cli.py:3"),  # script code outside any function
        ("tests.test_api.test_handle", "tests/test_api.py:4"),
    ]
    without_tests = edges_of(session, repo_id, target.id, "callers", include_tests=False)
    assert [e.site for e in without_tests] == ["shop/api.py:8", "shop/cli.py:3"]


def test_callees_list_what_a_function_calls(session, repo_id) -> None:
    edges = edges_of(session, repo_id, one(session, repo_id, "handle").id, "callees")
    assert [(e.callee.qualified_name, e.site) for e in edges] == [
        ("shop.auth.verify_token", "shop/api.py:4"),
        ("shop.api.render", "shop/api.py:5"),
    ]
    assert all(e.caller.qualified_name == "shop.api.handle" for e in edges)


def test_unresolved_callees_are_hidden_unless_asked_for(session, repo_id) -> None:
    other = one(session, repo_id, "other").id
    plain = edges_of(session, repo_id, other, "callees")
    assert {e.callee.qualified_name for e in plain} == {"shop.auth.verify_token"}

    wide = edges_of(session, repo_id, other, "callees", include_unresolved=True)
    unresolved = [e for e in wide if e.callee is None]
    assert [(e.to_name, e.confidence, e.site) for e in unresolved] == [
        ("print", "unresolved", "shop/api.py:13")
    ]


def test_inheritance_is_a_separate_kind_of_edge(session, repo_id) -> None:
    base = one(session, repo_id, "Base")
    assert edges_of(session, repo_id, base.id, "callers") == []  # not a call
    (edge,) = edges_of(session, repo_id, base.id, "callers", kinds=("inherit",))
    assert edge.kind == "inherit" and edge.path == "shop/models.py" and edge.line == 4


def test_a_function_nobody_calls_has_no_callers(session, repo_id) -> None:
    assert edges_of(session, repo_id, one(session, repo_id, "other").id, "callers") == []


def test_confidence_threshold_is_validated_and_widens_with_low(session, repo_id) -> None:
    target = one(session, repo_id, "verify_token").id
    assert len(edges_of(session, repo_id, target, "callers", min_confidence="high")) == 3
    assert len(edges_of(session, repo_id, target, "callers", min_confidence="low")) >= 3
    with pytest.raises(ValueError, match="min_confidence"):
        edges_of(session, repo_id, target, "callers", min_confidence="certain")


# --- tracing ------------------------------------------------------------------------------


def names(trace_result):
    return [
        (s.depth, s.reached.qualified_name if s.reached else None, s.repeat)
        for s in trace_result.steps
    ]


def test_callees_trace_follows_calls_outward(session, repo_id) -> None:
    start = one(session, repo_id, "handle")
    result = trace(session, repo_id, start, "callees", depth=2)
    assert result.root == start and result.direction == "callees" and not result.truncated
    assert names(result) == [
        (1, "shop.auth.verify_token", False),
        (1, "shop.api.render", False),
        (2, "shop.auth.decode_token", False),  # verify_token -> decode_token
        (2, "shop.api.handle", True),  # render -> handle: back where we started
    ]


def test_depth_one_stops_at_direct_neighbours(session, repo_id) -> None:
    result = trace(session, repo_id, one(session, repo_id, "handle"), "callees", depth=1)
    assert {s.depth for s in result.steps} == {1} and len(result.steps) == 2


def test_callers_trace_walks_up_the_call_chain(session, repo_id) -> None:
    result = trace(session, repo_id, one(session, repo_id, "decode_token"), "callers", depth=3)
    assert names(result) == [
        (1, "shop.auth.verify_token", False),
        (2, "shop.api.handle", False),
        (2, "shop.api.other", False),
        (2, "shop.api.other", True),  # `other` calls verify_token twice: second site, not re-expanded
        (3, "shop.api.render", False),
        (3, None, False),  # shop/cli.py script code, a dead end
        (3, "tests.test_api.test_handle", False),
    ]


def test_cycles_terminate_and_are_marked_as_repeats(session, repo_id) -> None:
    result = trace(session, repo_id, one(session, repo_id, "handle"), "callers", depth=10)
    repeats = [s for s in result.steps if s.repeat]
    assert repeats and all(s.reached.qualified_name == "shop.api.handle" for s in repeats)
    assert len(result.steps) < 20  # finished, did not spin


def test_trace_can_leave_tests_out(session, repo_id) -> None:
    result = trace(
        session, repo_id, one(session, repo_id, "handle"), "callers", depth=2, include_tests=False
    )
    assert all(not s.edge.path.startswith("tests/") for s in result.steps)


def test_a_large_trace_is_cut_off_and_says_so(session, repo_id) -> None:
    result = trace(session, repo_id, one(session, repo_id, "handle"), "callees", depth=5, max_nodes=2)
    assert result.truncated is True


def test_depth_must_be_positive(session, repo_id) -> None:
    with pytest.raises(ValueError, match="depth"):
        trace(session, repo_id, one(session, repo_id, "handle"), "callees", depth=0)
