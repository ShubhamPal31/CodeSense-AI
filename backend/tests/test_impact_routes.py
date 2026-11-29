"""An item that depends on a change through several routes keeps each route's lines apart.

Seen on a real run: `main` calls three different functions that all lead to the change, and
the report listed all three call lines under one of them ("via index_repository (363, 365, 367)").
"""

import pytest

from app.analysis.dependencies import find_files
from app.analysis.graph import find_symbols
from app.analysis.impact import file_impact, symbol_impact
from app.cli import main
from app.db.session import create_db_engine, init_db, make_session_factory
from app.ingestion.service import scan_and_store
from app.ingestion.structure import analyse_repository

FILES = {
    "shop/core.py": "def target():\n    return 1\n",
    "shop/a.py": "from shop.core import target\n\ndef via_a():\n    return target()\n",  # call on line 4
    "shop/b.py": "from shop.core import target\n\ndef via_b():\n    return target()\n",
    "shop/runner.py": (
        "from shop.a import via_a\n"  # 1
        "from shop.b import via_b\n"  # 2
        "\n"
        "def run():\n"  # 4
        "    via_a()\n"  # 5
        "    via_b()\n"  # 6
        "    via_a()\n"  # 7: a second call on the same route
    ),
}


@pytest.fixture
def session():
    engine = create_db_engine("sqlite:///:memory:")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s


@pytest.fixture
def repo_id(session, tmp_path):
    root = tmp_path / "routes"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    return rid


def item(impact, name):
    (found,) = [i for i in impact.items if i.name == name]
    return found


def test_each_route_keeps_only_its_own_call_sites(session, repo_id) -> None:
    (target,) = find_symbols(session, repo_id, "target")
    run = item(symbol_impact(session, repo_id, target), "shop.runner.run")

    assert run.depth == 2
    routes = {run.via: run.sites, **dict(run.also)}
    assert routes == {
        "shop.a.via_a": ("shop/runner.py:5", "shop/runner.py:7"),  # both calls to via_a, and only those
        "shop.b.via_b": ("shop/runner.py:6",),
    }
    assert run.via == "shop.a.via_a"  # nearest route; ties go to the one seen first


def test_a_single_route_item_has_no_other_routes(session, repo_id) -> None:
    (target,) = find_symbols(session, repo_id, "target")
    via_a = item(symbol_impact(session, repo_id, target), "shop.a.via_a")
    assert via_a.also == () and via_a.sites == ("shop/a.py:4",) and via_a.depth == 1


def test_a_nearer_route_beats_an_earlier_but_longer_one(session, tmp_path) -> None:
    """`top` calls both `mid` (which calls the target) and the target itself: direct wins."""
    root = tmp_path / "nearer"
    (root / "m").mkdir(parents=True)
    (root / "m" / "x.py").write_bytes(
        b"def target():\n    return 1\n\n"
        b"def mid():\n    return target()\n\n"
        b"def top():\n    mid()\n    target()\n"
    )
    rid = scan_and_store(session, root).repo_id
    analyse_repository(session, rid)
    (target,) = find_symbols(session, rid, "target")
    top = item(symbol_impact(session, rid, target), "m.x.top")
    assert top.depth == 1 and top.via == "m.x.target" and top.sites == ("m/x.py:9",)
    assert top.also == (("m.x.mid", ("m/x.py:8",)),)  # the longer route, with its own line


def test_file_impact_keeps_import_lines_per_route(session, repo_id) -> None:
    (core,) = find_files(session, repo_id, "shop/core.py")
    runner = item(file_impact(session, repo_id, core), "shop/runner.py")
    assert runner.depth == 2
    assert {runner.via: runner.sites, **dict(runner.also)} == {
        "shop/a.py": ("shop/runner.py:1",),
        "shop/b.py": ("shop/runner.py:2",),
    }


# --- as printed ---------------------------------------------------------------------------


@pytest.fixture
def indexed(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))
    root = tmp_path / "cli_routes"
    for rel, content in FILES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content.encode())
    assert main(["index", str(root), "--no-embed"]) == 0
    capsys.readouterr()
    return root


def test_the_symbol_report_separates_the_routes(indexed, capsys) -> None:
    assert main(["impact", str(indexed), "target"]) == 0
    out = capsys.readouterr().out
    assert (
        "  shop.runner.run  via via_a  (shop/runner.py:5, 7); also via via_b (shop/runner.py:6)" in out
    )


def test_the_file_report_separates_the_routes(indexed, capsys) -> None:
    assert main(["impact", str(indexed), "shop/core.py"]) == 0
    out = capsys.readouterr().out
    assert "  shop/runner.py  via shop/a.py  (line 1); also via shop/b.py (line 2)" in out
