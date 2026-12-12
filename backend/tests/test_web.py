"""The web page: it is served, it is locked down, and it never writes untrusted text as HTML."""

import re

import pytest
from fastapi.testclient import TestClient

from app.main import WEB_DIR, create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("CODESENSE_DATA_DIR", str(tmp_path / "data"))
    return TestClient(create_app())


def test_the_home_page_is_served_with_security_headers(client) -> None:
    response = client.get("/")
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/html")
    policy = response.headers["content-security-policy"]
    assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "CodeSense AI" in response.text


def test_the_page_has_no_inline_script_and_loads_only_its_own_files(client) -> None:
    html = client.get("/").text
    scripts = re.findall(r"<script\b[^>]*>", html)
    assert scripts == ['<script src="/static/app.js" defer>']  # one external script, none inline
    bodies = re.findall(r"<script[^>]*>(.*?)</script>", html, re.DOTALL)
    assert bodies == [""]  # the script tag has no code of its own
    external = re.findall(r'(?:src|href)="(https?:)?//', html)
    assert external == []  # nothing is fetched from another site
    assert not re.search(r"\son\w+\s*=", html)  # no onclick= style handlers (CSP would block them)


def test_the_script_and_styles_are_served(client) -> None:
    js = client.get("/static/app.js")
    css = client.get("/static/style.css")
    assert js.status_code == 200 and "javascript" in js.headers["content-type"]
    assert css.status_code == 200 and "text/css" in css.headers["content-type"]


def test_other_files_of_the_page_folder_are_not_exposed(client) -> None:
    assert client.get("/static/index.html").status_code == 404  # the page only via "/", with headers
    assert client.get("/static/../index.html").status_code in (404, 400)


def test_the_api_documentation_and_health_still_work(client) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/docs").status_code == 200  # the page's policy must not apply to /docs


def test_the_script_never_writes_untrusted_text_as_html() -> None:
    script = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
    for forbidden in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert forbidden not in script, forbidden


def test_every_element_the_script_looks_up_exists_in_the_page() -> None:
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    script = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
    ids_in_page = set(re.findall(r'\sid="([^"]+)"', page))
    ids_used = set(re.findall(r'\$\("([^"]+)"\)', script))
    assert ids_used and ids_used <= ids_in_page, ids_used - ids_in_page


def test_the_endpoints_the_page_calls_exist(client) -> None:
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    script = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
    # the API's own description of itself: stable, unlike reaching into the app's route objects
    routes = set(client.get("/openapi.json").json()["paths"])

    direct = set(re.findall(r'api\("(/[a-z]+)"', script))  # called by name in the script
    assert direct == {"/index", "/ask", "/search"}, direct
    chosen = {"/" + value for value in re.findall(r'<option value="([a-z]+)"', page)}  # picked in the menu
    assert chosen == {"/callers", "/callees", "/flow", "/imports", "/dependents", "/impact"}, chosen
    missing = (direct | chosen) - routes
    assert not missing, f"the page calls endpoints the API does not have: {missing}; it has {routes}"


def test_the_page_has_a_password_field_for_the_token_kept_only_per_tab() -> None:
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    script = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
    assert re.search(r'<input id="token" type="password"', page)
    assert 'sessionStorage.setItem("codesense.token"' in script
    assert 'localStorage.setItem("codesense.token"' not in script  # a secret is not kept across visits
    assert "authorization" in script and '"Bearer "' in script


def test_the_script_formats_answers_from_elements_not_markup() -> None:
    script = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
    assert "function formatted(" in script and 'el("strong"' in script and 'el("code"' in script
    assert "formatted(data.text)" in script  # answers go through it, as text


def test_the_graph_lookup_can_leave_out_test_files_and_does_so_by_default() -> None:
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    script = (WEB_DIR / "static" / "app.js").read_text(encoding="utf-8")
    assert re.search(r'<input id="no-tests" type="checkbox" checked>', page)
    assert 'params.include_tests = "false"' in script


def test_password_fields_are_styled_like_the_other_inputs() -> None:
    css = (WEB_DIR / "static" / "style.css").read_text(encoding="utf-8")
    assert 'input[type="password"]' in css
    assert re.search(r"pre\.report\s*\{[^}]*pre-wrap", css)  # reports wrap instead of scrolling sideways
