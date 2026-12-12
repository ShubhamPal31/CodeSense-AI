import pytest


@pytest.fixture(autouse=True)
def no_real_backend_env_file(tmp_path_factory, monkeypatch):
    """The app always reads backend/.env. On a developer's machine that file holds a real API key
    and folder list, which must never leak into a test, so point it at a file that does not exist.
    Tests that need a .env write one in the folder they run from."""
    missing = tmp_path_factory.mktemp("no_env") / "absent.env"
    monkeypatch.setattr("app.config.BACKEND_ENV_FILE", missing)
