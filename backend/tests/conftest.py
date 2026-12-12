import pytest


@pytest.fixture(autouse=True)
def no_real_env_file(tmp_path_factory, monkeypatch):
    """No real .env may reach a test, however pytest is started.

    The app reads two .env files: backend/.env (by a fixed path) and one in the folder you run
    from. On a developer's machine backend/.env holds a real API key, folder list and sometimes an
    API token, and running pytest from backend/ makes the second path point at the very same file.
    So the fixed path is pointed at a file that does not exist, and every test starts in an empty
    folder. Tests that need a .env write one into the folder they run from.
    """
    monkeypatch.setattr("app.config.BACKEND_ENV_FILE", tmp_path_factory.mktemp("no_env") / "absent.env")
    monkeypatch.chdir(tmp_path_factory.mktemp("start_here"))
