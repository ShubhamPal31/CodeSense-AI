import logging

import pytest

from app.core.logging import setup_logging


@pytest.fixture(autouse=True)
def restore_loggers():
    names = ("httpx", "httpcore")
    saved = {n: logging.getLogger(n).level for n in names}
    yield
    for n, level in saved.items():
        logging.getLogger(n).setLevel(level)


def test_http_client_request_lines_are_hidden_by_default() -> None:
    setup_logging("INFO")
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)
    assert logging.getLogger("httpx").isEnabledFor(logging.WARNING)
    assert not logging.getLogger("httpcore").isEnabledFor(logging.INFO)


def test_debug_level_shows_them_again() -> None:
    setup_logging("DEBUG")
    assert logging.getLogger("httpx").level == logging.NOTSET
