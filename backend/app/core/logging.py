import logging

# Libraries that log every request at INFO: one line per embedding call drowns real output.
_CHATTY_LIBRARIES = ("httpx", "httpcore")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # Keep them quiet unless the user asked for DEBUG, when every request is worth seeing.
    quiet = logging.WARNING if level.upper() != "DEBUG" else logging.NOTSET
    for name in _CHATTY_LIBRARIES:
        logging.getLogger(name).setLevel(quiet)
