from __future__ import annotations

import logging
import sys

ROOT_LOGGER_NAME = "gatekeeper"
_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str = ROOT_LOGGER_NAME, level: int | None = None) -> logging.Logger:
    """Return a logger under the 'gatekeeper' namespace.

    The console handler is attached once, on the root 'gatekeeper' logger.
    Child loggers (e.g. 'gatekeeper.profiler') propagate to it, so no
    message is printed twice. Pass `level` to change the verbosity.
    """
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT, _DATE_FORMAT))
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    if level is not None:
        root.setLevel(level)

    if name != ROOT_LOGGER_NAME and not name.startswith(f"{ROOT_LOGGER_NAME}."):
        name = f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(name)
