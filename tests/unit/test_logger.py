import logging

from gatekeeper.utils.logger import ROOT_LOGGER_NAME, get_logger


def test_get_logger_is_namespaced_and_stable():
    first = get_logger("profiler")
    second = get_logger("gatekeeper.profiler")
    assert first is second
    assert first.name == "gatekeeper.profiler"


def test_single_handler_on_root_only():
    get_logger("a")
    get_logger("b")
    root = logging.getLogger(ROOT_LOGGER_NAME)
    app_handlers = [
        h for h in root.handlers if type(h) is logging.StreamHandler
    ]
    assert len(app_handlers) == 1
    assert get_logger("a").handlers == []
