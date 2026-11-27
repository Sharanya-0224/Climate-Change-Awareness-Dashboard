"""
monitoring/logging_setup.py

One place that decides how log messages look, so every part of the app writes
them the same way:

    2026-11-27 15:04:05,123 INFO api.main: loaded m3_india_temperature v2

Why Python's logging module instead of print():
  - every line has a time, a level (INFO / WARNING / ERROR) and where it came from;
  - the level can be changed without touching code (LOG_LEVEL=DEBUG);
  - Docker, Render and any log collector read it from standard output.
"""
import logging
import os
import sys

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level=None):
    """Call once at start-up. Safe to call again (it does not add a second handler)."""
    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    root = logging.getLogger()
    if not any(getattr(h, "_climate_handler", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(FORMAT))
        handler._climate_handler = True
        root.addHandler(handler)
    root.setLevel(level)
    return root


def get_logger(name):
    return logging.getLogger(name)
