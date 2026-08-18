"""
Structured logging setup shared across all pipeline phases.

Rationale: an enterprise-grade pipeline should emit structured, leveled logs
(not print statements) so that later phases (Streamlit dashboard, batch jobs)
can be observed/debugged consistently. Kept dependency-free (stdlib only).
"""

from __future__ import annotations

import logging
import sys
import time


class _MillisecondFormatter(logging.Formatter):
    """Formatter that includes wall-clock time with millisecond precision."""

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        ct = time.localtime(record.created)
        base = time.strftime("%Y-%m-%d %H:%M:%S", ct)
        return f"{base}.{int(record.msecs):03d}"


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Returns a configured logger. Safe to call repeatedly (won't duplicate handlers).

    Args:
        name: usually __name__ of the calling module.
        level: logging level, default INFO.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        # Already configured (e.g. re-imported in a notebook kernel) -> reuse.
        logger.setLevel(level)
        return logger

    logger.setLevel(level)
    handler = logging.StreamHandler(stream=sys.stdout)
    formatter = _MillisecondFormatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger
