"""Structured logging configuration.

Purpose:
    Offer a single place to configure and obtain loggers so the platform never
    uses ``print`` and every log line carries consistent, unambiguous context
    (timestamp, level, module) as required by the logging rules.

Responsibilities:
    Configure the root handler once (idempotently) and hand out named, per-module
    loggers. Optionally tee logs to a file under the configured logs directory.

Dependencies:
    Standard library only.

Example:
    >>> configureLogging("INFO")
    >>> logger = getLogger(__name__)
    >>> logger.info("Dataset loaded")
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from frozenqc.core.constants import TEXT_ENCODING

_LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
_configured: bool = False


def configureLogging(level: str = "INFO", logFile: Path | None = None) -> None:
    """Configure root logging once for the whole process.

    Args:
        level: Logging level name (e.g. ``"DEBUG"``, ``"INFO"``).
        logFile: Optional path to also write logs to. Parent directories are
            created if needed.

    Raises:
        ValueError: If ``level`` is not a valid logging level name.
    """
    global _configured
    numericLevel = logging.getLevelName(level.upper())
    if not isinstance(numericLevel, int):
        raise ValueError(f"Invalid logging level: {level!r}")

    handlers: list[logging.Handler] = [logging.StreamHandler(stream=sys.stderr)]
    if logFile is not None:
        logFile.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(logFile, encoding=TEXT_ENCODING))

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
    rootLogger = logging.getLogger()
    rootLogger.setLevel(numericLevel)
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.setLevel(numericLevel)
    rootLogger.handlers = handlers
    _configured = True


def getLogger(name: str) -> logging.Logger:
    """Return a named logger, configuring sane defaults on first use.

    Args:
        name: Logger name, conventionally the module ``__name__``.

    Returns:
        A configured :class:`logging.Logger`.
    """
    if not _configured:
        configureLogging()
    return logging.getLogger(name)
