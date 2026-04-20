# -*- coding: utf-8 -*-
"""The logger for agentscope."""

import logging
import os


_DEFAULT_FORMAT = (
    "%(asctime)s | %(levelname)-7s | "
    "%(module)s:%(funcName)s:%(lineno)s - %(message)s"
)

_VALID_LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

logger = logging.getLogger("as")


def _get_default_log_level() -> str:
    """Get default log level from environment variable or use 'INFO'.

    Environment variable: AGENTSCOPE_LOG_LEVEL
    Valid values: DEBUG, INFO, WARNING, ERROR, CRITICAL
    """
    env_level = os.getenv("AGENTSCOPE_LOG_LEVEL", "INFO").upper()
    if env_level in _VALID_LOG_LEVELS:
        return env_level
    return "INFO"


def setup_logger(
    level: str,
    filepath: str | None = None,
) -> None:
    """Set up the agentscope logger.

    Args:
        level (`str`):
            The logging level, chosen from "INFO", "DEBUG", "WARNING",
            "ERROR", "CRITICAL".
        filepath (`str | None`, optional):
            The filepath to save the logging output.
    """
    if level not in _VALID_LOG_LEVELS:
        raise ValueError(
            f"Invalid logging level: {level}. Must be one of "
            f"{_VALID_LOG_LEVELS}.",
        )
    logger.handlers.clear()
    logger.setLevel(level)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    logger.addHandler(handler)

    if filepath:
        handler = logging.FileHandler(filepath)
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
        logger.addHandler(handler)

    logger.propagate = False


setup_logger(_get_default_log_level())
