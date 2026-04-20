# -*- coding: utf-8 -*-
"""Unittests for the logging module."""
import logging
import os
from unittest.mock import patch
from unittest import TestCase

import agentscope
from agentscope import _logging


class LoggingTest(TestCase):
    """Unittests for the logging module."""

    def test_valid_log_levels(self) -> None:
        """Test that valid log levels are correctly defined."""
        self.assertEqual(
            _logging._VALID_LOG_LEVELS,
            ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        )

    def test_get_default_log_level_no_env(self) -> None:
        """Test default log level when no environment variable is set."""
        with patch.dict(os.environ, {}, clear=True):
            level = _logging._get_default_log_level()
            self.assertEqual(level, "INFO")

    def test_get_default_log_level_with_env(self) -> None:
        """Test default log level from environment variable."""
        test_cases = [
            ("DEBUG", "DEBUG"),
            ("debug", "DEBUG"),
            ("Debug", "DEBUG"),
            ("INFO", "INFO"),
            ("WARNING", "WARNING"),
            ("ERROR", "ERROR"),
            ("CRITICAL", "CRITICAL"),
        ]
        for env_value, expected in test_cases:
            with patch.dict(os.environ, {"AGENTSCOPE_LOG_LEVEL": env_value}):
                level = _logging._get_default_log_level()
                self.assertEqual(level, expected)

    def test_get_default_log_level_invalid_env(self) -> None:
        """Test that invalid environment variable values fall back to INFO."""
        invalid_values = ["TRACE", "VERBOSE", "INVALID", "", "123"]
        for invalid_value in invalid_values:
            with patch.dict(os.environ, {"AGENTSCOPE_LOG_LEVEL": invalid_value}):
                level = _logging._get_default_log_level()
                self.assertEqual(level, "INFO")

    def test_setup_logger_valid_levels(self) -> None:
        """Test setup_logger with all valid log levels."""
        for level in _logging._VALID_LOG_LEVELS:
            _logging.setup_logger(level)
            self.assertEqual(_logging.logger.level, getattr(logging, level))

    def test_setup_logger_invalid_level(self) -> None:
        """Test setup_logger raises ValueError for invalid level."""
        with self.assertRaises(ValueError):
            _logging.setup_logger("INVALID")

    def test_explicit_call_overrides_default(self) -> None:
        """Test that explicit setup_logger call overrides default/ENV settings.

        This verifies the priority: explicit call > environment variable > default.
        """
        with patch.dict(os.environ, {"AGENTSCOPE_LOG_LEVEL": "DEBUG"}):
            agentscope.init(logging_level="WARNING")
            self.assertEqual(_logging.logger.level, logging.WARNING)

    def test_logger_has_correct_name(self) -> None:
        """Test that the logger has the correct name."""
        self.assertEqual(_logging.logger.name, "as")

    def test_logger_does_not_propagate(self) -> None:
        """Test that the logger does not propagate to root logger."""
        self.assertFalse(_logging.logger.propagate)

    def test_setup_logger_with_filepath(self) -> None:
        """Test setup_logger with a filepath creates a FileHandler."""
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(mode="w", suffix=".log", delete=False) as f:
            temp_path = f.name

        try:
            _logging.setup_logger("INFO", filepath=temp_path)

            has_file_handler = any(
                isinstance(h, logging.FileHandler) and h.baseFilename == temp_path
                for h in _logging.logger.handlers
            )
            self.assertTrue(has_file_handler)

            _logging.logger.info("Test log message")

            with open(temp_path, "r") as f:
                content = f.read()
                self.assertIn("Test log message", content)

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
