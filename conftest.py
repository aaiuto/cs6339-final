"""Pytest configuration for the final project tests."""

import pytest


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "live: test needs network access and/or a GOOGLE_API_KEY (deselect with '-m \"not live\"')",
    )
