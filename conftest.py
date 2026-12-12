"""Pytest configuration for the final project tests."""

import pytest


def pytest_configure(config) -> None:
    config.addinivalue_line(
        "markers",
        "live: test needs network access and/or a GOOGLE_API_KEY (deselect with '-m \"not live\"')",
    )


@pytest.fixture(autouse=True)
def reset_tool_budget_between_tests():
    """The tool-call budget guard (tools._TOOL_BUDGET) is module-level;
    several tests call build_tools tools directly, so the counter must not
    leak across tests. Production resets happen in answer_query."""
    from tools import reset_tool_budget

    reset_tool_budget()
    yield
