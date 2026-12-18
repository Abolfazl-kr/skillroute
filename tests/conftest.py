import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="Enable local model tests")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--live"):
        return
    disabled = pytest.mark.skip(reason="Pass --live to enable local Ollama tests")
    for item in items:
        if item.get_closest_marker("live") is not None:
            item.add_marker(disabled)
