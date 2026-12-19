import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live", action="store_true", help="Enable local model tests")


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    disabled = pytest.mark.skip(reason="Pass --live to enable local Ollama tests")
    for item in items:
        category = item.path.parent.name
        if category in {"unit", "integration", "live"}:
            item.add_marker(category)
        if item.get_closest_marker("live") and not config.getoption("--live"):
            item.add_marker(disabled)
