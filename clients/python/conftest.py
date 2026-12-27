"""The tests talk to the real API: they borrow the fixtures of the backend (``pythonpath``)."""

pytest_plugins = ["tests.conftest", "tests.integration.conftest"]
