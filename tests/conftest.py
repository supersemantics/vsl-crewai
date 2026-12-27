import os

os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import pytest  # noqa: E402

from crewai.hooks import clear_all_hooks  # noqa: E402


@pytest.fixture(autouse=True)
def no_leftover_hooks():
    clear_all_hooks()
    yield
    clear_all_hooks()
