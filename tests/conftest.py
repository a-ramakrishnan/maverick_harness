from collections.abc import Iterator
from pathlib import Path

import pytest

from maverick_harness.agent.factory import GLOBAL_PROVIDER_HEALTH


@pytest.fixture(autouse=True)
def _isolate_home_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Prevent tests from reading or writing the user's real ~/.maverick directory."""
    fake_home = tmp_path / "_home"
    fake_home.mkdir(exist_ok=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HOME", str(fake_home))


@pytest.fixture(autouse=True)
def _reset_global_provider_health() -> Iterator[None]:
    """Keep process-global M9 provider health isolated across tests."""
    GLOBAL_PROVIDER_HEALTH.clear_all()
    yield
    GLOBAL_PROVIDER_HEALTH.clear_all()
