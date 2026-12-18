from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.observability.metrics import metrics


@pytest.fixture(autouse=True)
def isolated_backend_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolate disk job store, SQLite DB, metrics, and dry-run mode for every test."""
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "runs_dir", runs_dir)
    monkeypatch.setattr(settings, "db_path", tmp_path / "calscan_test.db")
    monkeypatch.setattr(settings, "dry_run_mode", True)
    metrics.reset()
    yield
    metrics.reset()


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)
