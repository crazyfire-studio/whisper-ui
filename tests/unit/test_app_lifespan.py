"""The app's startup and shutdown, which the route tests skip by setting app.state themselves."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from whisper_ui.core.config import get_settings
from whisper_ui.web.app import create_app


def test_the_app_starts_and_stops_without_redis(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "app.db"))
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    monkeypatch.setenv("UPLOAD_RETENTION_DAYS", "90")
    get_settings.cache_clear()
    app = create_app()

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        app.state.db.conn.execute("SELECT 1")
    # caplog sees nothing: create_app installs the project's own log handlers.
    log = "".join(capsys.readouterr())
    assert "Redis is not reachable" in log
    assert "Upload retention enabled: 90 day(s)" in log
    assert "Whisper UI stopped" in log
    assert "ERROR" not in log
