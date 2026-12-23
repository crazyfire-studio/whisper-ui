from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from tests.conftest import authed_test_client
from whisper_ui.web.app import create_app

if TYPE_CHECKING:
    from collections.abc import Callable

    from fastapi.testclient import TestClient
    from playwright.sync_api import Page

_STATIC = Path(__file__).resolve().parents[2] / "src/whisper_ui/web/static"


@pytest.fixture
def client(settings, db, filestore, test_user) -> TestClient:
    app = create_app()
    app.state.settings = settings
    app.state.db = db
    app.state.filestore = filestore
    app.state.redis = MagicMock()
    app.state.bootstrap_done = True
    return authed_test_client(app, test_user)


@pytest.fixture
def show(page: Page) -> Callable[[str], None]:
    """Open HTML that the app rendered, over plain HTTP and without the scripts from the CDN."""

    def _show(html: str) -> None:
        page.route("http://whisper.test/", lambda route: route.fulfill(body=html, content_type="text/html"))
        page.route("**/static/**", lambda route: route.fulfill(path=_STATIC / route.request.url.split("/static/")[1]))
        page.route(re.compile("^https:"), lambda route: route.abort())
        page.goto("http://whisper.test/")

    return _show
