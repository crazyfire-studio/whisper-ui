"""Tests for the /api/v1 programmatic endpoints."""

from __future__ import annotations

import asyncio
import io
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import authed_test_client
from tests.helpers.store import list_jobs
from whisper_ui.core.languages import BREEZE_MODEL, FALLBACK_WHISPER_MODEL
from whisper_ui.core.models import Job, JobStatus, TranscriptResult
from whisper_ui.storage import users_repo
from whisper_ui.ui import labels as ui_labels
from whisper_ui.web.api_auth import API_KEY_PREFIX, generate_api_key, hash_api_key, key_prefix
from whisper_ui.web.app import create_app


class TestApiKeyHelpers:
    def test_generate_api_key_has_prefix(self):
        key = generate_api_key()
        assert key.startswith(API_KEY_PREFIX)
        assert len(key) > len(API_KEY_PREFIX) + 8

    def test_hash_is_deterministic(self):
        key = generate_api_key()
        assert hash_api_key(key) == hash_api_key(key)

    def test_different_keys_different_hashes(self):
        k1 = generate_api_key()
        k2 = generate_api_key()
        assert hash_api_key(k1) != hash_api_key(k2)

    def test_key_prefix_extraction(self):
        key = API_KEY_PREFIX + "abcdef1234567890"
        assert key_prefix(key) == "abcdef12"


@pytest.fixture
def app(settings, db, filestore, test_user):
    application = create_app()
    application.state.settings = settings
    application.state.db = db
    application.state.filestore = filestore
    application.state.redis = MagicMock()
    application.state.redis.hgetall.return_value = {}
    application.state.bootstrap_done = True
    return application


@pytest.fixture
def client(app, test_user):
    return authed_test_client(app, test_user)


@pytest.fixture
def anon_client(app):
    from fastapi.testclient import TestClient

    return TestClient(app, raise_server_exceptions=False)


def _create_api_key(db, user_id, name="test-key"):
    raw_key = generate_api_key()
    hashed = hash_api_key(raw_key)
    prefix = key_prefix(raw_key)
    db.conn.execute(
        "INSERT INTO api_keys (user_id, key_hash, prefix, name, is_active, created_at) "
        "VALUES (?, ?, ?, ?, 1, datetime('now'))",
        (user_id, hashed, prefix, name),
    )
    db.conn.commit()
    return raw_key


def _key_id(db, raw_key):
    return db.conn.execute("SELECT id FROM api_keys WHERE key_hash = ?", (hash_api_key(raw_key),)).fetchone()["id"]


def _get_missing_job(client, raw_key):
    """404 when the key is accepted, 401 when it is not."""
    return client.get(f"/api/v1/jobs/{'0' * 32}", headers={"Authorization": f"Bearer {raw_key}"})


class TestApiKeysPage:
    def test_page_requires_login(self, anon_client):
        resp = anon_client.get("/api-keys", follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"].startswith("/login")

    def test_create_rejects_a_cross_site_request(self, client, db):
        resp = client.post("/api-keys", data={"name": "forged"}, headers={"Origin": "https://evil.example"})
        assert resp.status_code == 403
        assert db.conn.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0] == 0

    def test_a_created_key_is_shown_once_and_works(self, client, anon_client):
        page = client.post("/api-keys", data={"name": "my-key"}).text
        raw_key = re.search(rf"<code[^>]*>({API_KEY_PREFIX}[^<.]+)</code>", page).group(1)

        listing = client.get("/api-keys").text
        assert "my-key" in listing
        assert raw_key not in listing
        assert _get_missing_job(anon_client, raw_key).status_code == 404

    @pytest.mark.parametrize("end_access", ["reset", "deactivate"])
    def test_no_key_is_created_once_the_session_has_ended(self, client, db, test_user, end_access):
        """The session is checked before the form is read, so the form can arrive after a reset."""

        def _end_access_first():
            if end_access == "reset":
                users_repo.store_password_hash(db.conn, test_user.id, users_repo.hash_password("new-password"))
            else:
                users_repo.set_active(db.conn, test_user.id, False)
            return generate_api_key()

        with patch("whisper_ui.web.routes.api_keys.generate_api_key", _end_access_first):
            resp = client.post("/api-keys", data={"name": "late"})

        assert resp.status_code == 401
        assert db.conn.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0] == 0

    def test_a_revoked_key_stops_working(self, client, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        client.post(f"/api-keys/{_key_id(db, raw_key)}/revoke")

        assert _get_missing_job(anon_client, raw_key).status_code == 401
        assert ui_labels.API_KEYS_REVOKED in client.get("/api-keys").text

    def test_another_users_key_is_neither_listed_nor_revocable(self, client, anon_client, db):
        bob = users_repo.create_user(db.conn, "bob", "pass123")
        raw_key = _create_api_key(db, bob.id, name="bobs-key")

        client.post(f"/api-keys/{_key_id(db, raw_key)}/revoke")

        assert "bobs-key" not in client.get("/api-keys").text
        assert _get_missing_job(anon_client, raw_key).status_code == 404


class TestApiAuthentication:
    @pytest.mark.parametrize(
        "authorization", [None, "Basic abc", "Bearer invalid", f"Bearer {API_KEY_PREFIX}{'0' * 64}"]
    )
    def test_a_request_without_a_valid_key_is_refused_before_its_body_is_read(self, anon_client, authorization):
        read = []

        def body():
            read.append(True)
            yield b"--b\r\n"

        headers = {"Content-Type": "multipart/form-data; boundary=b"}
        if authorization:
            headers["Authorization"] = authorization
        resp = anon_client.post("/api/v1/transcribe", content=body(), headers=headers)

        assert resp.status_code == 401
        assert resp.headers["WWW-Authenticate"] == "Bearer"
        assert not read

    def test_a_session_cookie_does_not_replace_the_key(self, client):
        assert client.get(f"/api/v1/jobs/{'0' * 32}").status_code == 401

    def test_the_key_of_a_deactivated_user_is_refused(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)
        users_repo.set_active(db.conn, test_user.id, False)

        assert _get_missing_job(anon_client, raw_key).status_code == 401

    def test_a_password_reset_revokes_the_keys_of_that_user_only(self, anon_client, db, test_user):
        bob = users_repo.create_user(db.conn, "bob", "pass123")
        reset_key, other_key = _create_api_key(db, bob.id), _create_api_key(db, test_user.id)

        users_repo.store_password_hash(db.conn, bob.id, users_repo.hash_password("new-password"))

        assert _get_missing_job(anon_client, reset_key).status_code == 401
        assert _get_missing_job(anon_client, other_key).status_code == 404


class TestApiTranscribe:
    @staticmethod
    def _transcribe(client, raw_key, filename="test.wav", content=b"\x00" * 1024):
        return client.post(
            "/api/v1/transcribe",
            headers={"Authorization": f"Bearer {raw_key}"},
            files={"file": (filename, io.BytesIO(content), "audio/wav")},
            data={"language": "zh"},
        )

    def test_transcribe_with_api_key(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        with patch("whisper_ui.web.routes.api.enqueue_pipeline") as enqueue:
            resp = self._transcribe(anon_client, raw_key)

        assert resp.status_code == 200
        job = db.get_job(resp.json()["job_id"])
        assert resp.json() == {"job_id": job.id, "status": "queued"}
        assert (job.status, job.owner_id, job.filename) == (JobStatus.QUEUED, test_user.id, "test.wav")
        assert Path(job.filepath).read_bytes() == b"\x00" * 1024
        assert enqueue.call_args.args[0].id == job.id

    def test_transcribe_reports_a_job_that_could_not_be_queued(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        with patch("whisper_ui.web.routes.api.enqueue_pipeline", side_effect=RuntimeError("redis: secret")):
            resp = self._transcribe(anon_client, raw_key)

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert [job.status for job in list_jobs(db)] == [JobStatus.FAILED]

    def test_transcribe_rejects_a_file_over_the_cap(self, app, anon_client, db, filestore, test_user):
        app.state.settings = app.state.settings.model_copy(update={"max_upload_size": 100})
        raw_key = _create_api_key(db, test_user.id)

        resp = self._transcribe(anon_client, raw_key, content=b"\x00" * 101)

        assert resp.status_code == 413
        assert list_jobs(db) == []

    def test_transcribe_reports_a_file_that_cannot_be_saved(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        resp = self._transcribe(anon_client, raw_key, filename="a" * 300 + ".wav")

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Failed to save the uploaded file"}
        assert list_jobs(db) == []

    def test_transcribe_without_a_model_uses_the_default_of_the_deployment(self, app, anon_client, db, test_user):
        app.state.settings = app.state.settings.model_copy(update={"whisper_model": "base"})
        with patch("whisper_ui.web.routes.api.enqueue_pipeline") as mock_enqueue:
            resp = anon_client.post(
                "/api/v1/transcribe",
                headers={"Authorization": f"Bearer {_create_api_key(db, test_user.id)}"},
                files={"file": ("test.mp3", b"\x00" * 100, "audio/mpeg")},
            )
        assert resp.status_code == 200
        assert mock_enqueue.call_args[0][0].model_name == "base"

    @pytest.mark.parametrize(("language", "expected"), [("en", BREEZE_MODEL), ("ko", FALLBACK_WHISPER_MODEL)])
    def test_transcribe_records_the_model_the_language_runs_on(self, anon_client, db, test_user, language, expected):
        raw_key = _create_api_key(db, test_user.id)
        with patch("whisper_ui.web.routes.api.enqueue_pipeline") as mock_enqueue:
            resp = anon_client.post(
                "/api/v1/transcribe",
                headers={"Authorization": f"Bearer {raw_key}"},
                files={"file": ("test.wav", io.BytesIO(b"\x00" * 1024), "audio/wav")},
                data={"language": language, "model_name": BREEZE_MODEL},
            )

        assert resp.status_code == 200
        assert mock_enqueue.call_args[0][0].model_name == expected

    def test_transcribe_unsupported_format(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)
        resp = anon_client.post(
            "/api/v1/transcribe",
            headers={"Authorization": f"Bearer {raw_key}"},
            files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
        )
        assert resp.status_code == 400

    def test_transcribe_no_file(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)
        resp = anon_client.post(
            "/api/v1/transcribe",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 422  # FastAPI validation error


class TestApiGetJob:
    def test_get_job_requires_auth(self, anon_client):
        resp = anon_client.get("/api/v1/jobs/abc123")
        assert resp.status_code == 401

    def test_get_job_not_found(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)
        resp = anon_client.get(
            "/api/v1/jobs/00000000000000000000000000000000",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 404

    def test_get_completed_job(self, anon_client, db, filestore, test_user):
        raw_key = _create_api_key(db, test_user.id)

        result = TranscriptResult(
            segments=[],
            language="zh",
            duration=10.0,
        )
        job = Job(status=JobStatus.COMPLETED, owner_id=test_user.id)
        db.insert_job(job)
        filestore.save_result(job.id, result)

        resp = anon_client.get(
            f"/api/v1/jobs/{job.id}",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "completed"
        assert "result" in data
        assert data["result"]["language"] == "zh"

    def test_progress_is_read_off_the_event_loop(self, anon_client, db, test_user):
        """Same rule as the pages: a Redis stall must hold up one request, not all of them."""
        raw_key = _create_api_key(db, test_user.id)
        job = Job(status=JobStatus.PROCESSING, owner_id=test_user.id)
        db.insert_job(job)

        def _get_progress_batch(_redis, _job_ids):
            with pytest.raises(RuntimeError, match="no running event loop"):
                asyncio.get_running_loop()
            return {job.id: {"progress": "0.5", "message": "working"}}

        with patch("whisper_ui.worker.progress.RedisProgressReporter.get_progress_batch", _get_progress_batch):
            resp = anon_client.get(f"/api/v1/jobs/{job.id}", headers={"Authorization": f"Bearer {raw_key}"})

        assert resp.json()["progress"] == 0.5

    def test_get_completed_job_without_its_transcript(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)
        job = Job(status=JobStatus.COMPLETED, owner_id=test_user.id)
        db.insert_job(job)

        data = anon_client.get(f"/api/v1/jobs/{job.id}", headers={"Authorization": f"Bearer {raw_key}"}).json()

        assert (data["status"], data["result"]) == ("completed", None)
        assert data["error"]

    def test_get_failed_job(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        job = Job(status=JobStatus.FAILED, error="Something went wrong", owner_id=test_user.id)
        db.insert_job(job)

        resp = anon_client.get(
            f"/api/v1/jobs/{job.id}",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "failed"
        assert data["error"] == "Something went wrong"

    def test_get_job_owner_isolation(self, anon_client, db, test_user):
        """A user cannot see another user's job."""
        other_user = users_repo.create_user(db.conn, "bob", "pass123")
        raw_key = _create_api_key(db, test_user.id)

        job = Job(status=JobStatus.COMPLETED, owner_id=other_user.id)
        db.insert_job(job)

        resp = anon_client.get(
            f"/api/v1/jobs/{job.id}",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 404
