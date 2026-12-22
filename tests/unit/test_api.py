"""Tests for the /api/v1 programmatic endpoints."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import authed_test_client
from whisper_ui.core.languages import BREEZE_MODEL, FALLBACK_WHISPER_MODEL
from whisper_ui.core.models import Job, JobStatus, TranscriptResult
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


class TestApiKeyManagement:
    def test_create_key_requires_auth(self, anon_client):
        resp = anon_client.post("/api/v1/keys", data={"name": "test"})
        assert resp.status_code == 401

    def test_create_and_list_keys(self, client, db):
        resp = client.post("/api/v1/keys", data={"name": "my-key"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["key"].startswith(API_KEY_PREFIX)
        assert data["name"] == "my-key"

        resp = client.get("/api/v1/keys")
        assert resp.status_code == 200
        keys = resp.json()["keys"]
        assert len(keys) == 1
        assert keys[0]["name"] == "my-key"
        assert keys[0]["is_active"] is True

    def test_revoke_key(self, client, db):
        client.post("/api/v1/keys", data={"name": "revoke-me"})

        keys = client.get("/api/v1/keys").json()["keys"]
        key_id = keys[0]["id"]

        resp = client.delete(f"/api/v1/keys/{key_id}")
        assert resp.status_code == 200

        keys = client.get("/api/v1/keys").json()["keys"]
        assert keys[0]["is_active"] is False


class TestApiTranscribe:
    def test_transcribe_requires_auth(self, anon_client):
        resp = anon_client.post("/api/v1/transcribe")
        assert resp.status_code == 401

    def test_transcribe_invalid_key(self, anon_client):
        resp = anon_client.post(
            "/api/v1/transcribe",
            headers={"Authorization": "Bearer invalid_key"},
        )
        assert resp.status_code == 401

    def test_transcribe_bad_format_key(self, anon_client):
        resp = anon_client.post(
            "/api/v1/transcribe",
            headers={"Authorization": "Bearer notavalidprefix_abc"},
        )
        assert resp.status_code == 401

    def test_transcribe_with_api_key(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        audio_content = b"\x00" * 1024
        resp = anon_client.post(
            "/api/v1/transcribe",
            headers={"Authorization": f"Bearer {raw_key}"},
            files={"file": ("test.wav", io.BytesIO(audio_content), "audio/wav")},
            data={"language": "zh"},
        )
        # Enqueue will fail (mock redis), but auth should pass
        assert resp.status_code in (200, 500)
        if resp.status_code == 200:
            data = resp.json()
            assert "job_id" in data
            assert data["status"] == "queued"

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
        from whisper_ui.storage import users_repo

        other_user = users_repo.create_user(db.conn, "bob", "pass123")
        raw_key = _create_api_key(db, test_user.id)

        job = Job(status=JobStatus.COMPLETED, owner_id=other_user.id)
        db.insert_job(job)

        resp = anon_client.get(
            f"/api/v1/jobs/{job.id}",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 404


class TestApiKeyRevocation:
    def test_revoked_key_cannot_access(self, anon_client, db, test_user):
        raw_key = _create_api_key(db, test_user.id)

        # Revoke
        db.conn.execute(
            "UPDATE api_keys SET is_active = 0 WHERE key_hash = ?",
            (hash_api_key(raw_key),),
        )
        db.conn.commit()

        resp = anon_client.get(
            "/api/v1/jobs/00000000000000000000000000000000",
            headers={"Authorization": f"Bearer {raw_key}"},
        )
        assert resp.status_code == 401
