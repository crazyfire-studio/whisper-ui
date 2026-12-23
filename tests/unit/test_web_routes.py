from __future__ import annotations

import asyncio
import re
from unittest.mock import MagicMock, patch

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError

from tests.conftest import authed_test_client, flash_messages
from tests.helpers.store import list_jobs, save_upload
from whisper_ui.core.constants import DEFAULT_JOBS_PER_PAGE, MAX_BATCH_SIZE, MULTIPART_HEADROOM_BYTES
from whisper_ui.core.languages import BREEZE_MODEL, FALLBACK_WHISPER_MODEL, LANGUAGE_LABELS
from whisper_ui.core.models import Job, JobStatus, Segment, TranscriptResult
from whisper_ui.ui import labels as ui_labels
from whisper_ui.web.app import create_app
from whisper_ui.web.deps import _format_relative_time, _format_time, make_content_disposition
from whisper_ui.web.validation import MAX_NUM_SPEAKERS


@pytest.fixture
def app(settings, db, filestore, test_user):
    application = create_app()
    application.state.settings = settings
    application.state.db = db
    application.state.filestore = filestore
    application.state.redis = MagicMock()
    # Mock redis.hgetall to return empty dict (no progress data)
    application.state.redis.hgetall.return_value = {}
    # The middleware skips bootstrap mode once an admin exists. Tests
    # create users explicitly via fixtures, so flipping this latch up
    # front avoids /register?bootstrap=1 redirects before the first request.
    application.state.bootstrap_done = True

    # Convenience: existing tests build jobs via db.insert_job(Job(...))
    # without an owner_id, which would make them invisible to the authed
    # `client` (alice) after the owner-gate landed. Patch the insert so a
    # missing owner_id silently defaults to alice — explicit ownership in
    # new tests still wins. test_database.py uses the bare `db` fixture
    # from conftest.py and is unaffected.
    original_insert = db.insert_job

    def insert_with_default_owner(job):
        if job.owner_id is None:
            job.owner_id = test_user.id
        original_insert(job)

    db.insert_job = insert_with_default_owner
    return application


@pytest.fixture
def client(app, test_user):
    return authed_test_client(app, test_user)


@pytest.fixture
def admin_client(app, test_admin):
    return authed_test_client(app, test_admin)


def _create_completed_job(db, filestore) -> Job:
    result = TranscriptResult(
        segments=[],
        language="zh",
        duration=60.0,
    )
    job = Job(filename="test.mp3", status=JobStatus.COMPLETED, language="zh")
    result_path = filestore.save_result(job.id, result)
    job.result_path = str(result_path)
    db.insert_job(job)
    return job


def _create_transcript(db, filestore, segments: list[Segment], **job_fields) -> Job:
    result = TranscriptResult(segments=segments, language="zh", duration=segments[-1].end if segments else 60.0)
    job = Job(filename="talk.mp3", status=JobStatus.COMPLETED, language="zh", **job_fields)
    job.result_path = str(filestore.save_result(job.id, result))
    db.insert_job(job)
    return job


def _give_media(filestore, job: Job) -> None:
    """Put the job's audio on disk where the viewer and re-transcribe look for it."""
    filestore.prepare_upload_path(job.id, "audio.m4a").write_bytes(b"fake audio")


def _create_failed_job(db, *, source_url: str | None = None) -> Job:
    job = Job(filename="fail.mp3", status=JobStatus.FAILED, error="test error", source_url=source_url)
    db.insert_job(job)
    return job


def _completed_upload_job_with_audio(db, filestore, *, filename: str = "meeting.mp3") -> Job:
    """A COMPLETED upload job with both its source audio and result on disk."""
    result = TranscriptResult(segments=[], language="zh", duration=60.0)
    job = Job(filename=filename, status=JobStatus.COMPLETED, language="zh", model_name="large-v3")
    save_upload(filestore, job.id, filename, b"original audio bytes")
    job.filepath = str(filestore.get_upload_path(job.id, filename))
    job.result_path = str(filestore.save_result(job.id, result))
    db.insert_job(job)
    return job


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


class TestSecurityHeaders:
    def test_response_carries_csp_and_base_headers(self, client):
        resp = client.get("/jobs")
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "SAMEORIGIN"
        csp = resp.headers["Content-Security-Policy"]
        assert "default-src 'self'" in csp
        assert "object-src 'none'" in csp
        assert "frame-ancestors 'self'" in csp
        assert "https://cdn.jsdelivr.net" in csp
        assert "'nonce-" in csp

    def test_inline_scripts_carry_the_response_nonce(self, client):
        resp = client.get("/jobs")
        csp = resp.headers["Content-Security-Policy"]
        nonce = csp.split("'nonce-", 1)[1].split("'", 1)[0]
        assert nonce  # non-empty per-request nonce
        # The page's inline <script> blocks must carry the same nonce or the
        # browser would refuse to run them under this CSP.
        assert f'<script nonce="{nonce}">' in resp.text

    def test_nonce_differs_per_request(self, client):
        first = client.get("/jobs").headers["Content-Security-Policy"]
        second = client.get("/jobs").headers["Content-Security-Policy"]
        assert first != second

    def test_csp_allows_google_fonts(self, client):
        """base.html / shared_viewer.html load Noto Sans TC from Google Fonts;
        the CSP must allow those hosts or the font is blocked on every page that
        extends base (the /login-only check that shipped originally missed this)."""
        csp = client.get("/jobs").headers["Content-Security-Policy"]
        assert "https://fonts.googleapis.com" in csp  # the CSS
        assert "https://fonts.gstatic.com" in csp  # the font files

    def test_csp_covers_every_external_host_referenced_by_templates(self):
        """Guard against a future template pulling in an off-origin resource the
        CSP does not allow. Every external https host referenced by a template
        (minus SVG xmlns, which is not fetched) must appear in the CSP."""
        import pathlib
        import re

        from whisper_ui.web.app import _build_csp

        csp = _build_csp("test-nonce")
        templates_dir = pathlib.Path(__file__).resolve().parents[2] / "src/whisper_ui/web/templates"
        hosts = set()
        for tpl in templates_dir.rglob("*.html"):
            for url in re.findall(r"https://[a-zA-Z0-9._-]+", tpl.read_text()):
                host = url[len("https://") :]
                if host != "www.w3.org":  # SVG namespace URI, not a fetched resource
                    hosts.add("https://" + host)
        missing = sorted(h for h in hosts if h not in csp)
        assert missing == [], f"templates reference hosts not allowed by the CSP: {missing}"


class TestApiSchemaAndErrors:
    @pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
    def test_api_schema_pages_are_not_served(self, client, path):
        assert client.get(path).status_code == 404

    def test_unhandled_error_response_carries_request_id_and_security_headers(self, app, client, caplog):
        def boom():
            raise RuntimeError("/secret/path exploded")

        app.add_api_route("/boom-for-test", boom)
        with caplog.at_level("ERROR", logger="whisper_ui.web.app"):
            resp = client.get("/boom-for-test", headers={"X-Request-ID": "deadbeefcafe"})

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal Server Error"}
        assert resp.headers["X-Request-ID"] == "deadbeefcafe"
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Frame-Options"] == "SAMEORIGIN"
        record = next(r for r in caplog.records if "Unhandled error" in r.getMessage())
        assert record.request_id == "deadbeefcafe"


class TestMetricsEndpoint:
    def test_metrics_returns_prometheus_exposition(self, client):
        # app fixture uses a MagicMock redis, so the RQ gauges degrade out; the
        # SQLite job metric must still render and the scrape must be 200.
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "text/plain" in resp.headers["content-type"]
        assert "whisper_jobs_total" in resp.text

    def test_metrics_open_by_default(self, client):
        # No METRICS_TOKEN configured -> open (backward-compatible).
        assert client.get("/metrics").status_code == 200

    def test_metrics_requires_bearer_token_when_configured(self, client, app):
        app.state.settings = app.state.settings.model_copy(update={"metrics_token": "scrape-secret"})

        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = client.get("/metrics", headers={"Authorization": "Bearer scrape-secret"})
        assert ok.status_code == 200
        assert "whisper_jobs_total" in ok.text


class TestDashboardRoutes:
    def test_root_serves_dashboard(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert f'<h1 class="sr-only">{ui_labels.NAV_DASHBOARD}</h1>' in resp.text

    def test_dashboard_active_fragment(self, client):
        resp = client.get("/dashboard/active")
        assert resp.status_code == 200

    @pytest.mark.parametrize("path", ["/", "/dashboard/active"])
    def test_home_describes_one_moment_when_a_job_finishes_while_redis_answers(self, client, db, path):
        job = Job(filename="finishing.mp3", status=JobStatus.PROCESSING)
        db.insert_job(job)

        async def _to_thread(*args):
            job.status = JobStatus.COMPLETED
            db.update_job(job)
            return {}

        with patch("whisper_ui.web.progress_stages.asyncio.to_thread", _to_thread):
            html = client.get(path).text

        assert db.get_job(job.id).status == JobStatus.COMPLETED
        assert f'id="dashboard-active-{job.id}"' in html
        assert ui_labels.HOME_ACTIVE_COUNT.format(count=1) in html
        assert ui_labels.DASHBOARD_RECENT_SECTION not in html

    def test_dashboard_polls_slowly_when_idle(self, client, db):
        resp = client.get("/")
        assert resp.status_code == 200
        assert 'hx-trigger="every 30s, refreshJobList from:body"' in resp.text

    def test_dashboard_polls_fast_when_active(self, client, db):
        db.insert_job(Job(filename="active.mp3", status=JobStatus.PROCESSING, language="zh"))
        resp = client.get("/")
        assert resp.status_code == 200
        assert 'hx-trigger="every 5s, refreshJobList from:body"' in resp.text

    def test_dashboard_active_fragment_carries_idle_trigger(self, client, db):
        """Regression: the fragment must include its own wrapper + hx-trigger
        so the interval gets recomputed on every poll. Previously the trigger
        was pinned to whatever dashboard.html chose on initial render."""
        resp = client.get("/dashboard/active")
        assert resp.status_code == 200
        assert 'id="dashboard-active"' in resp.text
        assert 'hx-trigger="every 30s, refreshJobList from:body"' in resp.text
        assert 'hx-swap="morph:outerHTML"' in resp.text

    def test_active_section_tracks_only_the_jobs_own_stages(self, client, db):
        job = Job(filename="meeting.m4a", status=JobStatus.PROCESSING, language="zh", enable_diarization=True)
        db.insert_job(job)
        # A message the old string matching would have read as the download stage.
        progress = {job.id: {"progress": "0.3", "message": "正在下載音訊..."}}
        with patch("whisper_ui.worker.progress.RedisProgressReporter.get_progress_batch", return_value=progress):
            html = client.get("/dashboard/active").text

        labels = re.search(r'<div class="track-labels".*?</div>', html, re.S).group(0)
        names = [name.strip() for name in re.findall(r">(?:<svg.*?</svg>)?([^<>]+)</span>", labels, re.S)]
        assert names == ["轉檔", "轉錄", "說話者"]
        assert '<span class="is-current">轉錄' in labels

    def test_active_section_puts_jobs_in_lanes_by_stage(self, client, db):
        downloading = Job(filename="talk", status=JobStatus.PROCESSING, source_url="https://youtu.be/dQw4w9WgXcQ")
        transcribing = Job(filename="meeting.m4a", status=JobStatus.PROCESSING)
        db.insert_job(downloading)
        db.insert_job(transcribing)
        progress = {downloading.id: {"progress": "0.1"}, transcribing.id: {"progress": "0.5"}}
        with patch("whisper_ui.worker.progress.RedisProgressReporter.get_progress_batch", return_value=progress):
            html = client.get("/dashboard/active").text

        io_lane = html.index(ui_labels.HOME_LANE_IO)
        assert (
            html.index(f'id="dashboard-active-{transcribing.id}"')
            < io_lane
            < html.index(f'id="dashboard-active-{downloading.id}"')
        )

    def test_active_section_counts_every_running_job_beyond_the_ones_it_shows(self, client, db):
        for i in range(7):
            db.insert_job(Job(filename=f"run-{i}.m4a", status=JobStatus.PROCESSING))

        html = client.get("/dashboard/active").text

        assert ui_labels.HOME_ACTIVE_COUNT.format(count=7) in html
        assert html.count('id="dashboard-active-') == 5
        assert ui_labels.HOME_PROCESSING_MORE.format(count=2) in html
        assert 'href="/jobs?status=processing"' in html

    def test_active_section_lists_the_oldest_queued_jobs_first(self, client, db):
        for name, created in [("third", "2026-12-02T03"), ("first", "2026-12-02T01"), ("second", "2026-12-02T02")]:
            job = Job(filename=name, status=JobStatus.QUEUED)
            job.created_at = f"{created}:00:00+00:00"
            db.insert_job(job)
        db.insert_job(Job(filename="fourth", status=JobStatus.QUEUED))

        html = client.get("/dashboard/active").text

        queue = re.search(r"<ol class=\"flex flex-col gap-1\">.*?</ol>", html, re.S).group(0)
        assert re.findall(r'title="([^"]+)"', queue) == ["first", "second", "third"]
        assert ui_labels.HOME_QUEUED_MORE.format(count=1) in html

    def test_dashboard_active_fragment_switches_to_fast_trigger(self, client, db):
        """Fragment requested while a job is active must return the fast
        trigger, proving the swap path picks up state transitions."""
        db.insert_job(Job(filename="active.mp3", status=JobStatus.PROCESSING, language="zh"))
        resp = client.get("/dashboard/active")
        assert resp.status_code == 200
        assert 'id="dashboard-active"' in resp.text
        assert 'hx-trigger="every 5s, refreshJobList from:body"' in resp.text

    def test_dashboard_active_poll_wrapper_is_quiet(self, client):
        """Regression: a background poll tick is not a user action, so the
        wrapper must opt out of the global page loader via data-quiet-poll
        (the loader animating every tick read as constant page reloads)."""
        resp = client.get("/dashboard/active")
        assert resp.status_code == 200
        opening_tag = resp.text.split('id="dashboard-active"', 1)[1].split(">", 1)[0]
        assert "data-quiet-poll" in opening_tag

    def test_home_hosts_the_composer_and_opens_the_requested_source(self, client):
        html = client.get("/?mode=url").text

        assert 'id="composer-title"' in html
        assert "tab: 'url'" in html

    def test_old_upload_link_redirects_home_keeping_its_query(self, client):
        resp = client.get("/upload?mode=url&error=no_url", follow_redirects=False)

        assert resp.status_code == 303
        assert resp.headers["location"] == "/?mode=url&error=no_url"

    def test_sidebar_has_no_separate_upload_entry(self, client):
        html = client.get("/").text

        assert 'href="/upload"' not in html

    def test_home_lists_failed_jobs_with_retry_above_the_composer(self, client, db):
        db.insert_job(Job(filename="broken.mp3", status=JobStatus.FAILED, error="音訊前處理失敗。"))

        html = client.get("/").text

        assert html.index('id="attention-title"') < html.index('id="composer-title"')
        assert ui_labels.HOME_ATTENTION_TITLE.format(count=1) in html
        assert re.search(r'hx-post="/jobs/[0-9a-f]+/retry"', html)

    def test_attention_shows_the_latest_failures_first(self, client, db):
        """A job submitted first that failed last must not hide behind three
        failures submitted after it."""
        late = Job(filename="late.m4a", status=JobStatus.FAILED, error="boom")
        late.created_at, late.updated_at = "2026-12-01T00:00:00+00:00", "2026-12-01T05:00:00+00:00"
        db.insert_job(late)
        for i in range(3):
            early = Job(filename=f"early-{i}.m4a", status=JobStatus.FAILED, error="boom")
            early.created_at, early.updated_at = f"2026-12-01T01:0{i}:00+00:00", f"2026-12-01T02:0{i}:00+00:00"
            db.insert_job(early)

        html = client.get("/").text

        attention = html[html.index('<div id="home-attention"') : html.index('id="composer-title"')]
        assert re.findall(r'hx-post="/jobs/([0-9a-f]+)/retry"', attention)[0] == late.id

    def test_home_flags_only_recent_quality_warnings(self, client, db):
        recent = Job(filename="new.wav", status=JobStatus.COMPLETED, quality_warning="38% 重複")
        old = Job(filename="old.wav", status=JobStatus.COMPLETED, quality_warning="41% 重複")
        old.updated_at = "2000-01-01T00:00:00+00:00"
        db.insert_job(recent)
        db.insert_job(old)

        html = client.get("/dashboard/active").text

        attention = html[html.index('<div id="home-attention"') : html.index('<div id="home-recent"')]
        assert f'href="/viewer/{recent.id}"' in attention
        assert f'href="/viewer/{old.id}"' not in attention

    def test_home_shows_no_attention_section_when_nothing_needs_action(self, client):
        html = client.get("/").text

        assert '<div id="home-attention">' in html
        assert 'id="attention-title"' not in html

    def test_a_job_failing_between_polls_brings_its_retry_with_the_next_poll(self, client, db):
        """The strip's attention figure links to the list, so both must arrive
        in the same poll; the list used to wait for a refreshJobList."""
        job = Job(filename="meeting.m4a", status=JobStatus.PROCESSING)
        db.insert_job(job)
        assert 'id="attention-title"' not in client.get("/").text
        job.status = JobStatus.FAILED
        job.error = "音訊前處理失敗。"
        db.update_job(job)

        html = client.get("/dashboard/active").text

        attention = html[html.index('<div id="home-attention"') :]
        assert attention.startswith('<div id="home-attention" hx-swap-oob="morph">')
        assert 'id="attention-title"' in attention
        assert f'hx-post="/jobs/{job.id}/retry"' in attention
        assert 'href="#attention-title"' in html

    def test_home_summary_counts_active_and_todays_jobs(self, client, db):
        db.insert_job(Job(filename="a.mp3", status=JobStatus.PROCESSING))
        db.insert_job(Job(filename="b.mp3", status=JobStatus.QUEUED))
        db.insert_job(Job(filename="c.mp3", status=JobStatus.COMPLETED))

        html = client.get("/").text

        assert ui_labels.HOME_ACTIVE_SUB.format(processing=1, queued=1) in html
        figures = re.findall(r'<span class="home-strip-figure">(\d+)</span>', html)
        assert figures == ["2", "0", "1"]

    def test_home_summary_follows_a_retry_through_the_active_fragment(self, client, db):
        """The strip updates out of band with the in-progress section, which a
        retry's refreshJobList refetches, so it never keeps the old failure."""
        job = Job(filename="broken.mp3", status=JobStatus.FAILED, error="test error")
        db.insert_job(job)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline"):
            client.post(f"/jobs/{job.id}/retry")

        html = client.get("/dashboard/active").text

        strip = re.search(r'<div id="home-strip"[^>]*>.*</section>\s*</div>', html, re.S).group(0)
        assert re.findall(r'<span class="home-strip-figure">(\d+)</span>', strip) == ["1", "0", "0"]

    def test_home_polls_morph_the_summary_strip_so_its_links_keep_focus(self, client, db):
        """A plain out-of-band swap replaced the strip's links every 5 seconds
        and dropped keyboard focus back to the page."""
        db.insert_job(Job(filename="a.mp3", status=JobStatus.PROCESSING))

        html = client.get("/dashboard/active").text

        assert '<div id="home-strip" class="contents" hx-swap-oob="morph">' in html

    def test_a_job_finishing_between_polls_moves_to_recent_with_the_next_poll(self, client, db):
        job = Job(filename="meeting.m4a", status=JobStatus.PROCESSING)
        db.insert_job(job)
        assert f'href="/viewer/{job.id}"' not in client.get("/").text
        job.status = JobStatus.COMPLETED
        db.update_job(job)

        html = client.get("/dashboard/active").text

        recent = html[html.index('<div id="home-recent"') :]
        assert recent.startswith('<div id="home-recent" class="contents" hx-swap-oob="morph">')
        assert f'href="/viewer/{job.id}"' in recent

    def test_recent_leads_with_the_latest_to_finish(self, client, db):
        """A long job submitted first and finished last still shows, ahead of
        five shorter ones submitted after it that filled the list."""
        long_job = Job(filename="long.m4a", status=JobStatus.COMPLETED)
        long_job.created_at, long_job.updated_at = "2026-12-01T00:00:00+00:00", "2026-12-01T05:00:00+00:00"
        db.insert_job(long_job)
        for i in range(5):
            short = Job(filename=f"short-{i}.m4a", status=JobStatus.COMPLETED)
            short.created_at, short.updated_at = f"2026-12-01T01:0{i}:00+00:00", f"2026-12-01T02:0{i}:00+00:00"
            db.insert_job(short)

        html = client.get("/").text

        recent = html[html.index('<div id="home-recent"') :]
        assert re.findall(r'href="/viewer/([0-9a-f]+)"', recent)[0] == long_job.id

    def test_the_empty_state_leaves_with_the_first_job(self, client, db):
        assert ui_labels.HOME_EMPTY in client.get("/").text
        db.insert_job(Job(filename="meeting.m4a", status=JobStatus.PROCESSING))

        html = client.get("/dashboard/active").text

        assert '<div id="home-recent" class="contents" hx-swap-oob="morph">' in html
        assert ui_labels.HOME_EMPTY not in html

    def test_home_page_renders_the_summary_strip_in_place(self, client, db):
        db.insert_job(Job(filename="a.mp3", status=JobStatus.COMPLETED))

        html = client.get("/").text

        assert '<div id="home-strip" class="contents">' in html


class TestUploadRoutes:
    def test_upload_page(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert ui_labels.UPLOAD_HEADER in resp.text

    def test_upload_page_selects_the_default_model_and_names_its_languages(self, client, app):
        app.state.settings = app.state.settings.model_copy(update={"whisper_model": BREEZE_MODEL})
        html = client.get("/upload").text

        assert f'<option value="{BREEZE_MODEL}" selected>' in html
        assert ui_labels.UPLOAD_MODEL_BREEZE_HINT in html

    def test_upload_page_defaults_to_files_tab(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "tab: 'files'" in resp.text

    def test_upload_page_selects_url_tab_from_mode_query(self, client):
        resp = client.get("/?mode=url")

        assert resp.status_code == 200
        assert "tab: 'url'" in resp.text

    def test_upload_page_folder_mode_lands_on_files_tab(self, client):
        # Folders share the files drop zone now; older links with this mode
        # must still open it.
        resp = client.get("/?mode=folder")

        assert resp.status_code == 200
        assert "tab: 'files'" in resp.text

    def test_upload_page_sends_files_through_one_named_input(self, client):
        html = client.get("/").text

        assert html.count('name="files"') == 1
        folder_input = re.search(r'<input type="file" id="upload-folder"[^>]*>', html, re.S).group(0)
        assert "webkitdirectory" in folder_input
        assert "name=" not in folder_input

    def test_home_form_uploads_files_without_javascript(self, client):
        """Without JavaScript the :action binding never runs, and / only answers GET."""
        html = client.get("/").text

        form = re.search(r'<form method="post"[^>]*x-data="uploadForm\(\)"[^>]*>', html, re.S).group(0)
        assert 'action="/upload"' in form
        assert 'enctype="multipart/form-data"' in form

    def test_upload_page_file_pickers_are_reachable_by_keyboard(self, client):
        """WCAG 2.1.1: each picker's input sits inside its label and stays focusable;
        display:none (class "hidden") would take it out of the tab order."""
        html = client.get("/").text

        for input_id in ("upload-files", "upload-folder"):
            picker = re.search(rf'<label class="btn[^"]*">(?:(?!</label>).)*id="{input_id}"[^>]*>', html, re.S)
            assert picker, input_id
            field = re.search(rf'<input type="file" id="{input_id}"[^>]*>', html, re.S).group(0)
            assert 'class="sr-only"' in field
            assert 'class="hidden"' not in field

    def test_upload_page_states_the_limits_before_upload(self, client, settings):
        html = client.get("/").text

        assert f"一次最多 {MAX_BATCH_SIZE} 個" in html
        assert f"maxBatch: {MAX_BATCH_SIZE}," in html

    def test_upload_progress_is_shown_in_place_with_a_cancel(self, client):
        html = client.get("/").text

        assert ui_labels.UPLOAD_CANCEL in html
        assert "cancelUpload()" in html

    def test_upload_page_falls_back_to_files_for_unknown_mode(self, client):
        """An unrecognised mode is a UX hint, not a hard error — fall back
        to the files tab rather than 4xx."""
        resp = client.get("/?mode=bogus")
        assert resp.status_code == 200
        assert "tab: 'files'" in resp.text

    def test_upload_page_renders_invalid_content_error(self, client):
        """The invalid_content redirect must render its message, not an empty
        alert (the template previously had no branch for this error code)."""
        resp = client.get("/?error=invalid_content&name=evil.mp3")
        assert resp.status_code == 200
        assert "不是有效的音訊或影片" in resp.text
        assert "evil.mp3" in resp.text


class TestJobsRoutes:
    def test_job_routes_do_not_offload_db_calls_to_threads(self):
        """DB thread-safety contract: app.state.db is one shared SQLite
        connection used only from the event-loop thread, so the atomic
        retry/delete helpers must run on the loop — never inside
        asyncio.to_thread, which would put a second thread on that connection.
        Guards against reintroducing the to_thread(db.*) pattern.
        """
        import inspect
        import re

        from whisper_ui.web.routes import jobs as jobs_module

        offloaded = re.findall(r"to_thread\(\s*db\.\w+", inspect.getsource(jobs_module))
        assert offloaded == [], f"DB calls must stay on the event loop, found offloaded: {offloaded}"

    @pytest.mark.parametrize(
        "path", ["/", "/dashboard/active", "/jobs", "/jobs/list", "/viewer/{id}", "/viewer/{id}/progress"]
    )
    def test_progress_is_read_off_the_event_loop(self, client, db, path):
        """A Redis stall must hold up one request, not every request of the process."""
        job = Job(filename="running.mp3", status=JobStatus.PROCESSING)
        db.insert_job(job)
        on_event_loop = []

        def _get_progress_batch(_redis, _job_ids):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                on_event_loop.append(False)
            else:
                on_event_loop.append(True)
            return {}

        with patch("whisper_ui.worker.progress.RedisProgressReporter.get_progress_batch", _get_progress_batch):
            assert client.get(path.format(id=job.id)).status_code == 200

        assert on_event_loop == [False]

    @pytest.mark.parametrize(
        ("path", "shown"),
        [
            ("/jobs", "<span>42%</span>"),
            ("/dashboard/active", 'class="is-current">轉錄'),
            ("/viewer/{id}/progress", '<strong class="font-medium tabular-nums">轉錄'),
        ],
    )
    def test_a_running_job_keeps_its_progress_while_redis_cannot_be_read(self, app, client, db, path, shown):
        job = Job(filename="running.mp3", status=JobStatus.PROCESSING, progress=0.42, progress_message="轉錄中")
        db.insert_job(job)
        app.state.redis.pipeline.side_effect = RedisError("down")

        assert shown in client.get(path.format(id=job.id)).text

    @pytest.mark.parametrize(
        ("status", "query", "polls"),
        [
            (JobStatus.QUEUED, "", True),
            (JobStatus.PROCESSING, "", True),
            (JobStatus.PROCESSING, "completed", True),
            (JobStatus.COMPLETED, "completed", False),
            (JobStatus.FAILED, "", False),
        ],
    )
    def test_job_list_polls_only_while_the_user_has_an_active_job(self, client, db, status, query, polls):
        db.insert_job(Job(filename="a.mp3", status=status))
        db.insert_job(Job(filename="other-user.mp3", status=JobStatus.PROCESSING, owner_id=999))

        html = client.get(f"/jobs/list?status={query}").text

        assert ("every 3s" in html) is polls

    @pytest.mark.parametrize(("query", "matching"), [("", 2), ("completed", 1)])
    def test_job_list_pages_count_only_the_filtered_jobs(self, client, db, query, matching):
        for _ in range(DEFAULT_JOBS_PER_PAGE):
            db.insert_job(Job(filename="a.mp3", status=JobStatus.COMPLETED))
        db.insert_job(Job(filename="b.mp3", status=JobStatus.COMPLETED))
        db.insert_job(Job(filename="c.mp3", status=JobStatus.FAILED))

        html = client.get(f"/jobs/list?status={query}").text

        count = DEFAULT_JOBS_PER_PAGE + matching
        assert ui_labels.JOBS_PAGE_INFO.format(current=1, total=2, count=count) in html

    def test_jobs_page_empty(self, client):
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert "任務列表" in resp.text

    def test_jobs_page_has_idempotent_store(self, client):
        # The shared interactions partial must register the bulk store even
        # after Alpine has started.
        resp = client.get("/jobs")
        assert "if (window.Alpine) registerJobSelectionStore()" in resp.text

    def test_jobs_bulk_confirm_uses_v2_modal_not_native_confirm(self, client):
        # Bulk retry/delete should open the shared confirm modal, matching the
        # per-row/batch actions, rather than a native window.confirm.
        resp = client.get("/jobs")
        assert "window.confirm(" not in resp.text  # no native confirm *call*
        assert "onConfirm: () => this._runBulk(action)" in resp.text

    def test_jobs_page_htmx_request_does_not_consume_flash(self, client):
        # Queue a flash via an upload, then fetch /jobs as an htmx request:
        # partial fetches must not pop a pending flash.
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            client.post(
                "/upload",
                data={"language": "zh", "model_name": "large-v3", "num_speakers": "0"},
                files=[("files", ("test.mp3", b"fake audio data", "audio/mpeg"))],
                follow_redirects=False,
            )
        htmx_resp = client.get("/jobs", headers={"HX-Request": "true"})
        assert 'id="flash-data"' not in htmx_resp.text
        # The flash survives and shows on the next genuine full-page load.
        full_resp = client.get("/jobs")
        assert 'id="flash-data"' in full_resp.text

    def test_jobs_list_fragment(self, client):
        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        assert "job-list-wrapper" in resp.text

    def test_status_chips_active_filter_is_valid_alpine(self, client):
        """Regression: |tojson wraps the status in literal double quotes, which
        terminate the double-quoted x-data attribute early and break Alpine.
        The filter value must be a single-quoted JS literal instead."""
        resp = client.get("/jobs?status=completed")
        assert resp.status_code == 200
        assert "activeFilter: 'completed'" in resp.text
        assert 'activeFilter: "completed"' not in resp.text

    def test_jobs_list_wrapper_morph_swap_spec_has_no_whitespace(self, client):
        """Regression: htmx tokenizes hx-swap on whitespace, so a space inside
        the morph config truncated the swap style — the morph extension never
        matched it and htmx silently fell back to innerHTML, nesting a fresh
        wrapper inside the old one and destroying every DOM state (open
        dropdown, focus, scroll, text selection) on each 3s poll."""
        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        opening_tag = resp.text.split('id="job-list-wrapper"', 1)[1].split(">", 1)[0]
        swap_value = opening_tag.split('hx-swap="', 1)[1].split('"', 1)[0]
        assert swap_value.startswith("morph:")
        assert " " not in swap_value

    def test_jobs_list_fragment_resets_invalid_status(self, client):
        """Parity with jobs_page and admin_jobs_list_fragment: an unknown
        status is reset to empty so the poll does not keep re-requesting with
        a bogus filter baked into the wrapper's hx-get URL."""
        resp = client.get("/jobs/list?status=bogus")
        assert resp.status_code == 200
        assert "status=bogus" not in resp.text
        opening_tag = resp.text.split('id="job-list-wrapper"', 1)[1].split(">", 1)[0]
        assert "?status=&page=0" in opening_tag

    def test_jobs_list_poll_wrapper_is_quiet(self, client):
        """Regression: the 3s poll must not animate the global page loader —
        users read the every-tick animation as the whole page reloading. The
        wrapper opts out via data-quiet-poll (guard lives in base.html)."""
        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        opening_tag = resp.text.split('id="job-list-wrapper"', 1)[1].split(">", 1)[0]
        assert "data-quiet-poll" in opening_tag
        assert "hx-trigger=" in opening_tag

    def test_jobs_pagination_buttons_do_not_carry_quiet_attr(self, client, db):
        """User-initiated requests from *inside* the polling wrapper (the
        pagination buttons) must keep loader feedback: the quiet opt-out is
        matched on the requesting element itself, never inherited."""
        for i in range(21):  # one over DEFAULT_JOBS_PER_PAGE so pagination renders
            db.insert_job(Job(filename=f"page{i}.mp3", status=JobStatus.COMPLETED, language="zh"))
        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        button_tags = [seg.split(">", 1)[0] for seg in resp.text.split("<button")[1:]]
        pagination_tags = [tag for tag in button_tags if 'hx-target="#job-list-wrapper"' in tag]
        assert pagination_tags  # pagination actually rendered
        assert all("data-quiet-poll" not in tag for tag in pagination_tags)

    def test_page_loader_guards_quiet_poll(self, client):
        """The base layout's loader listeners must skip quiet-poll requests;
        without the guard the data-quiet-poll attribute is inert."""
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert "function isQuietPoll(evt)" in resp.text
        assert "hasAttribute('data-quiet-poll')" in resp.text

    def test_error_toasts_guard_quiet_poll(self, client):
        """A failed background poll retries on the next tick; toasting it
        every 3s during a backend hiccup buries the user in error popups.
        Both error handlers must skip quiet-poll requests."""
        resp = client.get("/jobs")
        assert resp.status_code == 200
        send_error_handler = resp.text.split("htmx:sendError", 1)[1].split("});", 1)[0]
        assert "if (isQuietPoll(evt)) return;" in send_error_handler
        response_error_handler = resp.text.split("htmx:responseError", 1)[1].split("});", 1)[0]
        assert "if (isQuietPoll(evt)) return;" in response_error_handler

    def test_jobs_all_chip_shows_unfiltered_total_when_filtered(self, client, db, filestore):
        """Finding F5: opening /jobs?status=failed must still show the true
        total on the 全部 chip, not the failed-only count."""
        _create_completed_job(db, filestore)
        _create_failed_job(db)

        resp = client.get("/jobs?status=failed")

        assert resp.status_code == 200
        # The 全部 chip badge must reflect both jobs, not just the 1 failed.
        assert '<span id="status-count-all" class="badge badge-sm">2</span>' in resp.text

    def test_jobs_list_fragment_emits_oob_status_counts(self, client, db, filestore):
        """A poll that changes job states must also refresh the sticky-header
        chips: the fragment carries hx-swap-oob count badges keyed to the
        ids rendered by _status_chips.html."""
        _create_completed_job(db, filestore)
        _create_failed_job(db)

        resp = client.get("/jobs/list")

        assert resp.status_code == 200
        assert '<span id="status-count-all" class="badge badge-sm" hx-swap-oob="true">2</span>' in resp.text
        assert '<span id="status-count-completed" class="badge badge-sm" hx-swap-oob="true">1</span>' in resp.text
        assert '<span id="status-count-failed" class="badge badge-sm" hx-swap-oob="true">1</span>' in resp.text

    def test_jobs_full_page_renders_chips_without_oob_duplicates(self, client, db, filestore):
        """jobs.html renders the chips itself; the _job_list.html include must
        not emit the OOB spans there, or the badge ids would duplicate and
        break the out-of-band targeting."""
        _create_completed_job(db, filestore)

        resp = client.get("/jobs")

        assert resp.status_code == 200
        assert resp.text.count('id="status-count-all"') == 1
        assert "hx-swap-oob" not in resp.text

    def test_jobs_list_fragment_emits_stable_id_for_single_job(self, client, db, filestore):
        """Without a stable wrapper id Idiomorph falls back to positional
        matching, so a new job inserted at the top of the list can morph an
        old wrapper into a different job and drag preserved state (collapse
        checkbox, Alpine dropdown) onto the wrong entity.
        """
        job = _create_completed_job(db, filestore)
        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        assert f'id="job-{job.id}"' in resp.text

    def test_jobs_page_deletes_with_undo_instead_of_a_confirm(self, client, db, filestore):
        job = _create_completed_job(db, filestore)

        resp = client.get("/jobs")

        assert "$store.undoDelete.schedule({" in resp.text
        assert f"hide: ['#job-{job.id}']" in resp.text
        assert f"sendDelete('/jobs/{job.id}', {{ method: 'DELETE' }}, keepalive)" in resp.text
        assert 'data-name="test.mp3"' in resp.text
        assert "$store.jobSelection.bulkDelete()" in resp.text
        assert f"url: '/jobs/{job.id}'," not in resp.text

    def test_every_page_carries_the_undo_snackbar(self, client):
        from whisper_ui.core.constants import UNDO_DELETE_SECONDS

        resp = client.get("/jobs")

        assert "/static/undo-delete.js" in resp.text
        assert f'data-seconds="{UNDO_DELETE_SECONDS}"' in resp.text
        assert f'data-failed="{ui_labels.UNDO_DELETE_FAILED}"' in resp.text

    def test_retranscribe_dialog_takes_the_speaker_limit_from_the_server(self, client, db, filestore):
        _create_completed_job(db, filestore)

        html = client.get("/jobs").text

        assert f'x-model.number="numSpeakers" min="0" max="{MAX_NUM_SPEAKERS}"' in html

    def test_jobs_page_hides_re_transcribe_for_an_upload_without_its_audio(self, client, db, filestore):
        _create_completed_job(db, filestore)

        resp = client.get("/jobs")

        assert "$dispatch('open-retranscribe'" not in resp.text

    def test_jobs_page_shows_re_transcribe_for_completed_job(self, client, db, filestore):
        job = _create_completed_job(db, filestore)
        _give_media(filestore, job)
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert "open-retranscribe" in resp.text
        assert "重新轉換" in resp.text

    def test_jobs_page_shows_version_badge_for_re_transcribe_version(self, client, db, filestore):
        root = _create_completed_job(db, filestore)
        version = Job(
            filename="meeting.mp3",
            status=JobStatus.COMPLETED,
            language="en",
            source_job_id=root.id,
        )
        result_path = filestore.save_result(version.id, TranscriptResult(segments=[], language="en", duration=1.0))
        version.result_path = str(result_path)
        db.insert_job(version)

        resp = client.get("/jobs")

        assert resp.status_code == 200
        assert "重新轉換版本" in resp.text

    def test_export_dropdown_uses_focus_mechanism_only(self, client, db, filestore):
        """Regression: the export dropdown must be driven by DaisyUI's
        :focus-within CSS alone. A second Alpine x-show source of truth
        desyncs whenever a swap or focus loss closes the menu while Alpine
        still thinks it is open — reopening then takes two clicks."""
        _create_completed_job(db, filestore)
        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        dropdown = resp.text.split('class="dropdown dropdown-end"', 1)[1].split("</ul>", 1)[0]
        assert 'tabindex="0"' in dropdown
        assert 'role="button"' in dropdown
        assert "x-show" not in dropdown
        assert "x-data" not in dropdown
        assert "@click" not in dropdown

    def test_jobs_list_hides_download_media_when_reclaimed(self, client, db, filestore):
        """The inline export dropdown in _job_card.html must also gate
        Download Media on media availability — same regression as the
        viewer template, but on the dashboard / jobs list surface."""
        result = TranscriptResult(segments=[], language="zh", duration=0.0)
        job = Job(
            filename="https://www.youtube.com/watch?v=jkl",
            source_url="https://www.youtube.com/watch?v=jkl",
            status=JobStatus.COMPLETED,
        )
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)
        # No media file on disk — simulates retention reclaim.

        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        # Dropdown should not render the Download Media item for this job.
        assert f"/viewer/{job.id}/media" not in resp.text

    def test_jobs_list_fragment_emits_stable_ids_for_batch(self, client, db):
        """Same regression as above but for batch wrappers and the inner
        per-job rows. Both must carry stable ids so Idiomorph keys them
        through reorders.
        """
        batch_id = "deadbeef" * 4  # 32-char hex, valid uuid hex shape
        job_a = Job(filename="a.mp3", status=JobStatus.PROCESSING, batch_id=batch_id)
        job_b = Job(filename="b.mp3", status=JobStatus.PROCESSING, batch_id=batch_id)
        db.insert_job(job_a)
        db.insert_job(job_b)

        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        assert f'id="job-group-{batch_id}"' in resp.text
        assert f'id="job-{job_a.id}"' in resp.text
        assert f'id="job-{job_b.id}"' in resp.text

    def test_batch_collapse_uses_store_not_open_attribute(self, client, db):
        """Regression: the batch collapse must be driven by the Alpine
        batchCollapse store, not the server-rendered [open] attribute that
        fought the user's checkbox toggle under polling (auto-collapse bug).
        """
        batch_id = "abcdef12" * 4
        db.insert_job(Job(filename="a.mp3", status=JobStatus.PROCESSING, batch_id=batch_id))
        db.insert_job(Job(filename="b.mp3", status=JobStatus.PROCESSING, batch_id=batch_id))

        resp = client.get("/jobs/list")
        assert resp.status_code == 200
        group = resp.text.split(f'id="job-group-{batch_id}"', 1)[1].split("collapse-content", 1)[0]
        # The div's opening tag must not carry the server-driven [open] attr,
        # and the checkbox must not be a server-rendered `checked` boolean.
        div_open_tag = group.split(">", 1)[0]
        assert " open" not in div_open_tag
        input_tag = group.split("<input", 1)[1].split(">", 1)[0]
        assert " checked" not in input_tag  # only :checked (bound), not a boolean
        # Expansion is now store-driven with a server-provided default.
        assert "batchCollapse" in group
        assert ":checked=" in group
        assert "isOpen(groupKey" in group

    def test_jobs_page_with_job(self, client, db, filestore):
        _create_completed_job(db, filestore)
        resp = client.get("/jobs")
        assert resp.status_code == 200
        assert "test.mp3" in resp.text

    def test_jobs_page_invalid_status_ignored(self, client):
        resp = client.get("/jobs?status=' %2B alert(1) %2B '")
        assert resp.status_code == 200
        assert "alert(1)" not in resp.text

    def test_jobs_list_filter(self, client, db, filestore):
        _create_completed_job(db, filestore)
        _create_failed_job(db)
        resp = client.get("/jobs/list?status=completed")
        assert resp.status_code == 200
        assert "test.mp3" in resp.text
        assert "fail.mp3" not in resp.text

    def test_delete_job(self, client, db, filestore):
        job = _create_completed_job(db, filestore)
        resp = client.delete(f"/jobs/{job.id}")
        assert resp.status_code == 204
        assert db.get_job(job.id) is None

    def test_delete_succeeds_when_redis_is_down(self, client, app, db, filestore):
        """The row and files are gone by then, so the client must not put the job back."""
        app.state.redis.delete.side_effect = RedisConnectionError("redis down")
        single, bulk, batch = (_create_completed_job(db, filestore) for _ in range(3))
        batch.batch_id = "f" * 32
        db.update_job(batch)

        responses = [
            client.delete(f"/jobs/{single.id}"),
            client.post("/jobs/bulk/delete", data={"job_ids": bulk.id}),
            client.delete(f"/jobs/batch/{batch.batch_id}"),
        ]

        assert [resp.status_code for resp in responses] == [204, 204, 204]
        assert list_jobs(db) == []

    def test_delete_nonexistent_job(self, client):
        resp = client.delete("/jobs/00000000000000000000000000000000")
        assert resp.status_code == 404

    def test_delete_invalid_id_returns_400(self, client):
        resp = client.delete("/jobs/not-a-valid-hex-id")
        assert resp.status_code == 400

    def test_negative_page_clamped_to_zero(self, client):
        resp = client.get("/jobs/list?page=-5")
        assert resp.status_code == 200

    def test_delete_active_job_returns_409(self, client, db):
        job = Job(filename="active.mp3", status=JobStatus.PROCESSING, language="zh")
        db.insert_job(job)
        resp = client.delete(f"/jobs/{job.id}")
        assert resp.status_code == 409
        assert db.get_job(job.id) is not None

    def test_retry_keeps_the_jobs_known_duration(self, client, db):
        job = Job(filename="fail.mp3", status=JobStatus.FAILED, error="test error", duration=3600.0)
        db.insert_job(job)
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            resp = client.post(f"/jobs/{job.id}/retry")
        assert resp.status_code == 204
        mock_enqueue.assert_called_once()
        retried_job = mock_enqueue.call_args[0][0]
        assert retried_job.id == job.id
        assert retried_job.duration == 3600.0

    def test_retry_is_idempotent_second_call_does_not_reenqueue(self, client, db):
        """A repeated retry must not build a second pipeline: the first call
        claims FAILED -> QUEUED, the second finds the job no longer FAILED (404)
        and enqueues nothing. Enqueue happens exactly once."""
        job = _create_failed_job(db)
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            first = client.post(f"/jobs/{job.id}/retry")
            second = client.post(f"/jobs/{job.id}/retry")

        assert first.status_code == 204
        assert second.status_code == 404
        mock_enqueue.assert_called_once()

    def test_retry_job_without_a_measured_duration_passes_none(self, client, db):
        job = _create_failed_job(db)
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            resp = client.post(f"/jobs/{job.id}/retry")
        assert resp.status_code == 204
        assert mock_enqueue.call_args[0][0].duration is None

    def test_retry_url_job_passes_none_duration(self, client, db):
        job = _create_failed_job(db, source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue:
            resp = client.post(f"/jobs/{job.id}/retry")
        assert resp.status_code == 204
        mock_enqueue.assert_called_once()
        # URL jobs cannot be re-probed locally; dispatcher sees duration=None.
        assert mock_enqueue.call_args[0][0].duration is None

    def test_retry_enqueue_failure_uses_generic_error(self, client, db):
        job = _create_failed_job(db)
        with (
            patch(
                "whisper_ui.web.routes.jobs.enqueue_pipeline",
                side_effect=Exception("Redis internal: secret/key/path leak"),
            ),
        ):
            client.post(f"/jobs/{job.id}/retry")
        refreshed = db.get_job(job.id)
        assert refreshed is not None
        assert refreshed.status == JobStatus.FAILED
        assert "Redis internal" not in (refreshed.error or "")
        assert "secret" not in (refreshed.error or "")

    def test_delete_job_emits_audit_log(self, client, db, filestore, caplog):
        import logging as _logging

        job = _create_completed_job(db, filestore)
        with caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.jobs"):
            client.delete(f"/jobs/{job.id}")

        msg = next(r.getMessage() for r in caplog.records if "job deleted" in r.getMessage())
        assert job.id in msg
        assert "status_at_delete=completed" in msg

    def test_retry_job_emits_audit_log_with_previous_error(self, client, db, caplog):
        import logging as _logging

        job = _create_failed_job(db)
        # _create_failed_job sets error="Test failure" — verify it round-trips into the log.
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline"),
            caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.jobs"),
        ):
            client.post(f"/jobs/{job.id}/retry")

        msg = next(r.getMessage() for r in caplog.records if "job retried" in r.getMessage())
        assert job.id in msg
        assert "previous_error=" in msg

    def test_re_transcribe_carries_the_source_duration(self, client, db, filestore):
        src = _completed_upload_job_with_audio(db, filestore)
        src.duration = 1234.5
        db.update_job(src)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue:
            resp = client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "zh", "model_name": "large-v3"})
        assert resp.status_code == 204
        assert mock_enqueue.call_args[0][0].duration == 1234.5

    def test_re_transcribe_creates_new_version_and_preserves_original(self, client, db, filestore, app):
        # hf_token present so the diarization flag passes through un-clamped.
        app.state.settings = app.state.settings.model_copy(update={"hf_token": "hf-test-not-real"})
        src = _completed_upload_job_with_audio(db, filestore)
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            resp = client.post(
                f"/jobs/{src.id}/re-transcribe",
                data={"language": "en", "model_name": "medium", "enable_diarization": "true"},
            )

        assert resp.status_code == 204
        assert resp.headers.get("hx-trigger") == "refreshJobList"
        new_job = mock_enqueue.call_args[0][0]
        # A distinct job carrying the new parameters, linked to the source.
        assert new_job.id != src.id
        assert new_job.language == "en"
        assert new_job.model_name == "medium"
        assert new_job.enable_diarization is True
        assert new_job.source_job_id == src.id
        assert new_job.status == JobStatus.QUEUED
        # The original transcript is untouched.
        original = db.get_job(src.id)
        assert original.status == JobStatus.COMPLETED
        assert original.result_path == src.result_path

    def test_re_transcribe_accepts_auto_language(self, client, db, filestore):
        src = _completed_upload_job_with_audio(db, filestore)
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            resp = client.post(
                f"/jobs/{src.id}/re-transcribe",
                data={"language": "auto", "model_name": "large-v3"},
            )

        assert resp.status_code == 204
        assert mock_enqueue.call_args[0][0].language == "auto"

    @pytest.mark.parametrize(("language", "expected"), [("en", BREEZE_MODEL), ("auto", FALLBACK_WHISPER_MODEL)])
    def test_re_transcribe_records_the_model_the_language_runs_on(self, client, db, filestore, language, expected):
        src = _completed_upload_job_with_audio(db, filestore)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue:
            client.post(f"/jobs/{src.id}/re-transcribe", data={"language": language, "model_name": BREEZE_MODEL})

        assert mock_enqueue.call_args[0][0].model_name == expected

    def test_re_transcribe_invalid_language_is_escaped_in_response(self, client, db, filestore):
        # The 400 reflects the form value back as text/html; markup in the
        # rejected value must come back escaped, never verbatim.
        src = _completed_upload_job_with_audio(db, filestore)
        resp = client.post(
            f"/jobs/{src.id}/re-transcribe",
            data={"language": "<script>alert(1)</script>", "model_name": "large-v3"},
        )

        assert resp.status_code == 400
        assert "<script>" not in resp.text
        assert "&lt;script&gt;" in resp.text

    def test_re_transcribe_invalid_model_is_escaped_in_response(self, client, db, filestore):
        src = _completed_upload_job_with_audio(db, filestore)
        resp = client.post(
            f"/jobs/{src.id}/re-transcribe",
            data={"language": "zh", "model_name": "<img src=x>"},
        )

        assert resp.status_code == 400
        assert "<img" not in resp.text

    def test_re_transcribe_clamps_diarization_when_hf_token_absent(self, client, db, filestore, app):
        # Force no hf_token so a posted diarization flag must be clamped to
        # False (honest persisted flag, no no-op sub-job).
        app.state.settings = app.state.settings.model_copy(update={"hf_token": ""})
        src = _completed_upload_job_with_audio(db, filestore)
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            resp = client.post(
                f"/jobs/{src.id}/re-transcribe",
                data={"language": "zh", "model_name": "large-v3", "enable_diarization": "true"},
            )

        assert resp.status_code == 204
        assert mock_enqueue.call_args[0][0].enable_diarization is False

    def test_re_transcribe_copies_audio_to_new_job_dir(self, client, db, filestore):
        src = _completed_upload_job_with_audio(db, filestore, filename="meeting.mp3")
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue,
        ):
            client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "zh", "model_name": "large-v3"})

        new_job = mock_enqueue.call_args[0][0]
        # New job has its own independent copy; the source copy survives.
        assert filestore.get_upload_path(new_job.id, "meeting.mp3").exists()
        assert filestore.get_upload_path(src.id, "meeting.mp3").exists()

    def test_re_transcribe_source_audio_gone_returns_409_without_new_job(self, client, db, filestore):
        # Completed job whose upload file was reclaimed by retention (never created here).
        result = TranscriptResult(segments=[], language="zh", duration=60.0)
        src = Job(filename="gone.mp3", status=JobStatus.COMPLETED, language="zh")
        src.result_path = str(filestore.save_result(src.id, result))
        db.insert_job(src)
        before = len(list_jobs(db))

        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue:
            resp = client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "zh", "model_name": "large-v3"})

        assert resp.status_code == 409
        mock_enqueue.assert_not_called()
        assert len(list_jobs(db)) == before

    def test_re_transcribe_url_job_skips_copy_and_reenqueues(self, client, db, filestore):
        result = TranscriptResult(segments=[], language="zh", duration=60.0)
        src = Job(
            filename="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            status=JobStatus.COMPLETED,
            language="zh",
            source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        src.result_path = str(filestore.save_result(src.id, result))
        db.insert_job(src)

        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue:
            resp = client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "en", "model_name": "medium"})

        assert resp.status_code == 204
        new_job = mock_enqueue.call_args[0][0]
        # URL jobs re-download (no media to copy); source_url carries over.
        assert new_job.source_url == src.source_url
        assert new_job.source_job_id == src.id

    def test_re_transcribe_rejects_non_completed_job(self, client, db, filestore):
        src = _create_failed_job(db)
        resp = client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "zh", "model_name": "large-v3"})
        assert resp.status_code == 404

    def test_re_transcribe_invalid_model_returns_400(self, client, db, filestore):
        src = _completed_upload_job_with_audio(db, filestore)
        resp = client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "zh", "model_name": "not-a-model"})
        assert resp.status_code == 400

    def test_re_transcribe_enqueue_failure_marks_new_job_failed(self, client, db, filestore):
        src = _completed_upload_job_with_audio(db, filestore)
        with (
            patch(
                "whisper_ui.web.routes.jobs.enqueue_pipeline",
                side_effect=Exception("Redis internal: secret/key leak"),
            ),
        ):
            resp = client.post(f"/jobs/{src.id}/re-transcribe", data={"language": "zh", "model_name": "large-v3"})

        # The dialog shows this text instead of reporting a new version.
        assert resp.status_code == 503
        assert resp.text == ui_labels.UPLOAD_ENQUEUE_FAILED
        # The original is untouched; only the new version flips to FAILED with a
        # generic, leak-free message.
        assert db.get_job(src.id).status == JobStatus.COMPLETED
        new_versions = [j for j in list_jobs(db) if j.source_job_id == src.id]
        assert len(new_versions) == 1
        assert new_versions[0].status == JobStatus.FAILED
        assert "secret" not in (new_versions[0].error or "")

    def test_bulk_retry_requeues_failed_jobs_and_emits_trigger(self, client, db):
        """Two failed jobs → bulk retry → both transition to QUEUED and the
        response carries HX-Trigger: refreshJobList (plan §5.6)."""
        failed_a = _create_failed_job(db)
        failed_b = _create_failed_job(db)

        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline"),
        ):
            resp = client.post("/jobs/bulk/retry", data={"job_ids": f"{failed_a.id},{failed_b.id}"})

        assert resp.status_code == 204
        assert resp.headers.get("hx-trigger") == "refreshJobList"
        # After-settle event carries the success summary so the client can
        # surface a single toast for the operation.
        after_settle = resp.headers.get("hx-trigger-after-settle", "")
        assert "bulkComplete" in after_settle
        for original in (failed_a, failed_b):
            refreshed = db.get_job(original.id)
            assert refreshed.status == JobStatus.QUEUED

    def test_bulk_delete_keeps_active_jobs_and_reports_partial_failure(self, client, db, filestore):
        """COMPLETED jobs delete; PROCESSING jobs are reported failed so the
        active worker is not interrupted (status enum is the gate). Partial
        failure surfaces as bulkPartial in HX-Trigger-After-Settle."""
        completed = _create_completed_job(db, filestore)
        active = Job(filename="active.mp3", status=JobStatus.PROCESSING, language="zh")
        db.insert_job(active)

        resp = client.post(
            "/jobs/bulk/delete",
            data={"job_ids": f"{completed.id},{active.id}"},
        )

        assert resp.status_code == 204
        assert resp.headers.get("hx-trigger") == "refreshJobList"
        after_settle = resp.headers.get("hx-trigger-after-settle", "")
        assert "bulkPartial" in after_settle
        assert db.get_job(completed.id) is None
        assert db.get_job(active.id) is not None

    def test_bulk_action_rejects_oversized_id_list(self, client, db):
        # A hand-crafted request must not tie up the event loop with an
        # unbounded per-job loop; the UI never selects anywhere near this many.
        from whisper_ui.core.constants import MAX_BULK_ACTION_IDS

        ids = ",".join(f"{i:032x}" for i in range(MAX_BULK_ACTION_IDS + 1))
        resp = client.post("/jobs/bulk/retry", data={"job_ids": ids})
        assert resp.status_code == 400

    def test_bulk_action_rejects_unknown_action(self, client, db):
        failed = _create_failed_job(db)

        resp = client.post("/jobs/bulk/banana", data={"job_ids": failed.id})

        assert resp.status_code == 400

    def test_bulk_action_isolates_jobs_owned_by_other_users(self, client, db, filestore, test_admin):
        """Bulk routes must respect owner_filter — passing another user's
        job_id should be reported as failed, not silently succeed."""
        their_job = Job(filename="theirs.mp3", status=JobStatus.FAILED, owner_id=test_admin.id + 999)
        db.insert_job(their_job)

        resp = client.post("/jobs/bulk/retry", data={"job_ids": their_job.id})

        assert resp.status_code == 204
        # No partial-complete trigger because the job was not owned by the
        # current user → the failed counter went up, succeeded stayed at 0.
        after_settle = resp.headers.get("hx-trigger-after-settle", "")
        assert "bulkPartial" in after_settle
        assert "bulkComplete" not in after_settle
        # The stranger's job is unchanged.
        refreshed = db.get_job(their_job.id)
        assert refreshed.status == JobStatus.FAILED

    def test_jobs_page_renders_per_status_chip_counts(self, client, db, filestore):
        """v2 sticky filter shows each status's count, not just total."""
        _create_completed_job(db, filestore)
        _create_failed_job(db)

        resp = client.get("/jobs")

        assert resp.status_code == 200
        assert "已完成" in resp.text
        assert "失敗" in resp.text
        assert "JOBS_SEARCH_PLACEHOLDER" not in resp.text  # label is rendered, not the constant name

    @pytest.mark.parametrize(
        ("query", "found"),
        [
            ("weekly_sync", "Weekly_Sync.mp3"),
            ("watch?v=abc123", "a talk"),
            ("the playlist", "a talk"),
            ("ÉCOLE", "école.mp3"),
            ("100%", None),
        ],
    )
    def test_the_search_covers_every_page(self, client, db, query, found):
        db.insert_job(Job(filename="Weekly_Sync.mp3", status=JobStatus.COMPLETED))
        db.insert_job(Job(filename="école.mp3", status=JobStatus.COMPLETED))
        url = "https://www.youtube.com/watch?v=abc123"
        db.insert_job(Job(filename="a talk", status=JobStatus.COMPLETED, source_url=url, batch_title="The Playlist"))
        for _ in range(DEFAULT_JOBS_PER_PAGE):
            db.insert_job(Job(filename="weekly-sync.mp3", status=JobStatus.COMPLETED))
        other_user = Job(filename="weekly_sync the playlist 100%", status=JobStatus.COMPLETED, owner_id=999)
        db.insert_job(other_user)

        html = client.get("/jobs/list", params={"q": f" {query} "}).text

        for name in ("Weekly_Sync.mp3", "école.mp3", "a talk"):
            assert (f'data-job-name="{name}"' in html) is (name == found)
        assert "weekly-sync.mp3" not in html
        assert other_user.id not in html
        assert (ui_labels.JOBS_EMPTY_FILTERED in html) is (found is None)

    def test_the_search_keeps_the_status_filter(self, client, db):
        for name, status in (("a1.mp3", JobStatus.COMPLETED), ("a2.mp3", JobStatus.FAILED)):
            db.insert_job(Job(filename=name, status=status))

        html = client.get("/jobs/list", params={"q": "a", "status": "failed"}).text

        assert "a2.mp3" in html
        assert "a1.mp3" not in html

    def test_jobs_card_renders_bulk_select_checkbox_for_completed_jobs(self, client, db, filestore):
        """Bulk-eligible rows (completed / failed) carry the selection
        checkbox bound to $store.jobSelection."""
        completed = _create_completed_job(db, filestore)

        resp = client.get("/jobs/list")

        assert resp.status_code == 200
        assert f"$store.jobSelection.has('{completed.id}')" in resp.text
        assert "checkbox checkbox-sm" in resp.text

    def test_jobs_card_omits_bulk_checkbox_for_active_jobs(self, client, db):
        """Active jobs (queued / processing) cannot be retried or deleted
        in bulk, so they must NOT render a selection checkbox."""
        active = Job(filename="busy.mp3", status=JobStatus.PROCESSING)
        db.insert_job(active)

        resp = client.get("/jobs/list")

        assert resp.status_code == 200
        assert f"$store.jobSelection.has('{active.id}')" not in resp.text

    def test_jobs_card_checkbox_carries_status_for_bulk_gating(self, client, db, filestore):
        """The selection toggle must pass the job status so the bulk bar can
        gate export (needs completed) / retry (needs failed). Finding F3."""
        completed = _create_completed_job(db, filestore)
        failed = _create_failed_job(db)

        resp = client.get("/jobs/list")

        assert resp.status_code == 200
        assert f"toggle('{completed.id}', 'completed')" in resp.text
        assert f"toggle('{failed.id}', 'failed')" in resp.text

    def test_delete_job_removes_row_and_logs_when_filestore_fails(self, client, db, filestore, caplog):
        """Row-first delete (C5): the row is removed atomically first to close
        the delete/retry TOCTOU. If the subsequent file reclaim fails, the row
        stays gone and the orphan is logged for manual cleanup —
        the deliberate trade of a rare orphan over acting on a live job.
        """
        import logging as _logging

        job = _create_completed_job(db, filestore)

        with (
            patch.object(filestore, "delete_job_files", side_effect=PermissionError("denied")),
            caplog.at_level(_logging.ERROR, logger="whisper_ui.web.routes.jobs"),
        ):
            resp = client.delete(f"/jobs/{job.id}")

        assert resp.status_code == 204
        # Row removed atomically before the file reclaim.
        assert db.get_job(job.id) is None
        # Orphaned files are logged so an operator can reclaim them.
        assert any("filestore reclaim failed" in r.getMessage() for r in caplog.records)


class TestViewerRoutes:
    def test_viewer_redirects_to_jobs(self, client):
        resp = client.get("/viewer", follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/jobs"

    def test_viewer_with_job(self, client, db, filestore):
        job = _create_completed_job(db, filestore)
        resp = client.get(f"/viewer/{job.id}")
        assert resp.status_code == 200
        assert "test.mp3" in resp.text

    def test_viewer_searches_a_huge_transcript_on_enter(self, client, db, filestore):
        from whisper_ui.core.constants import VIEWER_SEARCH_SEGMENT_LIMIT

        segments = [
            Segment(start=float(i), end=float(i + 1), text=f"seg{i}") for i in range(VIEWER_SEARCH_SEGMENT_LIMIT + 1)
        ]
        job = _create_transcript(db, filestore, segments)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.status_code == 200
        assert "}, false)'" in resp.text
        assert ui_labels.VIEWER_SEARCH_TEXTS["onEnter"] in resp.text
        assert '<span class="segment-text">seg0</span>' in resp.text

    def test_search_enter_leaves_input_method_composition_alone(self, client, db, filestore):
        """Confirming a Chinese input method's candidate sends Enter; it must not
        run the search or move to a match. Both pages share the controls."""
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])
        db.set_share_token(job.id, "test-share-token-not-real")

        for path in (f"/viewer/{job.id}", "/shared/test-share-token-not-real"):
            html = client.get(path).text
            handler = re.search(r'@keydown\.enter="([^"]*)"', html).group(1)
            assert "!$event.isComposing && $event.keyCode !== 229" in handler
            assert "@keydown.enter.prevent" not in html

    def test_viewer_searches_as_you_type_under_the_limit(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        assert "}, true)'" in resp.text
        assert f'placeholder="{ui_labels.VIEWER_SEARCH_PLACEHOLDER}"' in resp.text
        assert ui_labels.VIEWER_SEARCH_TEXTS["onEnter"] not in resp.text
        assert "/static/transcript.js" in resp.text

    def test_viewer_names_a_speaker_where_their_turn_starts(self, client, db, filestore):
        segments = [
            Segment(start=0.0, end=1.0, text="a", speaker="SPEAKER_00"),
            Segment(start=1.0, end=2.0, text="b", speaker="SPEAKER_00"),
            Segment(start=2.0, end=3.0, text="c", speaker="SPEAKER_01"),
        ]
        job = _create_transcript(db, filestore, segments)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.text.count("</svg>SPEAKER_00</strong>") == 1
        assert resp.text.count("</svg>SPEAKER_01</strong>") == 1

    def test_viewer_shows_a_running_jobs_progress_and_refreshes_it(self, client, db):
        job = Job(filename="running.m4a", status=JobStatus.PROCESSING)
        db.insert_job(job)
        progress = {job.id: {"progress": "0.5"}}
        with patch("whisper_ui.worker.progress.RedisProgressReporter.get_progress_batch", return_value=progress):
            resp = client.get(f"/viewer/{job.id}")

        assert resp.status_code == 200
        assert ui_labels.VIEWER_IN_PROGRESS in resp.text
        assert f'hx-get="/viewer/{job.id}/progress"' in resp.text
        assert 'hx-trigger="every 5s, refreshJobList from:body"' in resp.text
        assert ui_labels.PROGRESS_STAGE_LABELS["transcribe"] in resp.text

    def test_viewer_says_a_queued_job_is_waiting(self, client, db):
        job = Job(filename="waiting.m4a", status=JobStatus.QUEUED)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_IN_PROGRESS in resp.text
        assert f'role="status">{ui_labels.STATUS_LABELS["queued"]}</p>' in resp.text

    def test_viewer_offers_a_retry_for_a_failed_job(self, client, db):
        job = Job(filename="broken.m4a", status=JobStatus.FAILED, error="ffmpeg could not read the file")
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_FAILED in resp.text
        assert "ffmpeg could not read the file" in resp.text
        assert f'hx-post="/jobs/{job.id}/retry"' in resp.text
        assert 'hx-trigger="refreshJobList from:body"' in resp.text

    def test_viewer_progress_fragment_renders_the_card_while_running(self, client, db):
        job = Job(filename="running.m4a", status=JobStatus.PROCESSING)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}/progress")

        assert resp.status_code == 200
        assert 'id="viewer-progress"' in resp.text
        assert "HX-Refresh" not in resp.headers

    def test_viewer_progress_fragment_carries_the_status_badge(self, client, db):
        """After a retry the card turns to the new run; the badge must turn with it."""
        job = Job(filename="broken.m4a", status=JobStatus.FAILED, error="test error")
        db.insert_job(job)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline"):
            client.post(f"/jobs/{job.id}/retry")

        html = client.get(f"/viewer/{job.id}/progress").text

        assert html.lstrip().startswith('<div id="viewer-progress" class="flex flex-col gap-4" data-quiet-poll')
        assert f">{ui_labels.STATUS_LABELS['queued']}</span>" in html
        assert ui_labels.VIEWER_IN_PROGRESS in html
        assert ui_labels.STATUS_LABELS["failed"] not in html

    def test_viewer_progress_fragment_reloads_the_page_once_the_job_completes(self, client, db, filestore):
        job = _create_completed_job(db, filestore)

        resp = client.get(f"/viewer/{job.id}/progress")

        assert resp.headers["HX-Refresh"] == "true"

    def test_viewer_progress_fragment_reveals_nothing_about_another_users_job(self, client, db, test_admin):
        job = Job(filename="private.m4a", status=JobStatus.PROCESSING, owner_id=test_admin.id)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}/progress")

        assert resp.headers["HX-Refresh"] == "true"
        assert "private.m4a" not in resp.text

    def test_viewer_explains_a_missing_transcript_file(self, client, db):
        job = Job(filename="lost.m4a", status=JobStatus.COMPLETED)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_RESULT_MISSING_HINT in resp.text
        assert f'href="/viewer/{job.id}"' in resp.text

    def test_viewer_gives_another_users_job_the_not_found_page(self, client, db, test_admin):
        job = Job(filename="private.m4a", status=JobStatus.COMPLETED, owner_id=test_admin.id)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_NOT_FOUND_TITLE in resp.text
        assert "private.m4a" not in resp.text

    def test_viewer_not_found(self, client):
        resp = client.get("/viewer/00000000000000000000000000000000")
        assert resp.status_code == 200
        assert "找不到" in resp.text

    def test_viewer_invalid_id_returns_400(self, client):
        resp = client.get("/viewer/nonexistent")
        assert resp.status_code == 400

    def test_viewer_hides_download_media_when_source_media_reclaimed(self, client, db, filestore):
        """URL job whose download was reclaimed by retention must not render
        the Download Media button, in either the with-segments or
        no-segments branch of the viewer template."""
        # With segments
        result = TranscriptResult(
            segments=[Segment(start=0.0, end=1.0, text="hi")],
            language="zh",
            duration=1.0,
        )
        job = Job(
            filename="https://www.youtube.com/watch?v=abc",
            source_url="https://www.youtube.com/watch?v=abc",
            status=JobStatus.COMPLETED,
        )
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)
        # No media file written to upload dir — simulates retention reclaim.

        resp = client.get(f"/viewer/{job.id}")
        assert resp.status_code == 200
        assert f"/viewer/{job.id}/media" not in resp.text

    def test_viewer_renders_segment_text_server_side(self, client, db, filestore):
        """Regression: transcript text must render as server-side element content.

        v2.3.0 rendered text only through a client-side x-html attribute whose
        tojson quoting broke it. Search now highlights the rendered text in
        place, so the text must always be in the HTML, independent of JS."""
        marker = "逐字稿可見內容XYZ"
        result = TranscriptResult(
            segments=[Segment(start=0.0, end=1.0, text=marker, speaker="SPEAKER_00")],
            language="zh",
            duration=1.0,
        )
        job = Job(filename="render.mp3", status=JobStatus.COMPLETED, language="zh")
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.status_code == 200
        assert f'<span class="segment-text">{marker}</span>' in resp.text

    def test_viewer_segment_copy_button_is_keyboard_reachable(self, client, db, filestore):
        """Regression for WCAG 2.1.1 + 1.4.13 (plan §4 P0): the per-segment
        copy button must be visible without hover and expose an aria-label."""
        segments = [Segment(start=0.0, end=1.0, text="hello")]
        result = TranscriptResult(segments=segments, language="zh", duration=1.0)
        job = Job(filename="copy.mp3", status=JobStatus.COMPLETED, language="zh")
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.status_code == 200
        assert "opacity-0 group-hover:opacity-100" not in resp.text
        assert 'aria-label="複製此段"' in resp.text

    def test_viewer_marks_each_speaker_with_a_shape_as_well_as_a_color(self, client, db, filestore):
        """Non-color cue for speakers (WCAG 1.4.1): each speaker's name comes
        with its own shape, and the name itself stays in the text color."""
        segments = [Segment(start=0.0, end=1.0, text="hello", speaker="SPEAKER_00")]
        job = _create_transcript(db, filestore, segments)

        resp = client.get(f"/viewer/{job.id}")

        assert 'id="speaker-mark-1"' in resp.text
        assert '<use href="#speaker-mark-1"></use></svg>SPEAKER_00</strong>' in resp.text
        assert 'class="speaker-label"' in resp.text

    def test_viewer_gives_speakers_past_the_eighth_one_neutral_mark(self, client, db, filestore):
        segments = [Segment(start=float(i), end=i + 1.0, text="a", speaker=f"SPEAKER_{i:02d}") for i in range(10)]
        job = _create_transcript(db, filestore, segments)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.text.count('<use href="#speaker-mark-other"></use></svg>SPEAKER_') == 2
        assert '<use href="#speaker-mark-8"></use></svg>SPEAKER_07' in resp.text

    def test_viewer_includes_keyboard_shortcut_hint(self, client, db, filestore):
        """Viewer should expose its keyboard shortcuts so they are
        discoverable (Nielsen #7 + 6)."""
        segments = [Segment(start=0.0, end=1.0, text="hello")]
        result = TranscriptResult(segments=segments, language="zh", duration=1.0)
        job = Job(filename="hint.mp3", status=JobStatus.COMPLETED, language="zh")
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.status_code == 200
        assert "鍵盤捷徑" in resp.text
        assert "聚焦搜尋" in resp.text

    def test_viewer_shortcuts_leave_form_controls_and_open_dialogs_alone(self, client, db, filestore):
        """Arrow keys on the re-transcribe dialog's selects must move the select,
        not jump through the transcript."""
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        field_line = next(line for line in resp.text.splitlines() if "const inField" in line)
        assert "'SELECT'" in field_line
        assert "dialog[open]" in field_line

    def test_viewer_copy_shortcut_ignores_modifier_combos(self, client, db, filestore):
        """Pressing Ctrl+C / Cmd+C to copy selected transcript text must not
        trigger copyActive() and overwrite the user's clipboard selection."""
        segments = [Segment(start=0.0, end=1.0, text="hello")]
        result = TranscriptResult(segments=segments, language="zh", duration=1.0)
        job = Job(filename="copy.mp3", status=JobStatus.COMPLETED, language="zh")
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")

        assert resp.status_code == 200
        shortcut_line = next(line for line in resp.text.splitlines() if "copyActive();" in line)
        assert "$event.ctrlKey" in shortcut_line
        assert "$event.metaKey" in shortcut_line

    def test_viewer_hides_download_media_in_no_segments_branch(self, client, db, filestore):
        """No-segments fallback toolbar must also gate Download Media on
        media_available (regression for PR #41 followup F1)."""
        result = TranscriptResult(segments=[], language="zh", duration=0.0)
        job = Job(
            filename="https://www.youtube.com/watch?v=def",
            source_url="https://www.youtube.com/watch?v=def",
            status=JobStatus.COMPLETED,
        )
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}")
        assert resp.status_code == 200
        assert f"/viewer/{job.id}/media" not in resp.text

    def test_viewer_shows_download_media_when_source_media_present(self, client, db, filestore):
        """Positive control: if the media file is still on disk, the button
        should render so the gate is not over-eager."""
        result = TranscriptResult(
            segments=[Segment(start=0.0, end=1.0, text="hi")],
            language="zh",
            duration=1.0,
        )
        job = Job(
            filename="https://www.youtube.com/watch?v=ghi",
            source_url="https://www.youtube.com/watch?v=ghi",
            status=JobStatus.COMPLETED,
        )
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)
        # Drop a video.* file in the upload dir so get_source_media_path finds it.
        media_dir = filestore.prepare_upload_path(job.id, "_").parent
        (media_dir / "video.mp4").write_bytes(b"fake mp4")

        resp = client.get(f"/viewer/{job.id}")
        assert resp.status_code == 200
        assert f'href="/viewer/{job.id}/media"' in resp.text
        assert ui_labels.VIEWER_MEDIA_VIDEO in resp.text

    def test_viewer_player_plays_the_media_with_a_speaker_timeline(self, client, db, filestore):
        segments = [
            Segment(start=0.0, end=4.0, text="a", speaker="SPEAKER_00"),
            Segment(start=4.0, end=8.0, text="b", speaker="SPEAKER_01"),
        ]
        job = _create_transcript(db, filestore, segments)
        media = filestore.prepare_upload_path(job.id, "audio.m4a")
        media.write_bytes(b"fake m4a")

        resp = client.get(f"/viewer/{job.id}")

        assert 'x-data="viewerPlayer(8.0)"' in resp.text
        assert '<audio id="media-player"' in resp.text
        assert f'aria-label="{ui_labels.VIEWER_PLAY}"' in resp.text
        assert 'role="slider"' in resp.text
        assert resp.text.count('class="player-turn speaker-') == 2
        assert ui_labels.VIEWER_MEDIA_GONE not in resp.text

    def test_viewer_timeline_reports_the_players_duration_to_screen_readers(self, client, db, filestore):
        """The media's metadata can correct the duration, so the total and the
        slider's range follow the player and the position stays within it."""
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=7.6, text="a")])
        _give_media(filestore, job)

        html = client.get(f"/viewer/{job.id}").text

        assert 'aria-valuemax="8"' in html
        assert ':aria-valuemax="Math.round(duration)"' in html
        assert ':aria-valuenow="Math.min(Math.round(t), Math.round(duration))"' in html
        assert '+ formatTime(duration)">' in html

    @pytest.mark.parametrize("with_media", [True, False])
    def test_viewer_timeline_uses_the_last_segment_when_no_duration_was_recorded(
        self, client, db, filestore, with_media
    ):
        """preprocess stores a duration of 0 when probing the audio fails; the
        strip, total and player still need a scale, with or without media."""
        result = TranscriptResult(
            segments=[Segment(start=0.0, end=3.0, text="a", speaker="A"), Segment(start=4.0, end=7.6, text="b")],
            language="zh",
            duration=0.0,
        )
        job = Job(filename="talk.mp3", status=JobStatus.COMPLETED, language="zh")
        job.result_path = str(filestore.save_result(job.id, result))
        db.insert_job(job)
        if with_media:
            _give_media(filestore, job)

        html = client.get(f"/viewer/{job.id}").text

        assert 'x-data="viewerPlayer(7.6)"' in html
        assert 'aria-valuemax="8"' in html
        assert html.count('class="player-turn') == 2

    def test_viewer_without_media_keeps_the_timeline_to_jump_through_the_text(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=4.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_MEDIA_GONE in resp.text
        assert 'class="player is-static"' in resp.text
        assert f'aria-label="{ui_labels.VIEWER_TIMELINE_STATIC}"' in resp.text
        assert "media-player" not in resp.text.split('class="player is-static"')[1].split("</section>")[0]

    def test_viewer_store_registers_when_alpine_has_already_started(self, client, db, filestore):
        """An htmx history restore re-runs the page script after alpine:init has fired."""
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        assert "document.addEventListener('alpine:init', registerViewerStore);" in resp.text
        assert "if (window.Alpine) registerViewerStore();" in resp.text

    def test_viewer_space_shortcut_leaves_a_focused_button_alone(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        shortcut_line = next(line for line in resp.text.splitlines() if "togglePlayPause();" in line)
        assert "tag !== 'BUTTON'" in shortcut_line

    def test_viewer_speakers_panel_shows_each_speakers_talk_time(self, client, db, filestore):
        segments = [
            Segment(start=0.0, end=30.0, text="a", speaker="SPEAKER_00"),
            Segment(start=30.0, end=40.0, text="b", speaker="SPEAKER_01"),
        ]
        job = _create_transcript(db, filestore, segments)

        resp = client.get(f"/viewer/{job.id}")

        assert 'aria-labelledby="speakers-title"' in resp.text
        assert "75%・00:30" in resp.text
        assert "$store.viewer.toggleSpeaker('speaker-2')" in resp.text
        assert '<div class="v-grid has-side">' in resp.text
        assert 'data-speaker="speaker-1"' in resp.text

    def test_viewer_has_no_speakers_panel_for_a_single_speaker(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a", speaker="SPEAKER_00")])

        resp = client.get(f"/viewer/{job.id}")

        assert 'aria-labelledby="speakers-title"' not in resp.text
        # Without a panel, the lines keep the full width.
        assert '<div class="v-grid">' in resp.text

    def test_viewer_page_is_wider_than_other_pages(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        assert 'id="page-content" class="max-w-6xl' in client.get(f"/viewer/{job.id}").text
        assert 'id="page-content" class="max-w-4xl' in client.get("/jobs").text

    def test_viewer_header_lists_the_transcripts_facts(self, client, db, filestore):
        segments = [
            Segment(start=0.0, end=1.0, text="a", speaker="SPEAKER_00"),
            Segment(start=1.0, end=2.0, text="b", speaker="SPEAKER_01"),
            Segment(start=2.0, end=3.0, text="c", speaker="SPEAKER_00"),
        ]
        job = _create_transcript(db, filestore, segments, model_name="large-v3")

        resp = client.get(f"/viewer/{job.id}")

        assert '<h1 class="v-title">talk.mp3</h1>' in resp.text
        assert ui_labels.VIEWER_SPEAKER_COUNT.format(count=2) in resp.text
        assert ui_labels.VIEWER_SEGMENT_COUNT.format(count=3) in resp.text
        assert LANGUAGE_LABELS["zh"] in resp.text
        assert "large-v3" in resp.text

    def test_viewer_download_menu_lists_formats_with_their_use_in_that_order(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        positions = [resp.text.index(f'href="/viewer/{job.id}/export/{fmt}"') for fmt in ui_labels.VIEWER_FORMAT_HINTS]
        assert positions == sorted(positions)
        for hint in ui_labels.VIEWER_FORMAT_HINTS.values():
            assert hint in resp.text

    def test_viewer_without_speech_offers_a_rerun_instead_of_downloads(self, client, db, filestore):
        job = _create_transcript(db, filestore, [])
        _give_media(filestore, job)

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_NO_SPEECH in resp.text
        assert 'aria-controls="download-menu"' not in resp.text
        assert 'aria-controls="share-menu"' not in resp.text
        assert "open-retranscribe" in resp.text
        assert 'x-data="retranscribeDialog()"' in resp.text

    def test_viewer_share_popover_offers_to_create_a_link(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        assert f'hx-post="/viewer/{job.id}/share"' in resp.text
        assert ui_labels.VIEWER_SHARE_CREATE in resp.text

    def test_viewer_share_popover_asks_before_revoking_the_link(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])
        db.set_share_token(job.id, "test-share-token-not-real")

        resp = client.get(f"/viewer/{job.id}")

        assert 'value="/shared/test-share-token-not-real"' in resp.text
        assert ui_labels.VIEWER_SHARE_REVOKE_TITLE in resp.text
        assert f'hx-delete="/viewer/{job.id}/share"' in resp.text
        assert "hx-confirm" not in resp.text

    def test_viewer_more_menu_deletes_the_transcript_with_undo(self, client, db, filestore):
        from whisper_ui.core.constants import UNDO_DELETE_SECONDS

        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_DELETE in resp.text
        assert ui_labels.VIEWER_DELETE_HINT.format(seconds=UNDO_DELETE_SECONDS) in resp.text
        assert "hide: ['#viewer-body']" in resp.text
        assert 'id="viewer-body"' in resp.text
        assert f"$store.undoDelete.isPending('{job.id}')" in resp.text

    def test_viewer_more_menu_opens_the_retranscribe_dialog(self, client, db, filestore):
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")], model_name="large-v3")
        _give_media(filestore, job)

        resp = client.get(f"/viewer/{job.id}")

        assert 'aria-controls="more-menu"' in resp.text
        assert ui_labels.VIEWER_RETRANSCRIBE in resp.text
        assert f"jobId: '{job.id}'" in resp.text
        assert 'x-data="retranscribeDialog()"' in resp.text
        assert '<option value="large-v3">' in resp.text

    def test_viewer_says_why_an_upload_without_its_audio_cannot_be_rerun(self, client, db, filestore):
        """The server refuses a re-run once retention removed an upload's audio
        (409), so the page says so instead of opening the dialog."""
        job = _create_transcript(db, filestore, [Segment(start=0.0, end=1.0, text="a")])

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_RETRANSCRIBE_SOURCE_GONE in resp.text
        assert f"jobId: '{job.id}'" not in resp.text

    def test_viewer_without_speech_or_audio_says_why_there_is_no_rerun(self, client, db, filestore):
        job = _create_transcript(db, filestore, [])

        resp = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_RETRANSCRIBE_SOURCE_GONE in resp.text
        assert "$dispatch('open-retranscribe'" not in resp.text

    def test_viewer_reruns_a_url_job_even_without_its_media(self, client, db, filestore):
        job = _create_transcript(
            db, filestore, [Segment(start=0.0, end=1.0, text="a")], source_url="https://youtu.be/dQw4w9WgXcQ"
        )

        resp = client.get(f"/viewer/{job.id}")

        assert f"jobId: '{job.id}'" in resp.text
        assert ui_labels.VIEWER_RETRANSCRIBE_SOURCE_GONE not in resp.text

    def test_export_srt(self, client, db, filestore):
        job = _create_completed_job(db, filestore)
        resp = client.get(f"/viewer/{job.id}/export/srt")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "text/plain; charset=utf-8"

    def test_export_json(self, client, db, filestore):
        job = _create_completed_job(db, filestore)
        resp = client.get(f"/viewer/{job.id}/export/json")
        assert resp.status_code == 200
        assert "application/json" in resp.headers["content-type"]

    def test_export_nonexistent(self, client):
        resp = client.get("/viewer/00000000000000000000000000000000/export/srt")
        assert resp.status_code == 404

    def test_export_invalid_id_returns_400(self, client):
        resp = client.get("/viewer/nonexistent/export/srt")
        assert resp.status_code == 400

    def test_export_invalid_format_returns_400(self, client, db, filestore):
        job = _create_completed_job(db, filestore)
        resp = client.get(f"/viewer/{job.id}/export/invalid_format")
        assert resp.status_code == 400
        # The fixed error message must not echo the caller-supplied format.
        assert "invalid_format" not in resp.text

    def test_export_non_ascii_filename(self, client, db, filestore):
        result = TranscriptResult(segments=[], language="zh", duration=60.0)
        job = Job(filename="\u6e2c\u8a66\u97f3\u6a94.mp3", status=JobStatus.COMPLETED, language="zh")
        result_path = filestore.save_result(job.id, result)
        job.result_path = str(result_path)
        db.insert_job(job)
        resp = client.get(f"/viewer/{job.id}/export/srt")
        assert resp.status_code == 200
        cd = resp.headers["content-disposition"]
        assert "filename*=UTF-8''" in cd
        assert "%E6%B8%AC%E8%A9%A6%E9%9F%B3%E6%AA%94" in cd

    @pytest.mark.parametrize(
        ("filename", "source_url", "saved_as"),
        [
            ("AI/ML 5.5 demo", "https://www.youtube.com/watch?v=abc123", "AI_ML 5.5 demo.srt"),
            ("ML 5.5 demo.mp4", None, "ML 5.5 demo.srt"),
        ],
    )
    def test_an_export_keeps_the_whole_video_title(self, client, db, filestore, filename, source_url, saved_as):
        job = Job(filename=filename, status=JobStatus.COMPLETED, language="zh", source_url=source_url)
        job.result_path = str(filestore.save_result(job.id, TranscriptResult(segments=[], language="zh")))
        db.insert_job(job)

        resp = client.get(f"/viewer/{job.id}/export/srt")

        assert f'filename="{saved_as}"' in resp.headers["content-disposition"]


def _create_shared_job(db, filestore) -> Job:
    """A COMPLETED upload job with audio, one segment, and a share token."""
    job = _completed_upload_job_with_audio(db, filestore)
    filestore.save_result(
        job.id,
        TranscriptResult(segments=[Segment(start=0.0, end=1.0, text="shared words")], language="zh", duration=1.0),
    )
    job.share_token = "test-share-token-not-real"
    db.update_job(job)
    return job


class TestShareRoutes:
    def test_share_create_persists_token_and_refreshes(self, client, db, filestore):
        job = _create_completed_job(db, filestore)

        resp = client.post(f"/viewer/{job.id}/share", headers={"HX-Request": "true"})

        assert resp.status_code == 200
        assert resp.headers["HX-Refresh"] == "true"
        assert db.get_job(job.id).share_token

    def test_share_create_flashes_confirmation_on_reload(self, client, db, filestore):
        job = _create_completed_job(db, filestore)

        client.post(f"/viewer/{job.id}/share", headers={"HX-Request": "true"})
        page = client.get(f"/viewer/{job.id}")

        assert ui_labels.VIEWER_SHARE_LINK_CREATED in flash_messages(page.text)

    def test_share_create_keeps_existing_token(self, client, db, filestore):
        job = _create_shared_job(db, filestore)

        client.post(f"/viewer/{job.id}/share")

        assert db.get_job(job.id).share_token == "test-share-token-not-real"

    def test_share_create_rejects_unfinished_job(self, client, db):
        job = _create_failed_job(db)

        resp = client.post(f"/viewer/{job.id}/share")

        assert resp.status_code == 404
        assert db.get_job(job.id).share_token is None

    def test_share_revoke_clears_token(self, client, db, filestore):
        job = _create_shared_job(db, filestore)

        resp = client.delete(f"/viewer/{job.id}/share")

        assert resp.status_code == 200
        assert db.get_job(job.id).share_token is None

    def test_shared_viewer_renders_without_login(self, app, db, filestore):
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)

        resp = TestClient(app).get(f"/shared/{job.share_token}")

        assert resp.status_code == 200
        assert "shared words" in resp.text

    def test_shared_viewer_uses_the_viewers_transcript_lines(self, app, db, filestore):
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)

        resp = TestClient(app).get(f"/shared/{job.share_token}")

        assert 'class="segment group' in resp.text
        assert 'id="speaker-mark-1"' in resp.text
        assert ui_labels.VIEWER_COPY_SEGMENT not in resp.text
        assert 'role="search"' in resp.text
        assert "/static/transcript.js" in resp.text

    def test_shared_viewer_unknown_token_returns_404(self, app):
        from fastapi.testclient import TestClient

        resp = TestClient(app).get("/shared/unknown-token")

        assert resp.status_code == 404

    def test_shared_viewer_revoked_token_returns_404(self, client, app, db, filestore):
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)
        client.delete(f"/viewer/{job.id}/share")

        resp = TestClient(app).get(f"/shared/{job.share_token}")

        assert resp.status_code == 404

    def test_shared_media_serves_source_without_login(self, app, db, filestore):
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)

        resp = TestClient(app).get(f"/shared/{job.share_token}/media")

        assert resp.status_code == 200
        assert resp.content == b"original audio bytes"

    @pytest.mark.parametrize("path", ["", "/media"])
    def test_share_link_stops_working_while_its_owner_is_deactivated(self, app, db, filestore, test_user, path):
        from fastapi.testclient import TestClient

        from whisper_ui.storage import users_repo

        job = _create_shared_job(db, filestore)
        job.owner_id = test_user.id
        db.update_job(job)
        anonymous = TestClient(app)

        users_repo.set_active(db.conn, test_user.id, active=False)
        deactivated = anonymous.get(f"/shared/{job.share_token}{path}")
        users_repo.set_active(db.conn, test_user.id, active=True)
        reactivated = anonymous.get(f"/shared/{job.share_token}{path}")

        assert deactivated.status_code == 404
        assert reactivated.status_code == 200

    @pytest.mark.parametrize("path", ["", "/media"])
    @pytest.mark.parametrize(
        ("owner", "status"),
        [("none", 200), ("missing", 404)],
        ids=["job-without-owner-is-shared", "owner-row-gone-is-not"],
    )
    def test_share_link_follows_the_owner_column(self, app, db, filestore, path, owner, status):
        """The app fixture gives every inserted job an owner, so set the column
        afterwards: jobs from before accounts existed have NULL, and an owner id
        whose user row is gone must not keep the link alive."""
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)
        owner_id = None if owner == "none" else 999_999
        db.conn.execute("UPDATE jobs SET owner_id = ? WHERE id = ?", (owner_id, job.id))
        db.conn.commit()

        resp = TestClient(app).get(f"/shared/{job.share_token}{path}")

        assert resp.status_code == status

    @pytest.mark.parametrize("path", ["", "/media"])
    def test_shared_responses_are_never_stored(self, app, db, filestore, path):
        """Whether a link works depends on the owner's account at request
        time, so neither the content nor a 404 may be kept by a cache."""
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)
        anonymous = TestClient(app)

        found = anonymous.get(f"/shared/{job.share_token}{path}")
        missing = anonymous.get(f"/shared/unknown-token{path}")

        assert found.status_code == 200
        assert found.headers["cache-control"] == "no-store"
        assert missing.status_code == 404
        assert missing.headers["cache-control"] == "no-store"

    def test_shared_media_missing_source_returns_404(self, app, db, filestore):
        from fastapi.testclient import TestClient

        job = _create_shared_job(db, filestore)
        filestore.detach_upload_dir(job.id)

        resp = TestClient(app).get(f"/shared/{job.share_token}/media")

        assert resp.status_code == 404


class TestUploadPost:
    def _upload(self, client, files=None, **form_data):
        data = {
            "language": form_data.get("language", "zh"),
            "model_name": form_data.get("model_name", "large-v3"),
            "num_speakers": form_data.get("num_speakers", "0"),
        }
        file_list = files or [("files", ("test.mp3", b"fake audio data", "audio/mpeg"))]
        return client.post("/upload", data=data, files=file_list, follow_redirects=False)

    @pytest.mark.parametrize(("language", "expected"), [("zh", BREEZE_MODEL), ("ja", FALLBACK_WHISPER_MODEL)])
    def test_upload_records_the_model_the_language_runs_on(self, client, db, language, expected):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            self._upload(client, language=language, model_name=BREEZE_MODEL)

        assert mock_enqueue.call_args[0][0].model_name == expected
        assert list_jobs(db)[0].model_name == expected

    def test_upload_post_redirects_to_clean_home_and_flashes(self, client, app):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._upload(client)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"
        # The success toast rides in the session flash, rendered on the next
        # full-page load rather than via query params.
        page = client.get("/jobs")
        assert flash_messages(page.text) == [ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "1")]

    def test_upload_flash_is_consumed_after_one_render(self, client, app):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            self._upload(client)
        first = client.get("/jobs")
        assert 'id="flash-data"' in first.text
        # Flash is one-shot: a reload no longer re-shows the toast.
        second = client.get("/jobs")
        assert 'id="flash-data"' not in second.text

    def test_upload_rejects_pdf_disguised_as_audio(self, client):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._upload(
                client,
                files=[("files", ("evil.mp3", b"%PDF-1.7 not really audio", "audio/mpeg"))],
            )
        assert resp.status_code == 303
        assert "error=invalid_content" in resp.headers["location"]

    def test_upload_rejects_html_disguised_as_audio(self, client):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._upload(
                client,
                files=[("files", ("evil.mp4", b"<!DOCTYPE html><html>", "video/mp4"))],
            )
        assert resp.status_code == 303
        assert "error=invalid_content" in resp.headers["location"]

    def test_upload_skips_invalid_file_but_submits_valid_ones(self, client, db, app):
        """A non-media file in a batch is skipped, not fatal: the valid files
        are still queued and the user is told how many were skipped (rather
        than the whole batch failing and prompting a duplicate re-upload)."""
        files = [
            ("files", ("good.mp3", b"ID3 fake audio payload", "audio/mpeg")),
            ("files", ("evil.mp3", b"%PDF-1.7 not really audio", "audio/mpeg")),
        ]
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            resp = self._upload(client, files=files)

        # Valid file went through; redirect is the success path to /jobs.
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"
        assert mock_enqueue.call_count == 1
        jobs = list_jobs(db)
        assert len(jobs) == 1 and jobs[0].filename == "good.mp3"
        # The toast reports the skipped file.
        page = client.get("/jobs")
        expected = ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "1") + ui_labels.TOAST_FILE_SKIPPED.replace(
            "{count}", "1"
        )
        assert flash_messages(page.text) == [expected]

    def test_upload_skips_file_when_write_fails_but_submits_valid_ones(self, client, db, app):
        """A disk write failure on one file degrades to a per-file skip (like
        the content/size checks), not a 500 that aborts the whole batch and
        strands the already-queued files."""
        files = [
            ("files", ("good.mp3", b"ID3 good audio", "audio/mpeg")),
            # Longer than the 255 bytes a file name may have on common file systems.
            ("files", ("a" * 300 + ".mp3", b"ID3 also audio", "audio/mpeg")),
            ("files", ("good-too.mp3", b"ID3 good audio", "audio/mpeg")),
        ]
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            resp = self._upload(client, files=files)

        assert resp.status_code == 303  # success path, not a 500
        assert mock_enqueue.call_count == 2
        jobs = list_jobs(db)
        assert {job.filename for job in jobs} == {"good.mp3", "good-too.mp3"}
        # Retention finds directories through the job rows, so it would never reclaim one left here.
        assert {path.name for path in app.state.settings.upload_dir.iterdir()} == {job.id for job in jobs}

    def test_upload_goes_on_when_a_received_file_cannot_be_read(self, client, db):
        """Large uploads are spooled to disk, so reading one back can fail too."""
        from starlette.datastructures import UploadFile

        real_read = UploadFile.read

        async def _read(upload, size=-1):
            if upload.filename == "bad.mp3":
                raise OSError("I/O error")
            return await real_read(upload, size)

        files = [("files", (name, b"ID3 audio", "audio/mpeg")) for name in ("one.mp3", "bad.mp3", "two.mp3")]
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch.object(UploadFile, "read", _read),
        ):
            assert self._upload(client, files=files).status_code == 303

        assert {job.filename for job in list_jobs(db)} == {"one.mp3", "two.mp3"}

    def test_upload_without_javascript_says_which_file_could_not_be_saved(self, client, filestore):
        with patch.object(filestore, "prepare_upload_dir", side_effect=OSError("disk full")):
            resp = self._upload(client)

        page = client.get(resp.headers["location"])
        assert ui_labels.UPLOAD_SAVE_FAILED.format(name="test.mp3") in page.text

    def test_upload_goes_on_when_a_job_directory_cannot_be_created(self, client, db, filestore):
        real_prepare, calls = filestore.prepare_upload_dir, []

        def _prepare(job_id):
            calls.append(job_id)
            if len(calls) == 1:
                raise OSError("disk full")
            return real_prepare(job_id)

        files = [("files", (name, b"ID3 audio", "audio/mpeg")) for name in ("first.mp3", "second.mp3")]
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch.object(filestore, "prepare_upload_dir", side_effect=_prepare),
        ):
            assert self._upload(client, files=files).status_code == 303
            assert [job.filename for job in list_jobs(db)] == ["second.mp3"]

            calls.clear()
            urls = "https://youtu.be/dQw4w9WgXcQ\nhttps://youtu.be/9bZkp7q19f0"
            data = {"url": urls, "language": "zh", "model_name": "large-v3"}
            resp = client.post("/upload/url", data=data, follow_redirects=False)

        assert resp.status_code == 303
        assert len([job for job in list_jobs(db) if job.source_url]) == 1

    def test_upload_clamps_diarization_and_llm_when_unavailable(self, client, db, app):
        # Force neither hf_token nor ollama_base_url, so both opt-in flags must
        # be clamped to False at persistence even when posted true.
        app.state.settings = app.state.settings.model_copy(update={"hf_token": "", "ollama_base_url": ""})
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            resp = client.post(
                "/upload",
                data={
                    "language": "zh",
                    "model_name": "large-v3",
                    "num_speakers": "0",
                    "enable_diarization": "true",
                    "llm_correction_enabled": "true",
                },
                files=[("files", ("test.mp3", b"fake audio data", "audio/mpeg"))],
                follow_redirects=False,
            )
        assert resp.status_code == 303
        job = mock_enqueue.call_args[0][0]
        assert job.enable_diarization is False
        assert job.llm_correction_enabled is False

    def test_upload_passes_through_flags_when_services_available(self, client, db, app):
        app.state.settings = app.state.settings.model_copy(
            update={"hf_token": "hf-test-not-real", "ollama_base_url": "http://ollama:11434"}
        )
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            resp = client.post(
                "/upload",
                data={
                    "language": "zh",
                    "model_name": "large-v3",
                    "num_speakers": "0",
                    "enable_diarization": "true",
                    "llm_correction_enabled": "true",
                },
                files=[("files", ("test.mp3", b"fake audio data", "audio/mpeg"))],
                follow_redirects=False,
            )
        assert resp.status_code == 303
        job = mock_enqueue.call_args[0][0]
        assert job.enable_diarization is True
        assert job.llm_correction_enabled is True

    def test_upload_no_file_redirects(self, client):
        resp = client.post("/upload", data={"language": "zh"}, follow_redirects=False)
        assert resp.status_code == 303
        assert "error=no_file" in resp.headers["location"]

    def test_upload_invalid_language_redirects(self, client):
        resp = self._upload(client, language="xx_invalid")
        assert resp.status_code == 303
        location = resp.headers["location"]
        assert "error=invalid_language" in location
        assert "value=xx_invalid" in location

    def test_upload_accepts_auto_language(self, client):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            resp = self._upload(client, language="auto")
        assert resp.status_code == 303
        assert "error" not in resp.headers["location"]
        job = mock_enqueue.call_args[0][0]
        assert job.language == "auto"

    def test_upload_invalid_model_redirects(self, client):
        resp = self._upload(client, model_name="nonexistent-model")
        assert resp.status_code == 303
        location = resp.headers["location"]
        assert "error=invalid_model" in location
        assert "value=nonexistent-model" in location

    def test_upload_file_too_large_redirects(self, client, app):
        app.state.settings = app.state.settings.model_copy(update={"max_upload_size": 10})
        files = [("files", ("big.mp3", b"x" * 20, "audio/mpeg"))]
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._upload(client, files=files)
        assert resp.status_code == 303
        assert "error=too_large" in resp.headers["location"]

    def test_upload_too_large_url_encodes_special_chars(self, client, app):
        app.state.settings = app.state.settings.model_copy(update={"max_upload_size": 5})
        files = [("files", ("evil&limit=1.mp3", b"x" * 10, "audio/mpeg"))]
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._upload(client, files=files)
        assert resp.status_code == 303
        location = resp.headers["location"]
        # '&' in filename must be percent-encoded, not split the query string
        assert "evil%26limit%3D1.mp3" in location

    def test_upload_too_large_leaves_no_directory_behind(self, client, app, filestore):
        app.state.settings = app.state.settings.model_copy(update={"max_upload_size": 5})
        files = [("files", ("big.mp3", b"x" * 10, "audio/mpeg"))]
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._upload(client, files=files)
        assert resp.status_code == 303
        assert list(filestore._upload_dir.iterdir()) == []

    def test_upload_unsupported_format_redirects(self, client):
        files = [("files", ("document.pdf", b"fake pdf", "application/pdf"))]
        resp = self._upload(client, files=files)
        assert resp.status_code == 303
        assert "error=no_files" in resp.headers["location"]

    def test_upload_logs_batch_start_and_finish(self, client, app, caplog):
        import logging as _logging

        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.upload"),
        ):
            self._upload(client)

        messages = [r.getMessage() for r in caplog.records]
        assert any("upload batch starting" in m and "files=1" in m for m in messages)
        assert any("upload job inserted" in m and "filename='test.mp3'" in m for m in messages)
        assert any("upload batch finished" in m and "submitted=1" in m for m in messages)

    def test_upload_log_reflects_clamped_flags_not_raw_request(self, client, app, caplog):
        import logging as _logging

        # Without hf_token / ollama_base_url the posted flags are clamped to
        # False; the "job inserted" log must report the clamped job.* values,
        # not the misleading raw request flags.
        app.state.settings = app.state.settings.model_copy(update={"hf_token": "", "ollama_base_url": ""})
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.upload"),
        ):
            client.post(
                "/upload",
                data={
                    "language": "zh",
                    "model_name": "large-v3",
                    "num_speakers": "0",
                    "enable_diarization": "true",
                    "llm_correction_enabled": "true",
                },
                files=[("files", ("test.mp3", b"fake audio data", "audio/mpeg"))],
                follow_redirects=False,
            )

        inserted = next(r.getMessage() for r in caplog.records if "upload job inserted" in r.getMessage())
        assert "diarize=False" in inserted
        assert "llm=False" in inserted

    def test_upload_too_large_logs_skip(self, client, app, caplog):
        import logging as _logging

        app.state.settings = app.state.settings.model_copy(update={"max_upload_size": 5})
        files = [("files", ("big.mp3", b"x" * 10, "audio/mpeg"))]
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            caplog.at_level(_logging.WARNING, logger="whisper_ui.web.routes.upload"),
        ):
            self._upload(client, files=files)

        assert any("upload skipped" in r.getMessage() for r in caplog.records)

    def test_upload_partial_enqueue_failure_reports_failed_count(self, client, app, db):
        # First file succeeds, second raises — simulate a transient Redis error.
        enqueue_side_effects = [None, Exception("Redis hiccup")]
        files = [
            ("files", ("a.mp3", b"data1", "audio/mpeg")),
            ("files", ("b.mp3", b"data2", "audio/mpeg")),
        ]
        with patch(
            "whisper_ui.web.routes.upload.enqueue_pipeline",
            side_effect=enqueue_side_effects,
        ):
            resp = self._upload(client, files=files)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"
        page = client.get("/jobs")
        expected = ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "1") + ui_labels.TOAST_UPLOAD_FAILED.replace(
            "{count}", "1"
        )
        assert flash_messages(page.text) == [expected]
        statuses = sorted(j.status for j in list_jobs(db))
        assert statuses == sorted([JobStatus.QUEUED, JobStatus.FAILED])

    def test_upload_htmx_error_escapes_html(self, client, app):
        """Verify htmx error responses escape user input to prevent XSS."""
        files = [("files", ("test.mp3", b"fake", "audio/mpeg"))]
        resp = client.post(
            "/upload",
            data={"language": "<script>alert(1)</script>", "model_name": "large-v3"},
            files=files,
            headers={"HX-Request": "true"},
            follow_redirects=False,
        )
        assert "<script>" not in resp.text
        assert "&lt;script&gt;" in resp.text


class TestUploadRequestSizeLimit:
    """The per-request cap, wired into the real app (see test_upload_limit_middleware)."""

    @pytest.fixture
    def small_cap_app(self, app, settings):
        # The smallest request cap create_app accepts for a 500-byte file cap.
        capped = settings.model_copy(
            update={"max_upload_size": 500, "max_upload_request_size": 500 + MULTIPART_HEADROOM_BYTES}
        )
        with patch("whisper_ui.core.config.get_settings", return_value=capped):
            application = create_app()
        application.state = app.state
        return application

    def test_oversized_batch_gets_413_with_headers(self, small_cap_app, test_user):
        client = authed_test_client(small_cap_app, test_user)
        half = b"x" * (MULTIPART_HEADROOM_BYTES // 2 + 1000)
        files = [("files", ("a.mp3", half, "audio/mpeg")), ("files", ("b.mp3", half, "audio/mpeg"))]
        resp = client.post("/upload", data={"language": "zh"}, files=files, follow_redirects=False)
        assert resp.status_code == 413
        assert resp.text == ui_labels.UPLOAD_REQUEST_TOO_LARGE.format(limit="1 MB")
        assert resp.headers["X-Content-Type-Options"] == "nosniff"
        assert resp.headers["X-Request-ID"]

    def test_anonymous_oversized_upload_is_sent_to_login_first(self, small_cap_app):
        from fastapi.testclient import TestClient

        files = [("files", ("a.mp3", b"x" * (MULTIPART_HEADROOM_BYTES + 1000), "audio/mpeg"))]
        resp = TestClient(small_cap_app).post(
            "/upload", files=files, headers={"origin": "http://testserver"}, follow_redirects=False
        )
        assert resp.status_code == 302
        assert resp.headers["location"].startswith("/login")

    def test_language_options_say_when_to_pick_chinese_or_auto(self, client):
        html = client.get("/").text

        for code in ("zh", "auto"):
            assert f">{ui_labels.UPLOAD_LANGUAGE_OPTIONS[code]}</option>" in html
        assert "data-tip=" not in html

    def test_language_select_is_named_by_a_visible_label(self, client):
        html = client.get("/").text

        assert '<label class="select-chip" for="upload-language">' in html
        assert '<select id="upload-language" name="language">' in html

    def test_upload_settings_are_labelled_checkboxes(self, client):
        html = client.get("/").text

        for name in ("enable_diarization", "convert_to_traditional", "llm_correction_enabled"):
            assert re.search(rf'<label class="toggle-chip">\s*<input type="checkbox" name="{name}"', html)

    def test_upload_page_has_no_scene_presets(self, client):
        html = client.get("/").text

        assert "applyPreset" not in html

    def test_upload_page_states_why_a_setting_is_unavailable(self, client, app):
        app.state.settings = app.state.settings.model_copy(update={"hf_token": "", "ollama_base_url": ""})

        html = client.get("/").text

        assert re.search(r'name="enable_diarization"[^>]*\sdisabled', html)
        assert re.search(r'name="llm_correction_enabled"[^>]*\sdisabled', html)
        assert ui_labels.UPLOAD_DIARIZATION_UNAVAILABLE in html
        assert ui_labels.UPLOAD_LLM_CORRECTION_UNAVAILABLE in html

    def test_upload_page_ties_each_unavailable_reason_to_its_setting(self, client, app):
        app.state.settings = app.state.settings.model_copy(update={"hf_token": "", "ollama_base_url": ""})

        html = client.get("/").text

        for field, reason_id in (
            ("enable_diarization", "diarization-unavailable"),
            ("llm_correction_enabled", "llm-correction-unavailable"),
        ):
            assert re.search(rf'name="{field}"[^>]*aria-describedby="{reason_id}"', html)
            assert f'id="{reason_id}"' in html

    def test_speaker_count_offers_auto_and_every_allowed_count(self, client):
        html = client.get("/").text

        select = re.search(r'<select id="upload-num-speakers" name="num_speakers".*?</select>', html, re.S).group(0)
        values = re.findall(r'<option value="(\d+)"', select)
        assert values == [str(n) for n in range(MAX_NUM_SPEAKERS + 1)]

    def test_upload_page_exposes_both_caps_to_the_form(self, client, settings):
        resp = client.get("/")
        assert f"maxFileSize: {settings.max_upload_size}," in resp.text
        assert f"maxRequestSize: {settings.max_upload_request_size}," in resp.text
        assert "multipartHeadroom: 1048576," in resp.text


class TestUploadURLPost:
    def _post_url(self, client, url="https://www.youtube.com/watch?v=dQw4w9WgXcQ", **form_data):
        data = {
            "url": url,
            "language": form_data.get("language", "zh"),
            "model_name": form_data.get("model_name", "large-v3"),
            "num_speakers": form_data.get("num_speakers", "0"),
        }
        return client.post("/upload/url", data=data, follow_redirects=False)

    def test_upload_url_submits_job(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._post_url(client)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"
        page = client.get("/jobs")
        assert flash_messages(page.text) == [ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "1")]

    def test_upload_url_runs_breeze_with_auto_detect_on_the_fallback(self, client, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            self._post_url(client, language="auto", model_name=BREEZE_MODEL)

        assert list_jobs(db)[0].model_name == FALLBACK_WHISPER_MODEL

    def test_upload_url_creates_job_with_source_url(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            self._post_url(client)
        jobs = list_jobs(db)
        assert len(jobs) == 1
        assert jobs[0].source_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_upload_x_url_submits_job(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = self._post_url(client, url="https://x.com/jack/status/20")
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"

    def test_upload_x_url_creates_job_with_canonical_source_url(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            self._post_url(client, url="https://x.com/jack/status/20?s=20")
        jobs = list_jobs(db)
        assert len(jobs) == 1
        assert jobs[0].source_url == "https://x.com/i/status/20"

    def test_upload_twitter_com_url_accepted(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            self._post_url(client, url="https://twitter.com/jack/status/20")
        jobs = list_jobs(db)
        assert len(jobs) == 1
        assert jobs[0].source_url == "https://x.com/i/status/20"

    def test_upload_x_profile_url_rejected(self, client):
        resp = self._post_url(client, url="https://x.com/jack")
        assert resp.status_code == 303
        assert "error=all_invalid_urls" in resp.headers["location"]

    def test_upload_invalid_url_redirects(self, client):
        resp = self._post_url(client, url="https://example.com/not-youtube")
        assert resp.status_code == 303
        assert "error=all_invalid_urls" in resp.headers["location"]

    def test_upload_unsupported_playlist_url_redirects(self, client):
        """Login-bound lists (Watch Later) cannot be expanded anonymously and
        are rejected with the playlist error, not silently dropped."""
        resp = self._post_url(client, url="https://www.youtube.com/playlist?list=WL")
        assert resp.status_code == 303
        assert "error=playlist" in resp.headers["location"]

    def test_upload_empty_url_returns_422(self, client):
        resp = self._post_url(client, url="")
        assert resp.status_code == 422

    def test_upload_url_invalid_language(self, client):
        resp = self._post_url(client, language="xx_invalid")
        assert resp.status_code == 303
        assert "error=invalid_language" in resp.headers["location"]

    def test_upload_url_htmx_returns_redirect_header(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline"):
            resp = client.post(
                "/upload/url",
                data={
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "language": "zh",
                    "model_name": "large-v3",
                    "num_speakers": "0",
                },
                headers={"HX-Request": "true"},
                follow_redirects=False,
            )
        assert resp.status_code == 204
        assert resp.headers.get("HX-Redirect") == "/"

    def test_upload_url_passes_job_without_probed_duration(self, client, app, db):
        with patch("whisper_ui.web.routes.upload.enqueue_pipeline") as mock_enqueue:
            self._post_url(client)
        mock_enqueue.assert_called_once()
        # URL uploads cannot be probed until after download; the dispatcher
        # receives the Job with duration=None so the timeout helper picks the
        # settings.job_timeout_default internally.
        enqueued_job = mock_enqueue.call_args[0][0]
        assert enqueued_job.duration is None
        assert enqueued_job.source_url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    def test_upload_url_enqueue_failure_redirects_home_with_failed_count(self, client, app, db):
        """When enqueue fails the jobs are already persisted as FAILED; the
        redirect must land on /jobs so the user can see them, matching how
        /upload (file route) handles partial/total enqueue failures.
        """
        with patch(
            "whisper_ui.web.routes.upload.enqueue_pipeline",
            side_effect=Exception("Redis connection lost"),
        ):
            resp = self._post_url(client)
        assert resp.status_code == 303
        assert resp.headers["location"] == "/"
        page = client.get("/jobs")
        assert flash_messages(page.text) == [
            ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "0")
            + ui_labels.TOAST_UPLOAD_FAILED.replace("{count}", "1")
        ]
        jobs = list_jobs(db)
        assert len(jobs) == 1
        assert jobs[0].status == JobStatus.FAILED

    def test_upload_url_enqueue_failure_htmx_returns_hx_redirect_to_jobs(self, client, app, db):
        """htmx variant: same behaviour, delivered via HX-Redirect so the
        fragment swap does not swallow the FAILED-job visibility.
        """
        with patch(
            "whisper_ui.web.routes.upload.enqueue_pipeline",
            side_effect=Exception("Redis connection lost"),
        ):
            resp = client.post(
                "/upload/url",
                data={
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    "language": "zh",
                    "model_name": "large-v3",
                    "num_speakers": "0",
                },
                headers={"HX-Request": "true"},
                follow_redirects=False,
            )
        assert resp.status_code == 204
        assert resp.headers.get("HX-Redirect") == "/"
        jobs = list_jobs(db)
        assert len(jobs) == 1
        assert jobs[0].status == JobStatus.FAILED


class TestUploadPlaylistPost:
    _PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLrAXtmErZgOeiKm4sgNOknGvNjby9efdf"
    _VIDEO_URLS = [
        "https://www.youtube.com/watch?v=aaaaaaaaaaa",
        "https://www.youtube.com/watch?v=bbbbbbbbbbb",
        "https://www.youtube.com/watch?v=ccccccccccc",
    ]

    def _post_url(self, client, url):
        data = {"url": url, "language": "zh", "model_name": "large-v3", "num_speakers": "0"}
        return client.post("/upload/url", data=data, follow_redirects=False)

    def _info(self, video_urls=None, title="Team Meetings 2026Q2", unavailable_count=0):
        from whisper_ui.web.playlist import PlaylistInfo

        return PlaylistInfo(
            title=title, video_urls=video_urls or list(self._VIDEO_URLS), unavailable_count=unavailable_count
        )

    def test_upload_playlist_expands_to_batch_with_shared_id_and_title(self, client, app, db):
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch("whisper_ui.web.routes.upload.expand_playlist", return_value=self._info()),
        ):
            resp = self._post_url(client, url=self._PLAYLIST_URL)

        assert resp.status_code == 303
        assert resp.headers["location"] == "/"
        jobs = list_jobs(db)
        assert sorted(j.source_url for j in jobs) == self._VIDEO_URLS
        assert len({j.batch_id for j in jobs}) == 1
        assert jobs[0].batch_id is not None
        assert {j.batch_title for j in jobs} == {"Team Meetings 2026Q2"}

    def test_upload_playlist_with_single_video_creates_plain_job(self, client, app, db):
        info = self._info(video_urls=self._VIDEO_URLS[:1])
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch("whisper_ui.web.routes.upload.expand_playlist", return_value=info),
        ):
            self._post_url(client, url=self._PLAYLIST_URL)

        jobs = list_jobs(db)
        assert len(jobs) == 1
        assert jobs[0].batch_id is None
        assert jobs[0].batch_title is None

    def test_upload_duplicate_playlist_lines_still_carry_title(self, client, app, db):
        """The same playlist pasted twice is still a pure single-playlist
        submission: one expansion, one set of jobs, title kept, and the
        unavailable count reported once (not multiplied by paste count)."""
        doubled = f"{self._PLAYLIST_URL}\n{self._PLAYLIST_URL}"
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch(
                "whisper_ui.web.routes.upload.expand_playlist",
                return_value=self._info(unavailable_count=2),
            ) as mock_expand,
        ):
            resp = self._post_url(client, url=doubled)

        assert resp.status_code == 303
        mock_expand.assert_called_once()
        jobs = list_jobs(db)
        assert sorted(j.source_url for j in jobs) == self._VIDEO_URLS
        assert {j.batch_title for j in jobs} == {"Team Meetings 2026Q2"}
        page = client.get("/jobs")
        expected = (
            ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "3")
            + ui_labels.TOAST_URL_SKIPPED.replace("{count}", "2")
            + ui_labels.TOAST_URL_DEDUPED.replace("{count}", "3")
        )
        assert flash_messages(page.text) == [expected]

    def test_upload_playlist_mixed_with_video_shares_batch_without_title(self, client, app, db):
        mixed = f"{self._PLAYLIST_URL}\nhttps://www.youtube.com/watch?v=dQw4w9WgXcQ"
        info = self._info(video_urls=self._VIDEO_URLS[:2])
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch("whisper_ui.web.routes.upload.expand_playlist", return_value=info),
        ):
            self._post_url(client, url=mixed)

        jobs = list_jobs(db)
        assert len(jobs) == 3
        assert len({j.batch_id for j in jobs}) == 1
        assert jobs[0].batch_id is not None
        assert {j.batch_title for j in jobs} == {None}

    def test_upload_playlist_overlapping_explicit_video_dedupes(self, client, app, db):
        mixed = f"{self._PLAYLIST_URL}\n{self._VIDEO_URLS[0]}"
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch("whisper_ui.web.routes.upload.expand_playlist", return_value=self._info()),
        ):
            resp = self._post_url(client, url=mixed)

        assert resp.status_code == 303
        assert len(list_jobs(db)) == 3
        page = client.get("/jobs")
        expected = ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "3") + ui_labels.TOAST_URL_DEDUPED.replace(
            "{count}", "1"
        )
        assert flash_messages(page.text) == [expected]

    def test_upload_playlist_unavailable_entries_reported_as_skipped(self, client, app, db):
        info = self._info(unavailable_count=2)
        with (
            patch("whisper_ui.web.routes.upload.enqueue_pipeline"),
            patch("whisper_ui.web.routes.upload.expand_playlist", return_value=info),
        ):
            self._post_url(client, url=self._PLAYLIST_URL)

        page = client.get("/jobs")
        expected = ui_labels.TOAST_UPLOAD_SUCCESS.replace("{count}", "3") + ui_labels.TOAST_URL_SKIPPED.replace(
            "{count}", "2"
        )
        assert flash_messages(page.text) == [expected]

    def test_upload_playlist_too_large_redirects_with_count(self, client):
        from whisper_ui.core.constants import MAX_BATCH_SIZE
        from whisper_ui.web.playlist import PlaylistTooLargeError

        with patch(
            "whisper_ui.web.routes.upload.expand_playlist",
            side_effect=PlaylistTooLargeError(250, MAX_BATCH_SIZE),
        ):
            resp = self._post_url(client, url=self._PLAYLIST_URL)

        assert resp.status_code == 303
        assert "error=playlist_too_large" in resp.headers["location"]
        assert "count=250" in resp.headers["location"]

    def test_upload_playlist_too_large_without_count_omits_count_param(self, client):
        from whisper_ui.core.constants import MAX_BATCH_SIZE
        from whisper_ui.web.playlist import PlaylistTooLargeError

        with patch(
            "whisper_ui.web.routes.upload.expand_playlist",
            side_effect=PlaylistTooLargeError(None, MAX_BATCH_SIZE),
        ):
            resp = self._post_url(client, url=self._PLAYLIST_URL)

        assert resp.status_code == 303
        assert "error=playlist_too_large" in resp.headers["location"]
        assert "count=" not in resp.headers["location"]

    @pytest.mark.parametrize(
        "exc_name,error_code",
        [
            ("PlaylistEmptyError", "playlist_empty"),
            ("PlaylistUnavailableError", "playlist_unavailable"),
            ("PlaylistFetchError", "playlist_fetch_failed"),
        ],
    )
    def test_upload_playlist_expansion_failures_map_to_error_codes(self, client, db, exc_name, error_code):
        from whisper_ui.web import playlist as playlist_mod

        exc_cls = getattr(playlist_mod, exc_name)
        with patch("whisper_ui.web.routes.upload.expand_playlist", side_effect=exc_cls("boom")):
            resp = self._post_url(client, url=self._PLAYLIST_URL)

        assert resp.status_code == 303
        assert f"error={error_code}" in resp.headers["location"]
        assert list_jobs(db) == [], "a failed expansion must not persist any job"

    def test_upload_playlist_pushing_total_over_limit_rejected(self, client, db):
        from whisper_ui.core.constants import MAX_BATCH_SIZE

        full = [f"https://www.youtube.com/watch?v=vid{i:08d}" for i in range(MAX_BATCH_SIZE)]
        mixed = f"{self._PLAYLIST_URL}\nhttps://www.youtube.com/watch?v=dQw4w9WgXcQ"
        with patch("whisper_ui.web.routes.upload.expand_playlist", return_value=self._info(video_urls=full)):
            resp = self._post_url(client, url=mixed)

        assert resp.status_code == 303
        assert "error=too_many_urls" in resp.headers["location"]
        assert f"count={MAX_BATCH_SIZE + 1}" in resp.headers["location"]
        assert list_jobs(db) == []


class TestBatchRoutes:
    _BATCH_ID = "a" * 32

    def _create_batch(self, db, filestore, batch_id=None):
        batch_id = batch_id or self._BATCH_ID
        jobs = []
        for i, name in enumerate(["a.mp3", "b.mp3"]):
            result = TranscriptResult(
                segments=[Segment(start=0.0, end=1.0, text=f"Hello {i}")],
                language="zh",
                duration=1.0,
            )
            job = Job(filename=name, status=JobStatus.COMPLETED, language="zh", batch_id=batch_id)
            filestore.save_result(job.id, result)
            job.result_path = "dummy"
            db.insert_job(job)
            jobs.append(job)
        return jobs

    def test_job_list_batch_header_shows_batch_title(self, client, db, filestore):
        batch_id = "e" * 32
        for name in ["ep1.mp4", "ep2.mp4"]:
            db.insert_job(
                Job(filename=name, status=JobStatus.COMPLETED, batch_id=batch_id, batch_title="會議錄影 2026Q2")
            )

        resp = client.get("/jobs/list")

        assert resp.status_code == 200
        assert ui_labels.JOBS_BATCH_LABEL_TITLED.format(title="會議錄影 2026Q2", count=2) in resp.text

    def test_job_list_batch_header_without_title_falls_back_to_count_label(self, client, db, filestore):
        self._create_batch(db, filestore)

        resp = client.get("/jobs/list")

        assert resp.status_code == 200
        assert ui_labels.JOBS_BATCH_LABEL.format(count=2) in resp.text

    def test_batch_download_success(self, client, db, filestore):
        self._create_batch(db, filestore)
        resp = client.get(f"/jobs/batch/{self._BATCH_ID}/download?format_name=txt")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/zip"

    def test_batch_download_not_found(self, client):
        resp = client.get(f"/jobs/batch/{'0' * 32}/download?format_name=srt")
        assert resp.status_code == 404

    def test_batch_download_invalid_format(self, client, db, filestore):
        self._create_batch(db, filestore)
        resp = client.get(f"/jobs/batch/{self._BATCH_ID}/download?format_name=invalid")
        assert resp.status_code == 400

    def test_batch_download_invalid_id_returns_400(self, client):
        resp = client.get("/jobs/batch/not-hex/download?format_name=srt")
        assert resp.status_code == 400

    def test_retry_batch(self, client, db, app):
        batch_id = "b" * 32
        job = Job(filename="fail.mp3", status=JobStatus.FAILED, error="err", batch_id=batch_id)
        db.insert_job(job)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline"):
            resp = client.post(f"/jobs/batch/{batch_id}/retry")
        assert resp.status_code == 204

    def test_retry_batch_url_job_passes_none_duration(self, client, db, app):
        batch_id = "d" * 32
        job = Job(
            filename="url.mp3",
            status=JobStatus.FAILED,
            error="err",
            batch_id=batch_id,
            source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        db.insert_job(job)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline") as mock_enqueue:
            resp = client.post(f"/jobs/batch/{batch_id}/retry")
        assert resp.status_code == 204
        mock_enqueue.assert_called_once()
        assert mock_enqueue.call_args[0][0].duration is None

    def test_retry_batch_enqueue_failure_uses_shared_label(self, client, db):
        # All three retry paths must surface the same localized message;
        # this one previously hardcoded an English string.
        from whisper_ui.ui import labels as ui_labels

        batch_id = "e" * 32
        job = Job(filename="boom.mp3", status=JobStatus.FAILED, error="err", batch_id=batch_id)
        db.insert_job(job)
        with patch("whisper_ui.web.routes.jobs.enqueue_pipeline", side_effect=RuntimeError("redis down")):
            resp = client.post(f"/jobs/batch/{batch_id}/retry")
        assert resp.status_code == 204
        refreshed = db.get_job(job.id)
        assert refreshed.status == JobStatus.FAILED
        assert refreshed.error == ui_labels.UPLOAD_ENQUEUE_FAILED

    def test_delete_batch(self, client, db, filestore):
        batch_id = "c" * 32
        jobs = self._create_batch(db, filestore, batch_id=batch_id)
        resp = client.delete(f"/jobs/batch/{batch_id}")
        assert resp.status_code == 204
        for job in jobs:
            assert db.get_job(job.id) is None

    @pytest.mark.parametrize("query", ["status=failed", "q=a", "status=failed&q=a"])
    def test_delete_all_covers_only_the_jobs_the_filter_shows(self, client, db, query):
        """Neither what the filter hides nor what is on another page."""
        batch_id = "d" * 32
        for name, status in (("b.mp3", JobStatus.FAILED), ("a.mp3", JobStatus.COMPLETED)):
            db.insert_job(Job(filename=name, status=status, batch_id=batch_id))
        for _ in range(DEFAULT_JOBS_PER_PAGE + 1):
            db.insert_job(Job(filename="a.mp3", status=JobStatus.FAILED, batch_id=batch_id))
        before = {job.id for job in db.list_jobs_by_batch(batch_id)}
        html = client.get(f"/jobs/list?{query}").text
        shown = set(re.findall(r'id="job-([0-9a-f]{32})"', html))
        job_ids, filtered = re.search(rf"deleteBatch\('{batch_id}', '([^']+)'.split\(','\), (\w+)\)", html).groups()
        assert filtered == "true"

        assert client.post("/jobs/bulk/delete", data={"job_ids": job_ids}).status_code == 204

        assert len(shown) == DEFAULT_JOBS_PER_PAGE
        assert before - {job.id for job in db.list_jobs_by_batch(batch_id)} == shown

    def test_retry_batch_emits_summary_log(self, client, db, caplog):
        import logging as _logging

        batch_id = "e" * 32
        for i in range(3):
            db.insert_job(
                Job(filename=f"f{i}.mp3", status=JobStatus.FAILED, error="err", batch_id=batch_id),
            )
        with (
            patch("whisper_ui.web.routes.jobs.enqueue_pipeline"),
            caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.jobs"),
        ):
            client.post(f"/jobs/batch/{batch_id}/retry")

        summary = next(r.getMessage() for r in caplog.records if "batch retry finished" in r.getMessage())
        assert "retried=3" in summary
        assert "total=3" in summary

    def test_delete_batch_emits_summary_log(self, client, db, filestore, caplog):
        import logging as _logging

        batch_id = "f" * 32
        self._create_batch(db, filestore, batch_id=batch_id)
        with caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.jobs"):
            client.delete(f"/jobs/batch/{batch_id}")

        summary = next(r.getMessage() for r in caplog.records if "batch deleted" in r.getMessage())
        assert "deleted=" in summary
        assert batch_id in summary

    def test_delete_batch_removes_all_rows_and_logs_orphan_on_filestore_failure(self, client, db, filestore, caplog):
        """Row-first batch delete (C5): every terminal row is removed
        atomically (closing the delete/retry race). A file-reclaim failure on
        one job leaves that job's files orphaned (logged), not its DB row — so
        the whole batch clears and the summary counts all rows deleted.
        """
        import logging as _logging

        from whisper_ui.core.models import Job, JobStatus

        batch_id = "1" * 32
        jobs = [Job(filename=f"f{i}.mp3", status=JobStatus.COMPLETED, batch_id=batch_id) for i in range(3)]
        for j in jobs:
            db.insert_job(j)

        original_delete = filestore.delete_job_files
        call_count = {"n": 0}

        def _failing_delete(job_id):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise PermissionError("denied for middle job")
            return original_delete(job_id)

        with (
            patch.object(filestore, "delete_job_files", side_effect=_failing_delete),
            caplog.at_level(_logging.INFO, logger="whisper_ui.web.routes.jobs"),
        ):
            resp = client.delete(f"/jobs/batch/{batch_id}")

        assert resp.status_code == 204
        # All rows removed row-first, including the one whose file reclaim failed.
        assert db.get_job(jobs[0].id) is None
        assert db.get_job(jobs[1].id) is None
        assert db.get_job(jobs[2].id) is None

        summary = next(r.getMessage() for r in caplog.records if "batch deleted" in r.getMessage())
        assert "deleted=3" in summary
        assert "total=3" in summary
        # The orphaned files from the failed reclaim are logged for cleanup.
        assert any("row removed but filestore reclaim failed" in r.getMessage() for r in caplog.records)


class TestRetentionSweep:
    """End-to-end checks on _run_retention_sweep's backlog handling.

    Reclaiming an upload dir does not modify the corresponding DB row
    (the row + result.json are kept so the viewer keeps working). That
    means the same id list comes back on every sweep; the loop must
    therefore only count *successful* deletions against the batch limit,
    otherwise a backlog larger than the limit stalls forever on the
    first N already-reclaimed ids.
    """

    def _make_expired_completed_job(self, db, filestore, settings, idx: int, old_iso: str) -> str:
        from whisper_ui.core.models import Job

        job = Job(filename=f"old-{idx}.mp3", status=JobStatus.COMPLETED, language="zh")
        db.insert_job(job)
        # Seed an upload dir so the sweep has something to reclaim.
        (settings.upload_dir / job.id).mkdir(parents=True)
        (settings.upload_dir / job.id / "source.mp3").write_bytes(b"x")
        # Backdate updated_at past the retention threshold.
        db._conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (old_iso, job.id))
        db._conn.commit()
        return job.id

    def test_sweep_progresses_past_batch_limit_across_runs(self, db, filestore, settings, tmp_dir):
        """Two-sweep walk: a backlog of (limit + 52) drains in one full
        batch + one partial batch instead of stalling on the first batch.
        Regression for PR #41 followup F-batch-stall."""
        from datetime import UTC, datetime, timedelta

        from whisper_ui.web.app import _run_retention_sweep

        limit = 50  # keep the test fast; algorithm is identical at any limit
        backlog = limit + 20  # one full batch + a partial batch left over
        now = datetime.now(UTC)
        old_iso = (now - timedelta(days=30)).isoformat()
        threshold_iso = (now - timedelta(days=7)).isoformat()

        job_ids = [self._make_expired_completed_job(db, filestore, settings, i, old_iso) for i in range(backlog)]

        # Close the test's fixture-owned connection so the sweep's
        # short-lived connection sees the committed rows.
        db.close()

        # Sweep 1: fills its budget with successful deletions.
        removed_1 = _run_retention_sweep(settings.database_path, filestore, threshold_iso, limit)
        assert removed_1 == limit
        remaining_after_1 = sum(1 for jid in job_ids if (settings.upload_dir / jid).exists())
        assert remaining_after_1 == backlog - limit

        # Sweep 2: must reach the leftover 20 even though the first
        # `limit` ids in the query result are now already-reclaimed.
        removed_2 = _run_retention_sweep(settings.database_path, filestore, threshold_iso, limit)
        assert removed_2 == backlog - limit
        remaining_after_2 = sum(1 for jid in job_ids if (settings.upload_dir / jid).exists())
        assert remaining_after_2 == 0

        # Sweep 3: nothing left to do.
        removed_3 = _run_retention_sweep(settings.database_path, filestore, threshold_iso, limit)
        assert removed_3 == 0

    def test_sweep_keeps_the_dir_of_a_job_retried_after_listing(self, db, filestore, settings, monkeypatch):
        """A retry that claims a listed FAILED URL job before the sweep reaches
        it keeps its upload dir: the worker may already be downloading into it."""
        from datetime import UTC, datetime, timedelta

        from whisper_ui.core.models import Job
        from whisper_ui.storage.database import JobDatabase
        from whisper_ui.web.app import _run_retention_sweep

        now = datetime.now(UTC)
        job = Job(filename="url", status=JobStatus.FAILED, source_url="https://www.youtube.com/watch?v=x")
        db.insert_job(job)
        db._conn.execute(
            "UPDATE jobs SET updated_at = ? WHERE id = ?", ((now - timedelta(days=30)).isoformat(), job.id)
        )
        db._conn.commit()
        download = filestore.prepare_upload_dir(job.id) / "video.mp4"
        download.write_bytes(b"x")

        listed = JobDatabase.list_reclaimable_upload_job_ids

        def list_then_retry(self, threshold_iso):
            ids = listed(self, threshold_iso)
            assert db.try_claim_retry(job.id, None)  # the user's retry lands here
            return ids

        monkeypatch.setattr(JobDatabase, "list_reclaimable_upload_job_ids", list_then_retry)

        removed = _run_retention_sweep(settings.database_path, filestore, (now - timedelta(days=7)).isoformat(), 50)

        assert removed == 0
        assert download.exists()

    def test_list_reclaimable_upload_job_ids_orders_oldest_first(self, db):
        """Stable ORDER BY makes the sweep deterministic; assert that
        the SQL contract returns oldest-first regardless of insert order."""
        from datetime import UTC, datetime, timedelta

        from whisper_ui.core.models import Job

        now = datetime.now(UTC)
        # Insert in non-chronological order to detect any reliance on rowid.
        ts_newer = (now - timedelta(days=10)).isoformat()
        ts_older = (now - timedelta(days=40)).isoformat()
        newer = Job(filename="newer.mp3", status=JobStatus.COMPLETED, language="zh")
        older = Job(filename="older.mp3", status=JobStatus.COMPLETED, language="zh")
        db.insert_job(newer)
        db.insert_job(older)
        db._conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (ts_newer, newer.id))
        db._conn.execute("UPDATE jobs SET updated_at = ? WHERE id = ?", (ts_older, older.id))
        db._conn.commit()

        threshold_iso = (now - timedelta(days=1)).isoformat()
        ids = db.list_reclaimable_upload_job_ids(threshold_iso)
        assert ids == [older.id, newer.id]


class TestContentDispositionHelper:
    def test_ascii_filename(self):
        result = make_content_disposition("report.pdf")
        assert result == "attachment; filename=\"report.pdf\"; filename*=UTF-8''report.pdf"

    def test_non_ascii_filename(self):
        result = make_content_disposition("\u6e2c\u8a66.srt")
        assert "filename*=UTF-8''" in result
        assert "%E6%B8%AC%E8%A9%A6" in result

    def test_ascii_fallback_replaces_non_ascii_and_quotes(self):
        # The plain filename= form must stay a valid quoted-string: no raw
        # Unicode, no embedded quotes or backslashes.
        result = make_content_disposition('\u6e2c\u8a66"a\\b.srt')
        assert 'filename="___a_b.srt"' in result

    def test_plain_filename_form_present_for_client_regex(self):
        # The bulk export client parses filename="..." from this header; the
        # filename* form alone would never match.
        result = make_content_disposition("selection_srt.zip")
        assert 'filename="selection_srt.zip"' in result

    def test_inline_disposition(self):
        result = make_content_disposition("file.txt", disposition="inline")
        assert result.startswith("inline;")


class TestFormatTime:
    def test_under_one_hour(self):
        assert _format_time(125) == "02:05"

    def test_exactly_one_hour(self):
        assert _format_time(3600) == "01:00:00"

    def test_over_one_hour(self):
        assert _format_time(3661) == "01:01:01"

    def test_zero(self):
        assert _format_time(0) == "00:00"

    def test_large_duration(self):
        assert _format_time(36000) == "10:00:00"


class TestFormatRelativeTime:
    def test_invalid_input(self):
        assert _format_relative_time("not-a-date") == "not-a-date"

    def test_recent_shows_just_now(self):
        from datetime import UTC, datetime

        now = datetime.now(UTC).isoformat()
        result = _format_relative_time(now)
        assert result == "剛剛"


class TestFormatSizeHelper:
    def test_gigabytes_have_one_decimal(self):
        from whisper_ui.web.routes.upload import format_size

        assert format_size(2 * 1024**3) == "2.0 GB"

    def test_megabytes_are_whole(self):
        from whisper_ui.web.routes.upload import format_size

        assert format_size(500 * 1024**2) == "500 MB"

    def test_sub_megabyte_shows_kilobytes_not_zero_mb(self):
        from whisper_ui.web.routes.upload import format_size

        assert format_size(512 * 1024) == "512 KB"
