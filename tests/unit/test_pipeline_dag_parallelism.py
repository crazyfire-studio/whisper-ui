"""End-to-end DAG execution tests that drive the dispatcher through real
``rq.SimpleWorker`` burst runs backed by fakeredis.

These tests exercise the full chain from ``enqueue_pipeline`` → RQ worker
loop → stage task body → ``finalize_success`` / ``finalize_failure``. The
real pipeline stages are monkey-patched with lightweight recorders so the
tests run in a few milliseconds while still touching every seam the DAG
refactor introduced (context store round-trip, fan-in, progress reporter,
failure cancellation).
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import fakeredis
import pytest
from rq import SimpleWorker
from rq.job import Job as RQJob
from rq.job import JobStatus as RQJobStatus

from tests.helpers.dag_harness import fake_runtime_factory as _fake_runtime_factory
from tests.helpers.dag_harness import install_runtime as _install_runtime
from tests.helpers.dag_harness import stub_stages as _stub_stages
from whisper_ui.core.constants import (
    WORKER_QUEUE_CPU,
    WORKER_QUEUE_GPU,
    WORKER_QUEUE_IO,
    WORKER_QUEUE_LLM,
)
from whisper_ui.core.models import Job, JobStatus
from whisper_ui.worker import pipeline_dispatcher
from whisper_ui.worker.context_store import PipelineContextStore
from whisper_ui.worker.pipeline_callbacks import cancel_remaining_subjobs
from whisper_ui.worker.pipeline_dispatcher import enqueue_pipeline


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis()


@pytest.fixture
def fake_settings() -> MagicMock:
    settings = MagicMock()
    settings.batch_size = 16
    settings.ollama_base_url = ""
    settings.job_timeout_default = 3600
    settings.job_timeout_floor = 300
    settings.job_timeout_max = 14_400
    settings.job_timeout_audio_multiplier = 2.0
    settings.compute_type = "int8"
    settings.device = "cpu"
    settings.youtube_max_duration = 3600
    settings.diarize_heartbeat_interval = 30
    settings.hf_token = "fake-token-not-real"
    settings.redis_processing_expiry = 7200
    return settings


def _drain_queues(fake_redis) -> list[str]:
    """Run a burst SimpleWorker across every queue until all jobs settle.

    Returns the collected log of finished sub-job ids in execution order.
    The worker loop keeps cycling until no jobs are picked up anywhere — RQ
    dependency resolution promotes deferred jobs to their target queue only
    after their dependencies complete, so a single burst pass is not enough
    when the DAG has chained stages.
    """
    finished: list[str] = []
    queues_by_name = {
        name: __import__("rq").Queue(name=name, connection=fake_redis)
        for name in (WORKER_QUEUE_IO, WORKER_QUEUE_GPU, WORKER_QUEUE_CPU, WORKER_QUEUE_LLM)
    }

    for _ in range(50):  # hard cap to guarantee test termination
        progressed = False
        for queue in queues_by_name.values():
            if queue.count == 0:
                continue
            worker = SimpleWorker([queue], connection=fake_redis)
            worker.work(burst=True, with_scheduler=False)
            progressed = True
        if not progressed:
            break
        finished.append("cycle")
    return finished


def test_full_dag_runs_through_simple_worker_and_marks_job_completed(monkeypatch, fake_redis, fake_settings, tmp_path):
    """Happy-path integration: enqueue a file-upload job, drive the workers
    through every queue, and verify finalize_success fired and the Job row
    reached COMPLETED with a result path.
    """
    db = MagicMock()
    db.get_job = MagicMock()

    job = Job(
        id="job-dag",
        filename="meeting.mp3",
        filepath=str(tmp_path / "meeting.mp3"),
        status=JobStatus.QUEUED,
        duration=60.0,
        enable_diarization=True,
    )
    db.get_job.return_value = job

    filestore = MagicMock()
    filestore.prepare_upload_path.return_value = tmp_path / "subdir" / "meeting.mp3"
    filestore.save_result.return_value = tmp_path / "result.json"

    timeline: list = []

    with (
        _stub_stages(monkeypatch, timeline),
        _fake_runtime_factory(fake_redis, fake_settings, db, filestore) as (_, builder),
    ):
        _install_runtime(monkeypatch, builder)

        enqueue_pipeline(job, redis=fake_redis, settings=fake_settings, filestore=filestore)

        _drain_queues(fake_redis)

    # Every stage should have fired exactly once.
    stage_names = [name for name, _ts in timeline]
    assert stage_names.count("preprocess") == 1
    assert stage_names.count("transcribe") == 1
    assert stage_names.count("align") == 1
    assert stage_names.count("diarize") == 1
    assert stage_names.count("assign_speakers") == 1
    assert stage_names.count("postprocess") == 1

    # transcribe and align must be back-to-back (same run_transcribe_align task).
    transcribe_ts = next(t for n, t in timeline if n == "transcribe")
    align_ts = next(t for n, t in timeline if n == "align")
    assert align_ts >= transcribe_ts

    # assign_speakers must fan in after both transcribe_align and diarize.
    diarize_ts = next(t for n, t in timeline if n == "diarize")
    assign_ts = next(t for n, t in timeline if n == "assign_speakers")
    assert assign_ts >= align_ts
    assert assign_ts >= diarize_ts

    # finalize_success should have marked the job COMPLETED.
    assert job.status == JobStatus.COMPLETED
    assert job.result_path == str(tmp_path / "result.json")

    # The context store should be wiped by the finaliser.
    assert PipelineContextStore(fake_redis, job.id).load() == {}


def test_stage_failure_cancels_downstream_and_marks_job_failed(monkeypatch, fake_redis, fake_settings, tmp_path):
    """When a mid-chain stage raises, every dependent sub-job that has not
    yet started must be cancelled and the parent Job must flip to FAILED.
    This is the behaviour the dispatcher promises via finalize_failure;
    losing it would leave zombie sub-jobs deferred forever.
    """
    db = MagicMock()
    job = Job(
        id="job-failing",
        filename="m.mp3",
        filepath=str(tmp_path / "m.mp3"),
        status=JobStatus.QUEUED,
        duration=60.0,
        enable_diarization=True,
    )
    db.get_job.return_value = job

    filestore = MagicMock()
    filestore.prepare_upload_path.return_value = tmp_path / "subdir" / "m.mp3"

    class _ExplodingTranscribe:
        name = "transcribe"

        def execute(self, context, on_progress=None):
            raise RuntimeError("gpu kaboom")

        def cleanup(self):
            pass

    timeline: list = []
    with (
        _stub_stages(monkeypatch, timeline),
        _fake_runtime_factory(fake_redis, fake_settings, db, filestore) as (_, builder),
    ):
        _install_runtime(monkeypatch, builder)
        monkeypatch.setattr(
            "whisper_ui.worker.stage_tasks.TranscribeStage",
            lambda *a, **kw: _ExplodingTranscribe(),
        )

        enqueue_pipeline(job, redis=fake_redis, settings=fake_settings, filestore=filestore)
        # finalize_failure clears this generation's sub-job set and bumps the
        # generation, so record the ids before the workers run.
        gen = pipeline_dispatcher._current_generation(fake_redis, job.id)
        sub_ids = pipeline_dispatcher._load_subjob_ids(fake_redis, job.id, gen)
        _drain_queues(fake_redis)

    assert job.status == JobStatus.FAILED
    assert job.error is not None
    # The user-facing error is the sanitised generic message; the raw exception
    # detail ("kaboom") is logged server-side, never stored on the job.
    from whisper_ui.ui import labels as ui_labels

    assert job.error == ui_labels.JOBS_STAGE_FAILED_GENERIC
    assert "kaboom" not in job.error

    # The failing stage is FAILED, every stage after it was cancelled before it
    # ran, and nothing is left waiting in a queue or a registry.
    statuses = {}
    for sub_id in sub_ids:
        sub = RQJob.fetch(sub_id, connection=fake_redis)
        statuses[sub.meta["stage"]] = sub.get_status(refresh=True)
    assert statuses["run_transcribe_align"] == RQJobStatus.FAILED
    assert statuses["run_assign_speakers"] == RQJobStatus.CANCELED
    assert statuses["run_postprocess"] == RQJobStatus.CANCELED
    pending = {
        RQJobStatus.QUEUED,
        RQJobStatus.DEFERRED,
        RQJobStatus.READY_TO_ENQUEUE,
        RQJobStatus.SCHEDULED,
        RQJobStatus.STARTED,
    }
    assert not {stage for stage, status in statuses.items() if status in pending}, statuses


def test_retry_progress_starts_fresh_after_stale_writer(fake_redis):
    """End-to-end regression for PR #39 Round 2 R2-2. Reproduces the
    exact sequence from the reviewer's reproducer: attempt 1 writes
    0.85 → retry route deletes the progress key → stale attempt-1
    late writer re-seeds 0.85 → attempt 2 wants to start from 0.05.

    Before the fix the Lua max-write rejected 0.05 as "less than
    0.85" and the UI saw attempt 2 stuck at 85% under attempt 2's
    message — directly undermining the retry isolation the PR
    promises. With the generation-aware reset branch, attempt 2's
    higher caller_gen triggers the reset path and the hash is
    rewritten cleanly from 0.05.
    """
    from whisper_ui.worker.progress import RedisProgressReporter

    # Attempt 1 — a stage reporter writes 0.85.
    attempt1_reporter = RedisProgressReporter(fake_redis, "job-retry-progress", generation=1)
    attempt1_reporter.report(0.85, "attempt1 diarize")

    stored = {
        k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
        for k, v in fake_redis.hgetall("job:job-retry-progress").items()
    }
    assert stored["progress"] == "0.85"

    # User clicks retry — web/routes/jobs.py deletes the progress key.
    fake_redis.delete("job:job-retry-progress")

    # Stale attempt-1 late writer re-seeds 0.85 via its still-live
    # reporter before it observes the stop. Without the generation
    # stamp on the hash this would still be indistinguishable from a
    # fresh reset, but here it re-writes with generation=1.
    attempt1_reporter.report(0.85, "attempt1 stale late")

    stored = {
        k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
        for k, v in fake_redis.hgetall("job:job-retry-progress").items()
    }
    assert stored["progress"] == "0.85"
    assert stored["generation"] == "1"

    # Attempt 2's first stage reports under the new generation.
    attempt2_reporter = RedisProgressReporter(fake_redis, "job-retry-progress", generation=2)
    attempt2_reporter.report(0.05, "attempt2 preprocess starting")

    stored = {
        k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
        for k, v in fake_redis.hgetall("job:job-retry-progress").items()
    }
    # The stale 0.85 high-water mark must NOT pin the fresh attempt.
    assert stored["progress"] == "0.05", f"attempt 2's 0.05 was rejected by the stale 0.85 max-write; stored={stored}"
    assert stored["message"] == "attempt2 preprocess starting"
    assert stored["generation"] == "2"


def test_stale_throttled_progress_does_not_corrupt_completed_job_row(fake_redis, tmp_path):
    """End-to-end regression for PR #39 Round 3 R3-1.

    Walks the exact scenario the reviewer reproducer flagged:

    1. Seed a SQLite Job row in terminal COMPLETED state with a
       persisted result_path — this is the "new attempt" that has
       already finished successfully.
    2. Seed a matching Redis progress hash under generation=2 so the
       reporter's Lua script knows which attempt owns the key.
    3. Capture a stale Job snapshot from DB and mutate it to match
       what attempt 1 saw before the retry — as the stale stage task
       would have (status=PROCESSING, progress=0.80, no result_path).
    4. Build a throttled reporter against that stale snapshot with a
       gen=1 RedisProgressReporter, and call it with a progress update.
    5. Assert both Redis and SQLite are untouched: the Redis hash still
       reflects attempt 2, and the Job row still shows COMPLETED with
       its real result_path — the stale throttler must not have
       overwritten anything.

    Before this commit, step 4 wrote attempt 1's snapshot back to
    SQLite via the full-column db.update_job path, flipping the Job
    row to processing and nulling result_path. The bool return from
    ``RedisProgressReporter.report()`` now lets the throttler skip the
    DB mirror when the Lua script rejects the stale write.
    """
    from whisper_ui.core.models import Job, JobStatus
    from whisper_ui.storage.database import JobDatabase
    from whisper_ui.worker.progress import RedisProgressReporter
    from whisper_ui.worker.runtime import make_throttled_progress_reporter

    db_path = tmp_path / "round3.db"
    db = JobDatabase(db_path)
    try:
        job_id = "job-round3-e2e"
        completed = Job(
            id=job_id,
            filename="m.mp3",
            filepath=str(tmp_path / "m.mp3"),
            status=JobStatus.COMPLETED,
            progress=1.0,
            progress_message="Pipeline complete",
            result_path="/tmp/attempt2-result.json",
            duration=42.0,
        )
        db.insert_job(completed)

        # Attempt 2 is actively reporting under generation=2 so the
        # hash carries a stored_gen that will cause Lua to reject
        # anything older.
        RedisProgressReporter(fake_redis, job_id, generation=2).report(0.40, "attempt2 running")

        # Stale stage captures an old snapshot. The stage holds this by
        # reference — it is not re-fetched across throttler invocations.
        stale_snapshot = db.get_job(job_id)
        stale_snapshot.status = JobStatus.PROCESSING
        stale_snapshot.progress = 0.80
        stale_snapshot.progress_message = "attempt1 old state"
        stale_snapshot.result_path = None

        stale_reporter = RedisProgressReporter(fake_redis, job_id, generation=1)
        stale_throttled = make_throttled_progress_reporter(stale_reporter, db, stale_snapshot)

        # Fire the late heartbeat that used to corrupt the DB.
        stale_throttled(0.85, "attempt1 stale heartbeat")

        # SQLite side: the Job row must still reflect attempt 2's
        # COMPLETED state, not the stale snapshot.
        reloaded = db.get_job(job_id)
        assert reloaded.status == JobStatus.COMPLETED
        assert reloaded.progress == pytest.approx(1.0)
        assert reloaded.progress_message == "Pipeline complete"
        assert reloaded.result_path == "/tmp/attempt2-result.json"
        assert reloaded.duration == pytest.approx(42.0)

        # Redis side: unchanged, still showing attempt 2.
        stored = {
            k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v
            for k, v in fake_redis.hgetall(f"job:{job_id}").items()
        }
        assert stored["generation"] == "2"
        assert stored["message"] == "attempt2 running"
        assert float(stored["progress"]) == 0.40
    finally:
        db.close()


def test_retry_isolates_new_attempt_from_stale_sibling_writes(monkeypatch, fake_redis, fake_settings, tmp_path):
    """End-to-end retry isolation (PR #39 R3 Layer 2). Simulates a stale
    diarize that is still running after transcribe_align failed and a
    retry has been enqueued; the stale stage's final write must be
    rejected because the generation counter has moved on.

    Walks through the exact scenario:
    1. First enqueue bumps generation to 1 and seeds fresh context.
    2. A stage task under generation=1 captures its generation but has
       not yet written its output (simulated by not calling _persist_outputs).
    3. The user retries the job: enqueue_pipeline runs again, bumps
       generation to 2, re-seeds the context with fresh initial values.
    4. The gen=1 stage finally tries to write its output. The gated
       write returns False and the new attempt's context is untouched.
    """
    from whisper_ui.worker.context_store import PipelineContextStore
    from whisper_ui.worker.pipeline_dispatcher import enqueue_pipeline as real_enqueue

    job = Job(
        id="job-retry-iso",
        filename="m.mp3",
        filepath=str(tmp_path / "m.mp3"),
        status=JobStatus.QUEUED,
        enable_diarization=True,
    )
    filestore = MagicMock()
    filestore.prepare_upload_path.return_value = tmp_path / "subdir" / "m.mp3"

    # Attempt 1 — dispatcher bumps generation to 1, seeds context.
    real_enqueue(job, redis=fake_redis, settings=fake_settings, filestore=filestore)
    store_v1 = PipelineContextStore(fake_redis, job.id)
    assert store_v1.get_generation() == 1

    # Stale diarize reads its generation (1) at the moment of execution —
    # before the user retries. It has produced its result but has not yet
    # called update_if_generation_matches (e.g. because it is still deep
    # inside a pyannote C++ call while the retry enqueues a new attempt).
    stale_generation = 1
    stale_output = {"diarize_result": ["STALE_FROM_ATTEMPT_1"]}

    # Attempt 2 — user retries, dispatcher bumps generation to 2 and
    # re-initializes the context with fresh seed keys (no diarize_result).
    real_enqueue(job, redis=fake_redis, settings=fake_settings, filestore=filestore)
    store_v2 = PipelineContextStore(fake_redis, job.id)
    assert store_v2.get_generation() == 2
    assert "diarize_result" not in store_v2.load()

    # The stale stage finally flushes its output. Because its cached
    # generation no longer matches the current one, the write must be
    # dropped and the new attempt's context must stay clean.
    committed = store_v2.update_if_generation_matches(stale_output, stale_generation)

    assert committed is False
    assert "diarize_result" not in store_v2.load(), "stale diarize output from attempt 1 leaked into attempt 2 context"


def test_parallel_branch_progress_never_regresses_in_redis(monkeypatch, fake_redis, fake_settings, tmp_path):
    """End-to-end monotonicity check for the DAG path. Two real
    ``RedisProgressReporter`` instances (one per parallel branch) pound
    the same parent job_id from different threads with interleaved
    progress values; the final stored progress must equal the highest
    value any branch ever reported, and the full write history — read
    back via ``RedisProgressReporter.get_progress_batch`` after each call —
    must never show a regression.

    This is the PR #39 review fix for R2 (Gemini + user): the previous
    version of this test was named "never_regresses" but its assertion
    only checked ``0.0 <= v <= 1.0``, which passed even while the bar
    was visibly jumping backwards under parallel worker writes.
    """
    from whisper_ui.worker.progress import RedisProgressReporter

    parent_id = "job-parallel-mono"
    transcribe_reporter = RedisProgressReporter(fake_redis, parent_id)
    diarize_reporter = RedisProgressReporter(fake_redis, parent_id)

    # Interleave writes so the server-side Lua max is the only thing
    # keeping progress monotonic. If it were a plain HSET the "0.20"
    # write from transcribe would clobber the "0.72" diarize write.
    writes = [
        (transcribe_reporter, 0.10, "transcribe starting"),
        (diarize_reporter, 0.72, "diarize running"),
        (transcribe_reporter, 0.20, "transcribe chunk 2"),
        (transcribe_reporter, 0.55, "transcribe chunk 3"),
        (diarize_reporter, 0.85, "diarize running"),
        (transcribe_reporter, 0.60, "align starting"),
    ]

    history: list[float] = []
    for reporter, progress, message in writes:
        reporter.report(progress, message)
        after = RedisProgressReporter.get_progress_batch(fake_redis, [parent_id])[parent_id]
        history.append(float(after["progress"]))

    # Core invariant: every consecutive pair is non-decreasing.
    for i in range(1, len(history)):
        assert history[i] >= history[i - 1], (
            f"progress regressed between step {i - 1} ({history[i - 1]}) and step {i} ({history[i]}); "
            f"full history: {history}"
        )

    # And the final value is the max of all writes, which is diarize's 0.85.
    assert history[-1] == 0.85

    # Message must reflect the latest write even when progress did not
    # advance (the 0.20 transcribe write that was rejected still updated
    # its message). This is what lets the UI show the current stage name.
    final = RedisProgressReporter.get_progress_batch(fake_redis, [parent_id])[parent_id]
    assert final["message"] == "align starting"


def test_parallel_reporters_from_threads_never_regress(fake_redis):
    """Same invariant as above but driven from real threads writing
    concurrently. Catches races the sequential-interleave test cannot
    see — if the Lua EVAL were somehow non-atomic, the thread version
    would surface it as a regression under load.
    """
    from whisper_ui.worker.progress import RedisProgressReporter

    parent_id = "job-parallel-mono-threaded"
    n_writes = 200

    def writer(start: float, step: float, label: str) -> None:
        reporter = RedisProgressReporter(fake_redis, parent_id)
        for i in range(n_writes):
            reporter.report(start + i * step, f"{label}-{i}")

    threads = [
        threading.Thread(target=writer, args=(0.00, 0.003, "transcribe")),
        threading.Thread(target=writer, args=(0.20, 0.003, "diarize")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    final = RedisProgressReporter.get_progress_batch(fake_redis, [parent_id])[parent_id]
    final_progress = float(final["progress"])
    # The highest value any writer produced is 0.20 + 199 * 0.003 ≈ 0.797
    expected_max = max(0.00 + (n_writes - 1) * 0.003, 0.20 + (n_writes - 1) * 0.003)
    assert final_progress == pytest.approx(expected_max, abs=1e-6)


def test_every_sub_job_expires_from_the_failed_registry_within_a_week(fake_redis, fake_settings, tmp_path):
    # RQ keeps failed jobs for a year by default, in a Redis with noeviction.
    from whisper_ui.core.constants import RQ_FAILURE_TTL_SECONDS

    job = Job(id="job-ttl", filename="m.mp3", filepath=str(tmp_path / "m.mp3"), status=JobStatus.QUEUED)
    enqueue_pipeline(job, redis=fake_redis, settings=fake_settings, filestore=MagicMock())

    gen = pipeline_dispatcher._current_generation(fake_redis, job.id)
    sub_ids = pipeline_dispatcher._load_subjob_ids(fake_redis, job.id, gen)
    assert sub_ids
    assert {RQJob.fetch(sub_id, connection=fake_redis).failure_ttl for sub_id in sub_ids} == {RQ_FAILURE_TTL_SECONDS}
    assert RQ_FAILURE_TTL_SECONDS == 7 * 24 * 3600


def test_a_cancelled_sub_job_expires_like_a_failed_one(fake_redis, fake_settings, tmp_path):
    from rq.registry import CanceledJobRegistry

    from whisper_ui.core.constants import RQ_FAILURE_TTL_SECONDS

    job = Job(id="job-cancel-ttl", filename="m.mp3", filepath=str(tmp_path / "m.mp3"), status=JobStatus.QUEUED)
    enqueue_pipeline(job, redis=fake_redis, settings=fake_settings, filestore=MagicMock())
    gen = pipeline_dispatcher._current_generation(fake_redis, job.id)
    sub_ids = pipeline_dispatcher._load_subjob_ids(fake_redis, job.id, gen)

    cancel_remaining_subjobs(fake_redis, sub_ids)

    subs = [RQJob.fetch(sub_id, connection=fake_redis) for sub_id in sub_ids]
    assert subs
    assert all(sub.is_canceled for sub in subs)
    assert all(0 < fake_redis.ttl(sub.key) <= RQ_FAILURE_TTL_SECONDS for sub in subs)
    assert not any(sub in CanceledJobRegistry(sub.origin, connection=fake_redis) for sub in subs)
