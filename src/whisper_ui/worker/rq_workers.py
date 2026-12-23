"""The RQ worker classes the containers run.

RQ calls a job's failure callback from the process that runs the job. When that
process is killed nobody calls it, and the transcription stays in progress until
the stale check gives up on it hours later. These classes end it at once.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import threading
from typing import TYPE_CHECKING

from rq import SimpleWorker, Worker, get_current_job
from rq.callbacks import execute_failure_callback
from rq.exceptions import AbandonedJobError

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# How long a stage may go on after the container is told to stop. Must stay
# below ``stop_grace_period`` in compose.yml, after which Docker kills the worker
# and the failure callback with it.
STOP_GRACE_SECONDS = 5


def _after_grace(action: Callable[[], None]) -> None:
    timer = threading.Timer(STOP_GRACE_SECONDS, action)
    timer.daemon = True
    timer.start()


class ForkingWorker(Worker):
    """Runs each job in a child process (io, cpu and llm stages)."""

    def handle_work_horse_killed(self, job, retpid, ret_val, rusage) -> None:
        super().handle_work_horse_killed(job, retpid, ret_val, rusage)
        try:
            execute_failure_callback(job, self.death_penalty_class, AbandonedJobError, AbandonedJobError(), None)
        except Exception:
            # RQ still has to record the job as failed after this returns.
            logger.exception("Failure callback of killed job %s raised", job.id)

    def handle_warm_shutdown_request(self) -> None:
        super().handle_warm_shutdown_request()
        _after_grace(self._terminate_running_horse)

    def _terminate_running_horse(self) -> None:
        # Read once, unlike kill_horse: the pid turns to 0 when the horse ends,
        # and 0 stands for this process.
        horse_pid = self.horse_pid
        if horse_pid:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(os.getpgid(horse_pid), signal.SIGTERM)

    def handle_execution_ended(self, job, queue, heartbeat_ttl) -> None:
        # Runs in the horse, before the callbacks. A callback that is cut short
        # may not be run again, so from here on the horse outlives the signal.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        super().handle_execution_ended(job, queue, heartbeat_ttl)


class GpuWorker(SimpleWorker):
    """Runs jobs in its own process, because a fork cannot use the GPU context."""

    def handle_warm_shutdown_request(self) -> None:
        super().handle_warm_shutdown_request()
        # RQ answers a second signal by raising SystemExit in the job, which then
        # fails like any other and runs its failure callback.
        _after_grace(lambda: os.kill(os.getpid(), signal.SIGTERM))

    def request_force_stop(self, signum, frame) -> None:
        # Only while the job's function runs, which is when RQ has a current
        # job. A callback that is cut short is not run again.
        if get_current_job():
            super().request_force_stop(signum, frame)
