from __future__ import annotations

import json
import logging
import shutil
import uuid
from pathlib import Path

from whisper_ui.core.models import TranscriptResult

logger = logging.getLogger(__name__)

# Under the upload root; job ids are UUIDs, so no job directory has this name.
_DETACHED_DIR = ".reclaim"

# Under a URL job's upload directory, followed by the attempt's number.
_DOWNLOAD_DIR_PREFIX = "download-"


class FileStore:
    def __init__(self, upload_dir: Path, output_dir: Path) -> None:
        self._upload_dir = upload_dir
        self._output_dir = output_dir
        self._upload_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def prepare_upload_dir(self, job_id: str) -> Path:
        """Create (if needed) and return the upload directory for *job_id*."""
        job_dir = self._upload_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        return job_dir

    def prepare_download_dir(self, job_id: str, attempt: int) -> Path:
        """Create (if needed) and return the directory *attempt* downloads into.

        An earlier attempt that is still running keeps writing to its own, so
        it cannot replace the files of this one.
        """
        download_dir = self.prepare_upload_dir(job_id) / f"{_DOWNLOAD_DIR_PREFIX}{attempt}"
        download_dir.mkdir(exist_ok=True)
        return download_dir

    def delete_downloads(self, job_id: str) -> None:
        """Delete what every attempt so far has downloaded.

        Raises OSError when a file cannot be deleted: the viewer could take it
        for the next attempt's.
        """
        job_dir = self._upload_dir / job_id
        for media in self._media_in(job_dir):
            media.unlink(missing_ok=True)
        for _, download_dir in self._download_dirs(job_dir):
            shutil.rmtree(download_dir)

    @staticmethod
    def _download_dirs(job_dir: Path) -> list[tuple[int, Path]]:
        """Return each attempt's number and download directory, latest first."""
        # An uploaded file can have such a name too, but not a directory.
        dirs = [d for d in job_dir.glob(f"{_DOWNLOAD_DIR_PREFIX}*") if d.is_dir()]
        return sorted(((int(d.name.removeprefix(_DOWNLOAD_DIR_PREFIX)), d) for d in dirs), reverse=True)

    @staticmethod
    def _media_in(directory: Path) -> list[Path]:
        # audio.* is what downloads were called before they kept the video.
        # glob also matches directories; only a regular file is media.
        return [m for pattern in ("video.*", "audio.*") for m in directory.glob(pattern) if m.is_file()]

    def prepare_upload_path(self, job_id: str, filename: str) -> Path:
        """Create the upload directory for *job_id* and return the destination path."""
        return self.prepare_upload_dir(job_id) / Path(filename).name

    def discard_upload_dir(self, job_id: str) -> None:
        """Remove the upload directory of a job that never got a database row.

        The retention sweep finds directories through the rows, so it would
        never reclaim this one. A failure is only logged: the caller is already
        handling the error that stopped the job.
        """
        try:
            shutil.rmtree(self._upload_dir / job_id)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("filestore could not discard upload dir of job_id=%s: %s", job_id, exc.__class__.__name__)

    def copy_source_for_new_job(self, src_job_id: str, src_filename: str, new_job_id: str) -> Path:
        """Copy ``src_job_id``'s uploaded audio into ``new_job_id``'s upload dir.

        Returns the destination path so the caller can set the new job's
        ``filepath`` without re-deriving it. Copies (rather than references)
        the file so each transcript version owns an independent upload dir;
        the strict all-or-nothing :meth:`delete_job_files` contract and the
        retention sweep then need no reference-counting.

        A copy that fails leaves nothing behind.

        Raises ``FileNotFoundError`` when the source file is absent — e.g. the
        retention sweep already reclaimed it — so the caller can surface a
        clear "please re-upload" error instead of enqueuing a doomed job.
        """
        src_path = self.get_upload_path(src_job_id, src_filename)
        if not src_path.is_file():
            raise FileNotFoundError(f"source audio for job {src_job_id} not found at {src_path}")
        dest = self.prepare_upload_path(new_job_id, src_path.name)
        try:
            shutil.copy2(src_path, dest)
        except OSError:
            self.discard_upload_dir(new_job_id)
            raise
        return dest

    def save_result(self, job_id: str, result: TranscriptResult) -> Path:
        job_dir = self._output_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        dest = job_dir / "result.json"
        # Write to a temp file then atomically rename: a crash / disk-full /
        # kill mid-write must never leave a half-written result.json that every
        # later read would choke on (see load_result for the read-side guard).
        tmp = job_dir / "result.json.tmp"
        tmp.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(dest)
        return dest

    def load_result(self, job_id: str) -> TranscriptResult | None:
        path = self._output_dir / job_id / "result.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                # Valid JSON but the wrong top-level shape (e.g. a bare list or
                # string) would make from_dict raise AttributeError on
                # data.get(...); degrade to "no result" instead of 500-ing.
                logger.warning("result.json for job_id=%s is not a JSON object; treating as missing", job_id)
                return None
            return TranscriptResult.from_dict(data)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, TypeError, ValueError, OSError):
            # A corrupt/truncated result.json (legacy non-atomic write that was
            # interrupted, or an out-of-band edit) must degrade to the "no
            # result" path that the viewer/export routes already handle, not
            # raise and turn every interaction with the job into a 500.
            logger.warning("failed to load result.json for job_id=%s; treating as missing", job_id, exc_info=True)
            return None

    def get_upload_path(self, job_id: str, filename: str) -> Path:
        return self._upload_dir / job_id / Path(filename).name

    def get_source_media_path(self, job_id: str) -> Path | None:
        """Return the media file a URL job downloaded, or None if not found.

        A job from before each attempt had its own directory keeps its media
        directly in the upload directory.
        """
        job_dir = self._upload_dir / job_id
        for directory in (*(d for _, d in self._download_dirs(job_dir)), job_dir):
            media = self._media_in(directory)
            if media:
                return media[0]
        return None

    def get_any_media_path(self, job_id: str, filepath: str | None = None) -> Path | None:
        """Return the playable media file for any job type, or None.

        Checks the URL-download naming convention (video.*/audio.*) first,
        then falls back to the direct-upload ``filepath``.
        """
        path = self.get_source_media_path(job_id)
        if path is not None:
            return path
        if filepath:
            p = Path(filepath).resolve()
            if p.is_file() and self._upload_dir.resolve() in p.parents:
                return p
        return None

    def delete_job_files(self, job_id: str) -> None:
        """Remove both upload and output dirs for ``job_id``; raise on any failure.

        Raising on failure lets the caller decide how to handle a partial
        reclaim. The manual delete routes (``DELETE /jobs/{id}``,
        ``DELETE /jobs/batch/{id}``) call this **after** an atomic, terminal-
        gated row delete (row-first ordering, to close the delete/retry TOCTOU),
        so a filesystem error here leaves orphaned files that the route logs for
        manual/retention cleanup rather than a dangling DB row. Best-effort
        cleanup that never raises (which suits the retention sweep) belongs in
        :meth:`detach_upload_dir` and :meth:`purge_detached_uploads`, not here.
        """
        removed: list[str] = []
        for base, label in ((self._upload_dir, "upload"), (self._output_dir, "output")):
            job_dir = base / job_id
            if not job_dir.exists():
                continue
            shutil.rmtree(job_dir)
            removed.append(label)
        if removed:
            logger.info(
                "filestore deleted job dirs for job_id=%s (%s)",
                job_id,
                "+".join(removed),
            )

    def detach_upload_dir(self, job_id: str) -> Path | None:
        """Move the upload directory for ``job_id`` aside; return where it went.

        Returns None when there is no directory or it cannot be moved. The
        retention sweep calls this under the database write lock, so it only
        renames, which is atomic and fast; :meth:`purge_detached_uploads`
        does the slow delete afterwards. The transcript and the DB row stay,
        so the viewer keeps working.
        """
        job_dir = self._upload_dir / job_id
        if not job_dir.is_dir():
            return None
        target = self._upload_dir / _DETACHED_DIR / f"{job_id}.{uuid.uuid4().hex}"
        try:
            target.parent.mkdir(exist_ok=True)
            job_dir.rename(target)
        except OSError as exc:
            logger.warning("filestore upload-dir detach failed for job_id=%s: %s", job_id, exc.__class__.__name__)
            return None
        logger.debug("filestore detached upload dir for job_id=%s", job_id)
        return target

    def purge_detached_uploads(self) -> int:
        """Delete every directory :meth:`detach_upload_dir` moved aside; return how many.

        Also clears what an interrupted sweep left behind. A directory that
        cannot be deleted is logged and retried on the next sweep.
        """
        detached = self._upload_dir / _DETACHED_DIR
        if not detached.is_dir():
            return 0
        purged = 0
        for entry in detached.iterdir():
            try:
                shutil.rmtree(entry)
            except OSError as exc:
                logger.warning("filestore purge of %s failed: %s", entry.name, exc.__class__.__name__)
                continue
            purged += 1
        return purged
