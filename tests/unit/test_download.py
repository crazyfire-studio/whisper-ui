from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from whisper_ui.core import messages
from whisper_ui.core.constants import GDRIVE_SOCKET_TIMEOUT, YT_DLP_MAX_HEIGHT
from whisper_ui.core.exceptions import DownloadError
from whisper_ui.core.ytdlp_logging import YtDlpLogger
from whisper_ui.pipeline.download import _MAX_DOWNLOAD_ATTEMPTS, DownloadStage
from whisper_ui.storage.filestore import FileStore


class TestDownloadStageNoOp:
    def test_no_source_url_passes_through(self):
        stage = DownloadStage()
        context: dict[str, Any] = {"input_path": "/some/file.mp3"}
        result = stage.execute(context)
        assert result["input_path"] == "/some/file.mp3"

    def test_empty_source_url_passes_through(self):
        stage = DownloadStage()
        context: dict[str, Any] = {"source_url": "", "input_path": "/some/file.mp3"}
        result = stage.execute(context)
        assert result["input_path"] == "/some/file.mp3"


class TestDownloadStageWithMock:
    @pytest.fixture
    def download_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "downloads"
        d.mkdir()
        return d

    @pytest.fixture
    def context(self, download_dir: Path) -> dict[str, Any]:
        return {
            "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "download_dir": str(download_dir),
            "input_path": "",
        }

    def _make_mock_ydl(
        self,
        download_dir: Path,
        duration: int = 120,
        title: str = "Test Video",
        extra_info: dict[str, Any] | None = None,
    ):
        """Create a mock YoutubeDL that simulates a successful download."""
        mock_ydl_instance = MagicMock()

        def extract_info(url, download=True):
            info = {"duration": duration, "title": title, **(extra_info or {})}
            if download:
                # Simulate file creation
                (Path(download_dir) / "video.mp4").write_bytes(b"fake video")
            return info

        mock_ydl_instance.extract_info = extract_info
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        return mock_ydl_instance

    def test_successful_download(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.mp4")
        assert result["video_title"] == "Test Video"

    def test_progress_callback_called(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        progress_log: list[tuple[float, str]] = []

        def on_progress(p: float, msg: str) -> None:
            progress_log.append((p, msg))

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            stage.execute(context, on_progress=on_progress)

        assert len(progress_log) > 0
        assert progress_log[0][1] == "正在取得影片資訊..."

    def test_duration_exceeds_limit(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir, duration=50000)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage(max_duration=3600)
            with pytest.raises(DownloadError, match="exceeds the maximum"):
                stage.execute(context)

    def test_live_stream_rejected_before_download_pass(self, context, download_dir):
        # A live stream reports duration=None, which must not bypass the
        # duration cap as 0; the rejection has to happen on the metadata
        # probe, before any download pass starts.
        mock_ydl_instance = MagicMock()

        def extract_info(url, download=True):
            assert not download, "live stream must be rejected before the download pass"
            return {"duration": None, "title": "Live", "is_live": True, "live_status": "is_live"}

        mock_ydl_instance.extract_info = extract_info
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match=r"[Ll]ive"):
                stage.execute(context)

    def test_upcoming_stream_rejected(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir, extra_info={"live_status": "is_upcoming"})
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match=r"[Ll]ive"):
                stage.execute(context)

    def test_finished_live_vod_downloads_normally(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir, extra_info={"live_status": "was_live", "is_live": False})
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.mp4")

    def test_input_path_prefers_ytdlp_reported_filepath(self, context, download_dir):
        # When two media files coexist, the path yt-dlp reports wins over the
        # filesystem-order glob fallback.
        reported = download_dir / "video.webm"

        def write_files(url, download=True):
            if download:
                (download_dir / "video.mp4").write_bytes(b"other file")
                reported.write_bytes(b"reported file")
            return {
                "duration": 120,
                "title": "Test Video",
                "requested_downloads": [{"filepath": str(reported)}],
            }

        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info = write_files
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(reported)

    def test_stale_artifacts_cleared_before_download(self, context, download_dir):
        # A reaped attempt can leave partial files behind; they must not be
        # picked up as input_path by the retry.
        (download_dir / "video.mp4.part").write_bytes(b"stale partial")
        (download_dir / "video.f614.mp4").write_bytes(b"stale fragment")

        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.mp4")
        assert not (download_dir / "video.mp4.part").exists()
        assert not (download_dir / "video.f614.mp4").exists()

    def test_glob_fallback_skips_part_files_and_sorts(self, context, download_dir):
        # Without requested_downloads, the fallback must never resolve to a
        # .part file regardless of filesystem ordering.
        def write_files(url, download=True):
            if download:
                (download_dir / "video.mp4.part").write_bytes(b"partial")
                (download_dir / "video.mp4").write_bytes(b"final")
            return {"duration": 120, "title": "Test Video"}

        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info = write_files
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.mp4")

    def test_extract_info_returns_none(self, context, download_dir):
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.return_value = None
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)

        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="Failed to extract"):
                stage.execute(context)

    def test_network_error_raises_download_error(self, context, download_dir):
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.side_effect = Exception("Network unreachable")
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)

        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="Failed to download"):
                stage.execute(context)

    def test_youtube_error_with_marker_word_stays_generic(self, context, download_dir):
        # The restricted-marker classification must never run on the youtube
        # path: a youtube "Private video" error keeps the generic message.
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.side_effect = Exception("ERROR: Private video. Sign in to view.")
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError, match="Failed to download"),
        ):
            DownloadStage().execute(context)

    def test_restricts_yt_dlp_to_youtube_extractor(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        ydl_opts = mock_module.YoutubeDL.call_args.args[0]
        assert ydl_opts["allowed_extractors"] == ["youtube"]

    def test_every_selector_carries_the_height_ceiling(self, context, download_dir):
        # A ceiling on only the first selector lets a video with no capped
        # adaptive rendition fall through to full resolution, which is the
        # behaviour this cap exists to stop. The last resort relaxes the
        # filter for *unknown* heights only, not for known ones.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        selectors = mock_module.YoutubeDL.call_args.args[0]["format"].split("/")
        assert all(f"height<={YT_DLP_MAX_HEIGHT}" in s for s in selectors[:-1])
        assert selectors[-1] == f"best[height<=?{YT_DLP_MAX_HEIGHT}]"

    def test_format_sort_prefers_h264_over_the_yt_dlp_default(self, context, download_dir):
        # yt-dlp's default sort ranks AV1 first and YouTube serves AV1 inside
        # mp4, so without this the viewer's <video> element gets a codec many
        # devices cannot decode in hardware.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        assert mock_module.YoutubeDL.call_args.args[0]["format_sort"][0] == "vcodec:h264"

    def test_codec_preference_does_not_become_a_filter(self, context, download_dir):
        # A [vcodec^=avc1] filter would reject AV1-only videos outright. The
        # preference has to live in format_sort so those still download.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        assert "vcodec" not in mock_module.YoutubeDL.call_args.args[0]["format"]

    def test_download_larger_than_the_cap_is_rejected_before_any_bytes(self, context, download_dir):
        # The probe already knows the size, so an oversized source must fail
        # without downloading anything.
        mock_ydl = self._make_mock_ydl(download_dir, extra_info={"filesize": 2_000})
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError, match="larger than the maximum allowed"),
        ):
            DownloadStage(max_download_size=1_000).execute(context)

        assert not list(download_dir.glob("video.*"))

    def test_merge_halves_are_summed_against_the_cap(self, context, download_dir):
        # Neither half exceeds the cap on its own; together they do.
        mock_ydl = self._make_mock_ydl(
            download_dir,
            extra_info={"requested_formats": [{"filesize": 600}, {"filesize": 600}]},
        )
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError, match="larger than the maximum allowed"),
        ):
            DownloadStage(max_download_size=1_000).execute(context)

    def test_download_within_the_cap_proceeds(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir, extra_info={"filesize": 500})
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            result = DownloadStage(max_download_size=1_000).execute(context)

        assert result["input_path"].endswith("video.mp4")

    def test_unknown_size_is_not_treated_as_oversized(self, context, download_dir):
        # A probe with no size fields must not be rejected: that is the common
        # case, and failing closed here would block most downloads.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            result = DownloadStage(max_download_size=1_000).execute(context)

        assert result["input_path"].endswith("video.mp4")

    def test_cap_of_zero_disables_the_check(self, context, download_dir):
        mock_ydl = self._make_mock_ydl(download_dir, extra_info={"filesize": 10**12})
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            result = DownloadStage(max_download_size=0).execute(context)

        assert result["input_path"].endswith("video.mp4")

    def test_progress_hook_aborts_a_source_that_under_reports_its_size(self, context, download_dir):
        # The pre-download check cannot catch a source that declares nothing
        # (or lies), so the running byte total has to stop it mid-stream.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        stage = DownloadStage(max_download_size=1_000)
        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage.execute(context)
        hook = mock_module.YoutubeDL.call_args.args[0]["progress_hooks"][0]

        with pytest.raises(DownloadError, match="larger than the maximum allowed"):
            hook({"status": "downloading", "downloaded_bytes": 1_001})

    def test_progress_hook_sums_bytes_across_merged_files(self, context, download_dir):
        # downloaded_bytes restarts at zero for the audio half, so only a
        # running total spots a merge that is oversized overall.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        stage = DownloadStage(max_download_size=1_000)
        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage.execute(context)
        hook = mock_module.YoutubeDL.call_args.args[0]["progress_hooks"][0]

        hook({"status": "downloading", "downloaded_bytes": 600, "filename": "video.f137.mp4"})
        hook({"status": "finished", "total_bytes": 600, "filename": "video.f137.mp4"})
        with pytest.raises(DownloadError, match="larger than the maximum allowed"):
            hook({"status": "downloading", "downloaded_bytes": 600, "filename": "video.f140.m4a"})

    def test_a_retried_half_is_not_counted_twice(self, context, download_dir):
        # A retry re-reports the half that already succeeded: yt-dlp reuses
        # the complete file and still fires `finished` for it. A running
        # total would add those bytes again and reject an attempt that is
        # within the cap.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        stage = DownloadStage(max_download_size=1_000)
        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage.execute(context)
        hook = mock_module.YoutubeDL.call_args.args[0]["progress_hooks"][0]

        video = {"status": "finished", "total_bytes": 600, "filename": "video.f137.mp4"}
        hook(video)
        hook(video)  # second attempt re-reports the same file
        hook({"status": "finished", "total_bytes": 100, "filename": "video.f140.m4a"})

    def test_an_external_downloader_cannot_skip_the_cap(self, context, download_dir):
        # yt-dlp's ExternalFD emits a single `finished` event and no
        # `downloading` events at all, so a cap checked only while
        # downloading is never consulted for it.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        stage = DownloadStage(max_download_size=1_000)
        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            stage.execute(context)
        hook = mock_module.YoutubeDL.call_args.args[0]["progress_hooks"][0]

        with pytest.raises(DownloadError, match="larger than the maximum allowed"):
            hook({"status": "finished", "total_bytes": 2_000, "filename": "video.mp4"})

    def test_the_landed_file_is_measured_and_removed_when_oversized(self, context, download_dir):
        # The progress events describe what a downloader says it fetched, and
        # a merge writes a file neither event covers. The bytes on disk are
        # the ones that matter.
        mock_module = MagicMock()
        mock_ydl = MagicMock()

        def extract_info(url, download=True):
            info = {"duration": 120, "title": "Test Video"}
            if download:
                (download_dir / "video.mp4").write_bytes(b"x" * 2_000)
            return info

        mock_ydl.extract_info = extract_info
        mock_ydl.__enter__ = lambda self: self
        mock_ydl.__exit__ = MagicMock(return_value=False)
        mock_module.YoutubeDL.return_value = mock_ydl

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError, match="larger than the maximum allowed"),
        ):
            DownloadStage(max_download_size=1_000).execute(context)

        assert not (download_dir / "video.mp4").exists()

    def test_the_cap_is_reported_in_a_readable_unit(self, context, download_dir):
        # A fixed "MB" rendered a sub-megabyte cap as "0 MB", which reads as
        # "nothing is allowed".
        mock_ydl = self._make_mock_ydl(download_dir, extra_info={"filesize": 5_000})
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError) as exc,
        ):
            DownloadStage(max_download_size=1_000).execute(context)

        assert "0 MB" not in str(exc.value)
        assert "1000 bytes" in str(exc.value)

    def test_failed_download_removes_partial_files(self, context, download_dir):
        partial = download_dir / "video.f137.mp4.part"
        mock_module = MagicMock()

        def failing_extract(url, download=True):
            if download:
                partial.write_bytes(b"half a video")
                raise DownloadError("boom")
            return {"duration": 120, "title": "Test Video"}

        mock_ydl = MagicMock()
        mock_ydl.extract_info = failing_extract
        mock_ydl.__enter__ = lambda self: self
        mock_ydl.__exit__ = MagicMock(return_value=False)
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}), pytest.raises(DownloadError):
            DownloadStage().execute(context)

        assert not partial.exists()

    def test_yt_dlp_output_is_routed_through_a_logger(self, context, download_dir):
        # Without this yt-dlp writes extraction failures straight to the
        # worker's stderr, outside the logging framework and carrying
        # remote-controlled text.
        mock_ydl = self._make_mock_ydl(download_dir)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        assert isinstance(mock_module.YoutubeDL.call_args.args[0]["logger"], YtDlpLogger)

    @pytest.mark.parametrize(
        "payload",
        ["evil\u2028INFO: done", "evil\rINFO: done", "evil\x1b[2KINFO: done"],
        ids=["line-separator", "carriage-return", "ansi-erase"],
    )
    def test_upstream_error_text_cannot_forge_a_line(self, context, download_dir, payload):
        # yt-dlp quotes the video title in its error, so the text in this
        # exception is remote-controlled. It reaches both the log and the
        # job's error message, and neither should be splittable.
        mock_module = MagicMock()
        mock_ydl = MagicMock()

        def failing(url, download=True):
            if download:
                raise RuntimeError(payload)
            return {"duration": 120, "title": "Test Video"}

        mock_ydl.extract_info = failing
        mock_ydl.__enter__ = lambda self: self
        mock_ydl.__exit__ = MagicMock(return_value=False)
        mock_module.YoutubeDL.return_value = mock_ydl

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError) as exc,
        ):
            DownloadStage().execute(context)

        message = str(exc.value)
        assert len(message.splitlines()) == 1
        assert not any(ch in message for ch in "\r\x1b")

    def test_cleanup_is_noop(self):
        stage = DownloadStage()
        stage.cleanup()  # Should not raise


class TestDownloadStageImportError:
    def test_missing_yt_dlp_raises(self):
        context: dict[str, Any] = {
            "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "download_dir": "/tmp/test",
            "input_path": "",
        }
        with patch.dict("sys.modules", {"yt_dlp": None}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="yt-dlp is not installed"):
                stage.execute(context)


def _write(path: Path) -> str:
    path.write_bytes(b"media")
    return str(path)


class TestGoogleDriveDownload:
    @pytest.fixture
    def download_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "downloads"
        d.mkdir()
        return d

    @pytest.fixture
    def context(self, download_dir: Path) -> dict[str, Any]:
        return {
            "source_url": "https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOpQrStUvWxYz",
            "download_dir": str(download_dir),
            "input_path": "",
        }

    def test_successful_gdrive_download(self, context, download_dir):
        def mock_download(url, output, **kwargs):
            out_path = Path(output)
            if out_path.is_dir():
                out_path = out_path / "meeting_recording.m4a"
            out_path.write_bytes(b"fake audio content")
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.m4a")
        assert result["video_title"] == "meeting_recording"
        # The viewer and the shared page look the media up by the job alone.
        filestore = FileStore(upload_dir=download_dir.parent, output_dir=download_dir.parent / "outputs")
        assert filestore.get_source_media_path(download_dir.name) == download_dir / "video.m4a"

    def test_retry_replaces_the_media_of_the_previous_attempt(self, context, download_dir):
        """The file behind a Drive link can be replaced by one of another type."""
        filestore = FileStore(upload_dir=download_dir.parent, output_dir=download_dir.parent / "outputs")
        for name in ("recording.mp4", "recording.m4a", "recording.mp4"):
            mock_gdown = MagicMock()
            mock_gdown.download = lambda url, output, name=name, **kwargs: _write(Path(output) / name)
            with patch.dict("sys.modules", {"gdown": mock_gdown}):
                result = DownloadStage().execute(dict(context))

            media_path = download_dir / f"video{Path(name).suffix}"
            assert result["input_path"] == str(media_path)
            assert list(download_dir.glob("video.*")) == [media_path]
            assert filestore.get_source_media_path(download_dir.name) == media_path

    def test_gdrive_progress_callback(self, context, download_dir):
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "audio.mp3"
            out_path.write_bytes(b"fake audio content")
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        progress_log: list[tuple[float, str]] = []

        def on_progress(p: float, msg: str) -> None:
            progress_log.append((p, msg))

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            stage.execute(context, on_progress=on_progress)

        assert len(progress_log) >= 2
        assert progress_log[0][1] == "正在取得影片資訊..."
        assert progress_log[-1][1] == "音訊下載完成。"

    def test_gdrive_download_returns_none(self, context, download_dir):
        mock_gdown = MagicMock()
        mock_gdown.download.return_value = None

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="Failed to download from Google Drive"):
                stage.execute(context)

    def test_gdrive_missing_gdown_raises(self):
        context: dict[str, Any] = {
            "source_url": "https://drive.google.com/uc?export=download&id=abc123xyz",
            "download_dir": "/tmp/test",
            "input_path": "",
        }
        with patch.dict("sys.modules", {"gdown": None}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="gdown is not installed"):
                stage.execute(context)

    def test_gdrive_invalid_file_id(self, download_dir):
        context: dict[str, Any] = {
            "source_url": "https://drive.google.com/drive/my-drive",
            "download_dir": str(download_dir),
            "input_path": "",
        }
        mock_gdown = MagicMock()

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="Could not extract Google Drive file ID"):
                stage.execute(context)

    def test_gdrive_network_error(self, context, download_dir):
        mock_gdown = MagicMock()
        mock_gdown.download.side_effect = Exception("Connection refused")

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="Failed to download from Google Drive"):
                stage.execute(context)

    def test_gdrive_empty_file_raises(self, context, download_dir):
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "audio.mp3"
            out_path.write_bytes(b"")
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="empty or not found"):
                stage.execute(context)

    def test_gdrive_file_exceeding_size_cap_raises_and_deletes(self, context, download_dir):
        # Drive files carry no duration metadata, so the byte cap is the only
        # guard against an oversized file filling the disk.
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "audio.mp3"
            out_path.write_bytes(b"x" * 100)
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage(max_file_size=10)
            with pytest.raises(DownloadError, match="exceeds the maximum allowed"):
                stage.execute(context)
        assert not (download_dir / "audio.mp3").exists()

    def test_gdrive_size_cap_message_uses_fractional_megabytes(self, context, download_dir):
        # Integer division understated both numbers (a sub-MB file read
        # "0 MB"); the message must carry one decimal place.
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "audio.mp3"
            out_path.write_bytes(b"x" * int(1.5 * 1024 * 1024))
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage(max_file_size=1024 * 1024)
            with pytest.raises(DownloadError, match=r"1\.5 MB.*1\.0 MB"):
                stage.execute(context)

    def test_gdrive_file_within_size_cap_succeeds(self, context, download_dir):
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "audio.mp3"
            out_path.write_bytes(b"x" * 100)
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage(max_file_size=1024)
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.mp3")

    def test_gdrive_size_cap_disabled_by_default(self, context, download_dir):
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "audio.mp3"
            out_path.write_bytes(b"x" * 100)
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            result = stage.execute(context)

        assert result["input_path"] == str(download_dir / "video.mp3")

    @staticmethod
    def _chunked_gdown(name: str, payload: bytes, *, declare_length: bool, chunk: int = 10) -> tuple[MagicMock, list]:
        """A gdown stand-in that, like gdown 6.4, writes <name>.part chunk by
        chunk, calls ``progress`` after each write, and publishes on success."""
        calls: list[dict[str, Any]] = []

        def download(url, output, **kwargs):
            calls.append(kwargs)
            partial = Path(output) / f"{name}.part"
            total = len(payload) if declare_length else None
            with partial.open("wb") as fh:
                for i in range(0, len(payload), chunk):
                    fh.write(payload[i : i + chunk])
                    kwargs["progress"](min(i + chunk, len(payload)), total)
            final = Path(output) / name
            partial.rename(final)
            return str(final)

        mock_gdown = MagicMock()
        mock_gdown.download = download
        return mock_gdown, calls

    def test_gdrive_declared_length_over_cap_stops_at_first_chunk(self, context, download_dir):
        mock_gdown, _ = self._chunked_gdown("audio.mp3", b"x" * 100, declare_length=True)
        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage(max_file_size=50)
            with pytest.raises(DownloadError, match="larger than the maximum allowed"):
                stage.execute(context)
        assert list(download_dir.iterdir()) == []

    def test_gdrive_undeclared_length_is_cut_off_past_the_cap(self, context, download_dir):
        mock_gdown, _ = self._chunked_gdown("audio.mp3", b"x" * 100, declare_length=False)
        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage(max_file_size=50)
            with pytest.raises(DownloadError, match=r"larger than the maximum allowed \(50 bytes\)"):
                stage.execute(context)
        assert list(download_dir.iterdir()) == []

    def test_gdrive_streamed_file_at_the_cap_succeeds(self, context, download_dir):
        mock_gdown, calls = self._chunked_gdown("audio.mp3", b"x" * 50, declare_length=True)
        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            result = DownloadStage(max_file_size=50).execute(context)
        assert result["input_path"] == str(download_dir / "video.mp3")
        assert calls[0]["timeout"] == GDRIVE_SOCKET_TIMEOUT

    def test_gdrive_failure_removes_the_partial_file(self, context, download_dir):
        def download(url, output, **kwargs):
            (Path(output) / "audio.mp3.part").write_bytes(b"x" * 10)
            raise ConnectionError("reset by peer")

        mock_gdown = MagicMock()
        mock_gdown.download = download
        with (
            patch.dict("sys.modules", {"gdown": mock_gdown}),
            pytest.raises(DownloadError, match="Failed to download from Google Drive"),
        ):
            DownloadStage().execute(context)
        assert list(download_dir.iterdir()) == []

    def test_gdrive_unsupported_extension_raises(self, context, download_dir):
        def mock_download(url, output, **kwargs):
            out_path = Path(output) / "document.txt"
            out_path.write_bytes(b"some text content")
            return str(out_path)

        mock_gdown = MagicMock()
        mock_gdown.download = mock_download

        with patch.dict("sys.modules", {"gdown": mock_gdown}):
            stage = DownloadStage()
            with pytest.raises(DownloadError, match="is not a supported audio or video format"):
                stage.execute(context)
        assert not (download_dir / "document.txt").exists()


class TestTwitterDownload:
    @pytest.fixture
    def download_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "downloads"
        d.mkdir()
        return d

    @pytest.fixture
    def context(self, download_dir: Path) -> dict[str, Any]:
        return {
            "source_url": "https://x.com/i/status/2052048266687332852",
            "download_dir": str(download_dir),
            "input_path": "",
        }

    def _make_mock_ydl(self, download_dir: Path, duration: int = 120, title: str = "X Post"):
        mock_ydl_instance = MagicMock()

        def extract_info(url, download=True):
            info = {"duration": duration, "title": title}
            if download:
                (Path(download_dir) / "video.mp4").write_bytes(b"fake video")
            return info

        mock_ydl_instance.extract_info = extract_info
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        return mock_ydl_instance

    def test_successful_twitter_download(self, context, download_dir):
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = self._make_mock_ydl(download_dir)

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            result = DownloadStage().execute(context)

        assert result["input_path"] == str(download_dir / "video.mp4")
        assert result["video_title"] == "X Post"

    def test_restricts_yt_dlp_to_twitter_extractor(self, context, download_dir):
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = self._make_mock_ydl(download_dir)

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        ydl_opts = mock_module.YoutubeDL.call_args.args[0]
        assert ydl_opts["allowed_extractors"] == ["twitter"]

    def test_yt_dlp_gets_a_writable_copy_of_a_read_only_cookiefile(self, context, download_dir, tmp_path):
        # yt-dlp rewrites its cookiefile on close; the operator's file is
        # mounted read-only and must be left alone.
        cookies = tmp_path / "cookies.txt"
        cookies.write_text("# Netscape HTTP Cookie File\n")
        cookies.chmod(0o444)
        seen = {}

        def fake_ydl(opts):
            given = Path(opts["cookiefile"])
            seen["path"] = given
            seen["text"] = given.read_text()
            given.write_text("rewritten by yt-dlp\n")
            return self._make_mock_ydl(download_dir)

        mock_module = MagicMock()
        mock_module.YoutubeDL.side_effect = fake_ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage(twitter_cookies_file=str(cookies)).execute(context)

        assert seen["path"] != cookies
        assert seen["text"] == "# Netscape HTTP Cookie File\n"
        assert cookies.read_text() == "# Netscape HTTP Cookie File\n"
        assert not seen["path"].exists()

    def test_download_without_cookies_needs_no_temporary_directory(self, context, download_dir):
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = self._make_mock_ydl(download_dir)

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            patch("tempfile.TemporaryDirectory", side_effect=OSError("no usable temporary directory")),
        ):
            result = DownloadStage().execute(context)

        assert result["input_path"]

    def test_cookiefile_omitted_when_unset(self, context, download_dir):
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = self._make_mock_ydl(download_dir)

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage().execute(context)

        ydl_opts = mock_module.YoutubeDL.call_args.args[0]
        assert "cookiefile" not in ydl_opts

    def test_cookiefile_omitted_when_file_missing(self, context, download_dir):
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = self._make_mock_ydl(download_dir)

        with patch.dict("sys.modules", {"yt_dlp": mock_module}):
            DownloadStage(twitter_cookies_file="/nonexistent/cookies.txt").execute(context)

        ydl_opts = mock_module.YoutubeDL.call_args.args[0]
        assert "cookiefile" not in ydl_opts

    def test_a_post_with_several_videos_asks_which_one(self, context, download_dir):
        ydl = MagicMock()
        ydl.__enter__.return_value.extract_info.return_value = {"_type": "playlist", "entries": [{}, {}]}
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = ydl

        with patch.dict("sys.modules", {"yt_dlp": mock_module}), pytest.raises(DownloadError) as error:
            DownloadStage().execute(context)

        assert "2 支影片" in error.value.user_message
        ydl.__enter__.return_value.extract_info.assert_called_once_with(context["source_url"], download=False)

    def test_restricted_post_raises_actionable_error(self, context, download_dir):
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.side_effect = Exception(
            "Sorry, you are not authorized to view this tweet. Log in."
        )
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}), pytest.raises(DownloadError, match="無法下載此貼文"):
            DownloadStage().execute(context)

    def test_broadcast_extractor_block_raises_actionable_error(self, context, download_dir):
        # A /status/ tweet whose video is an X Broadcast: the ["twitter"] pin
        # blocks the twitter:broadcast re-extraction. yt-dlp 2026.03.17 reports
        # this as "No suitable extractor (TwitterBroadcast) found".
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.side_effect = Exception(
            "ERROR: No suitable extractor (TwitterBroadcast) found for URL https://twitter.com/i/broadcasts/1abc"
        )
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with patch.dict("sys.modules", {"yt_dlp": mock_module}), pytest.raises(DownloadError, match="無法下載此貼文"):
            DownloadStage().execute(context)

    def test_transient_guest_token_error_retries_then_succeeds(self, context, download_dir):
        # X intermittently rejects anonymous guest tokens. The first attempt
        # fails with "Bad guest token"; a fresh-client retry fetches a new token
        # and succeeds, so the user never sees the error.
        calls = {"n": 0}

        def extract_info(url, download=True):
            calls["n"] += 1
            if calls["n"] == 1:
                raise Exception(
                    "ERROR: [twitter] 123: Error(s) while querying API: Bad guest token; please report this issue"
                )
            info = {"duration": 120, "title": "X Post"}
            if download:
                (Path(download_dir) / "video.mp4").write_bytes(b"fake video")
            return info

        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info = extract_info
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            patch("whisper_ui.pipeline.download.time.sleep"),
        ):
            result = DownloadStage().execute(context)

        assert result["input_path"] == str(download_dir / "video.mp4")
        # First attempt failed at the metadata probe, second attempt built a
        # fresh client and completed: two YoutubeDL instances in total.
        assert mock_module.YoutubeDL.call_count == 2

    def test_transient_error_exhausts_retries_then_raises_transient_message(self, context, download_dir):
        # A retryable HTTP 503 must NOT be reported as "restricted" (which would
        # wrongly tell the user to export cookies). It is retried with a fresh
        # client up to the cap, then surfaces the actionable transient hint.
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.side_effect = Exception(
            "ERROR: Unable to download API page: HTTP Error 503: Service Unavailable"
        )
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            patch("whisper_ui.pipeline.download.time.sleep"),
            pytest.raises(DownloadError, match="來源暫時無法回應"),
        ):
            DownloadStage().execute(context)

        assert mock_module.YoutubeDL.call_count == _MAX_DOWNLOAD_ATTEMPTS

    def test_restricted_error_fails_fast_without_retry(self, context, download_dir):
        # A login wall is permanent: it must raise on the first attempt, never
        # burning retry budget on a request that cannot succeed.
        mock_ydl_instance = MagicMock()
        mock_ydl_instance.extract_info.side_effect = Exception(
            "Sorry, you are not authorized to view this tweet. Log in."
        )
        mock_ydl_instance.__enter__ = lambda self: self
        mock_ydl_instance.__exit__ = MagicMock(return_value=False)
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = mock_ydl_instance

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            patch("whisper_ui.pipeline.download.time.sleep") as mock_sleep,
            pytest.raises(DownloadError, match="無法下載此貼文"),
        ):
            DownloadStage().execute(context)

        assert mock_module.YoutubeDL.call_count == 1
        mock_sleep.assert_not_called()

    def test_duration_exceeds_limit(self, context, download_dir):
        mock_module = MagicMock()
        mock_module.YoutubeDL.return_value = self._make_mock_ydl(download_dir, duration=50000)

        with (
            patch.dict("sys.modules", {"yt_dlp": mock_module}),
            pytest.raises(DownloadError, match="exceeds the maximum"),
        ):
            DownloadStage(max_duration=3600).execute(context)


class TestDownloadUserMessages:
    """Failures with a known, display-safe reason carry it as user_message;
    raw yt-dlp or gdown text never does."""

    @pytest.fixture
    def download_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "downloads"
        d.mkdir()
        return d

    @staticmethod
    def _ytdlp(info: dict[str, Any] | None = None, error: Exception | None = None) -> MagicMock:
        ydl = MagicMock()
        if error is not None:
            ydl.extract_info.side_effect = error
        else:
            ydl.extract_info.return_value = info
        ydl.__enter__ = lambda self: self
        ydl.__exit__ = MagicMock(return_value=False)
        module = MagicMock()
        module.YoutubeDL.return_value = ydl
        return module

    def _fail(self, download_dir: Path, url: str, modules: dict[str, Any], **stage_kwargs: Any) -> DownloadError:
        context = {"source_url": url, "download_dir": str(download_dir), "input_path": ""}
        with (
            patch.dict("sys.modules", modules),
            patch("whisper_ui.pipeline.download.time.sleep"),
            pytest.raises(DownloadError) as exc_info,
        ):
            DownloadStage(**stage_kwargs).execute(context)
        return exc_info.value

    _YT = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    _X = "https://x.com/someone/status/1234567890"
    _DRIVE = "https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOpQrStUvWxYz"

    def test_live_stream(self, download_dir):
        module = self._ytdlp({"duration": None, "is_live": True})
        exc = self._fail(download_dir, self._YT, {"yt_dlp": module})
        assert exc.user_message == messages.DOWNLOAD_LIVE_STREAM

    def test_too_long(self, download_dir):
        module = self._ytdlp({"duration": 9000})
        exc = self._fail(download_dir, self._YT, {"yt_dlp": module}, max_duration=5400)
        assert exc.user_message == messages.DOWNLOAD_TOO_LONG.format(hours=1.5)
        assert "1.5 小時" in exc.user_message

    def test_too_large(self, download_dir):
        module = self._ytdlp({"duration": 60, "filesize": 3 * 1024**3})
        exc = self._fail(download_dir, self._YT, {"yt_dlp": module}, max_download_size=2 * 1024**3)
        assert exc.user_message == messages.DOWNLOAD_TOO_LARGE.format(limit="2.0 GB")

    def test_x_post_restricted(self, download_dir):
        module = self._ytdlp(error=Exception("Sorry, you are not authorized to view this tweet. Log in."))
        exc = self._fail(download_dir, self._X, {"yt_dlp": module})
        assert exc.user_message == messages.DOWNLOAD_TWITTER_RESTRICTED

    def test_transient_after_retries(self, download_dir):
        module = self._ytdlp(error=Exception("HTTP Error 429: Too Many Requests"))
        exc = self._fail(download_dir, self._YT, {"yt_dlp": module})
        assert exc.user_message == messages.DOWNLOAD_SOURCE_TRANSIENT

    def test_unclassified_ytdlp_failure_has_no_user_message(self, download_dir):
        module = self._ytdlp(error=Exception("ERROR: something odd at /internal/path"))
        exc = self._fail(download_dir, self._YT, {"yt_dlp": module})
        assert exc.user_message is None

    def test_drive_file_not_shared(self, download_dir):
        gdown = MagicMock()
        gdown.download.side_effect = Exception("Cannot retrieve the public link of the file.")
        exc = self._fail(download_dir, self._DRIVE, {"gdown": gdown})
        assert exc.user_message == messages.DOWNLOAD_GDRIVE_UNAVAILABLE

    def test_drive_unsupported_format(self, download_dir):
        def download(url, output, **kwargs):
            out = Path(output) / "notes.txt"
            out.write_bytes(b"text")
            return str(out)

        gdown = MagicMock()
        gdown.download = download
        exc = self._fail(download_dir, self._DRIVE, {"gdown": gdown})
        assert exc.user_message == messages.DOWNLOAD_UNSUPPORTED_FORMAT

    def test_drive_too_large(self, download_dir):
        def download(url, output, **kwargs):
            kwargs["progress"](10, 5000)

        gdown = MagicMock()
        gdown.download = download
        exc = self._fail(download_dir, self._DRIVE, {"gdown": gdown}, max_file_size=2048)
        assert exc.user_message == messages.DOWNLOAD_TOO_LARGE.format(limit="2.0 KB")
