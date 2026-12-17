"""
TruthLens - Unit Tests for Video Frame Extraction
User Story 3: Interpretability Support (Part 3 - Video Frame Extraction)
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from backend.data.validator import PreprocessingValidator
from backend.data.video_preprocessor import VideoFrameMetadata
from backend.interpretability import (
    ExtractedFrame as ExportedExtractedFrame,
    VideoExtractionResult as ExportedVideoExtractionResult,
    VideoFrameExtractor as ExportedVideoFrameExtractor,
    extract_video_frames as exported_extract_video_frames,
)
from backend.interpretability.video_frame_extractor import (
    ExtractedFrame,
    FrameDecodeError,
    InvalidVideoError,
    UnsupportedVideoFormatError,
    VideoExtractionResult,
    VideoFrameExtractionError,
    VideoFrameExtractor,
    extract_video_frames,
)


@pytest.fixture
def multi_second_video_path() -> Generator[str, None, None]:
    """
    Create a deterministic 2-second (48-frame at 24fps) MP4 video with distinct
    color blocks per frame so extracted frame order and RGB conversion can be verified.
    """
    fd, temp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    width, height = 160, 120
    fps = 24.0
    total_frames = 48

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))

    for idx in range(total_frames):
        # Set distinct BGR values per frame:
        # frame 0 -> high Blue, frame 12 -> high Green, frame 24 -> high Red, etc.
        frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        if idx < 12:
            frame_bgr[:, :] = (200, 20, 20)   # Blue in BGR -> (20, 20, 200) in RGB
        elif idx < 24:
            frame_bgr[:, :] = (20, 200, 20)   # Green in BGR -> (20, 200, 20) in RGB
        elif idx < 36:
            frame_bgr[:, :] = (20, 20, 200)   # Red in BGR -> (200, 20, 20) in RGB
        else:
            frame_bgr[:, :] = (200, 200, 20)  # Cyan in BGR -> (20, 200, 200) in RGB
        writer.write(frame_bgr)

    writer.release()
    yield temp_path

    if os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass


@pytest.mark.unit
class TestVideoFrameExtractor:
    """Test suite for configurable time-interval video frame extraction."""

    def test_default_initialization_reuses_supported_extensions(self):
        extractor = VideoFrameExtractor()
        assert extractor.interval_seconds == 1.0
        assert extractor.max_frames is None
        assert extractor.supported_extensions == frozenset(PreprocessingValidator.SUPPORTED_VIDEO_EXTS)

    def test_package_exports(self):
        assert ExportedExtractedFrame is ExtractedFrame
        assert ExportedVideoExtractionResult is VideoExtractionResult
        assert ExportedVideoFrameExtractor is VideoFrameExtractor
        assert exported_extract_video_frames is extract_video_frames

    def test_extract_frames_at_half_second_interval(self, multi_second_video_path: str):
        extractor = VideoFrameExtractor(interval_seconds=0.5)
        result = extractor.extract(multi_second_video_path)

        assert isinstance(result, VideoExtractionResult)
        assert result.fps == pytest.approx(24.0)
        assert result.total_frames == 48
        assert result.duration_seconds == pytest.approx(2.0)
        assert result.interval_seconds == 0.5
        assert result.resolution == (160, 120)

        # At 24fps and 0.5s interval -> frames 0, 12, 24, 36
        assert result.extracted_count == 4
        assert result.frame_numbers == [0, 12, 24, 36]
        assert result.timestamps == [0.0, 0.5, 1.0, 1.5]

        # Verify strict chronological order and RGB channel conversion
        assert result.frame_numbers == sorted(result.frame_numbers)
        assert result.timestamps == sorted(result.timestamps)

        for frame in result.frames:
            assert isinstance(frame, ExtractedFrame)
            assert frame.image.shape == (120, 160, 3)
            assert frame.image.dtype == np.uint8
            assert frame.width == 160
            assert frame.height == 120

        # Frame 0 was written as BGR (200, 20, 20) -> RGB should have B > R
        f0_mean = result.frames[0].image.mean(axis=(0, 1))
        assert f0_mean[2] > f0_mean[0]

        # Frame 24 was written as BGR (20, 20, 200) -> RGB should have R > B
        f24_mean = result.frames[2].image.mean(axis=(0, 1))
        assert f24_mean[0] > f24_mean[2]

    def test_extract_frames_with_pathlib_and_per_call_overrides(self, multi_second_video_path: str):
        extractor = VideoFrameExtractor(interval_seconds=1.0)
        result = extractor.extract(
            Path(multi_second_video_path),
            interval_seconds=0.25,
            max_frames=3,
        )

        assert result.interval_seconds == 0.25
        assert result.extracted_count == 3
        assert result.frame_numbers == [0, 6, 12]
        assert result.timestamps == [0.0, 0.25, 0.5]

    def test_extract_with_interval_larger_than_duration_returns_first_frame(
        self, sample_synthetic_video_path: str
    ):
        # sample_synthetic_video_path is 1 second (24 frames at 24fps)
        result = extract_video_frames(sample_synthetic_video_path, interval_seconds=5.0)
        assert result.extracted_count == 1
        assert result.frame_numbers == [0]
        assert result.timestamps == [0.0]

    def test_sub_frame_interval_deduplicates_frames_and_keeps_order(
        self, sample_synthetic_video_path: str
    ):
        # 24fps -> frame period is ~0.0417s; 0.01s interval should never emit duplicate frames
        result = extract_video_frames(sample_synthetic_video_path, interval_seconds=0.01)
        assert result.extracted_count == 24
        assert result.frame_numbers == list(range(24))
        assert len(set(result.frame_numbers)) == len(result.frame_numbers)
        assert result.timestamps == sorted(result.timestamps)

    def test_compatibility_metadata_and_serialization(self, multi_second_video_path: str):
        result = extract_video_frames(multi_second_video_path, interval_seconds=1.0)

        assert result.frame_numbers == [0, 24]
        assert result.timestamps == [0.0, 1.0]

        metadata_list = result.to_frame_metadata_list()
        assert len(metadata_list) == 2
        assert all(isinstance(m, VideoFrameMetadata) for m in metadata_list)
        assert metadata_list[0].frame_index == 0
        assert metadata_list[0].timestamp_seconds == 0.0
        assert metadata_list[0].original_size == (160, 120)
        assert metadata_list[1].frame_index == 24
        assert metadata_list[1].timestamp_seconds == 1.0

        payload = result.to_dict()
        assert payload["extracted_count"] == 2
        assert payload["resolution"] == [160, 120]
        assert payload["frames"][1]["frame_number"] == 24
        assert payload["frames"][1]["timestamp_seconds"] == 1.0
        assert payload["frames"][1]["shape"] == [120, 160, 3]


@pytest.mark.unit
class TestVideoFrameExtractorErrors:
    """Test suite for missing files, unsupported formats, invalid videos, and decode errors."""

    def test_missing_file_raises_filenotfound(self):
        extractor = VideoFrameExtractor()
        with pytest.raises(FileNotFoundError):
            extractor.extract("does_not_exist_video.mp4")

    def test_none_and_empty_and_invalid_type_paths(self):
        extractor = VideoFrameExtractor()
        with pytest.raises(ValueError):
            extractor.extract(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            extractor.extract("   ")
        with pytest.raises(TypeError):
            extractor.extract(12345)  # type: ignore[arg-type]

    def test_directory_path_raises_invalid_video_error(self, tmp_path: Path):
        extractor = VideoFrameExtractor()
        with pytest.raises(InvalidVideoError):
            extractor.extract(tmp_path)

    def test_unsupported_format_raises_unsupported_video_format_error(self, tmp_path: Path):
        txt_file = tmp_path / "not_a_video.txt"
        txt_file.write_text("plain text", encoding="utf-8")

        no_ext_file = tmp_path / "no_extension"
        no_ext_file.write_bytes(b"12345")

        extractor = VideoFrameExtractor()
        with pytest.raises(UnsupportedVideoFormatError) as exc_info:
            extractor.extract(txt_file)
        assert isinstance(exc_info.value, ValueError)
        assert isinstance(exc_info.value, VideoFrameExtractionError)

        with pytest.raises(UnsupportedVideoFormatError):
            extractor.extract(no_ext_file)

    def test_empty_zero_byte_video_raises_invalid_video_error(self, tmp_path: Path):
        empty_mp4 = tmp_path / "empty.mp4"
        empty_mp4.write_bytes(b"")

        extractor = VideoFrameExtractor()
        with pytest.raises(InvalidVideoError):
            extractor.extract(empty_mp4)

    def test_corrupted_video_bytes_raises_invalid_video_error(self, tmp_path: Path):
        corrupt_mp4 = tmp_path / "corrupt.mp4"
        corrupt_mp4.write_bytes(b"THIS_IS_NOT_A_VALID_MP4_CONTAINER_1234567890")

        extractor = VideoFrameExtractor()
        with pytest.raises(InvalidVideoError):
            extractor.extract(corrupt_mp4)

    @pytest.mark.parametrize("bad_interval", [0, -1.5, float("nan"), float("inf")])
    def test_invalid_interval_values_raise_value_error(self, bad_interval):
        with pytest.raises(ValueError):
            VideoFrameExtractor(interval_seconds=bad_interval)

    @pytest.mark.parametrize("bad_interval", ["1.0", True, None])
    def test_invalid_interval_types_raise_type_error(self, bad_interval):
        with pytest.raises(TypeError):
            VideoFrameExtractor(interval_seconds=bad_interval)  # type: ignore[arg-type]

    def test_invalid_max_frames_raises(self):
        with pytest.raises(ValueError):
            VideoFrameExtractor(max_frames=0)
        with pytest.raises(ValueError):
            VideoFrameExtractor(max_frames=-3)
        with pytest.raises(TypeError):
            VideoFrameExtractor(max_frames=1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            VideoFrameExtractor(max_frames=True)  # type: ignore[arg-type]

    def test_invalid_fps_stream_raises_invalid_video_error(self, tmp_path: Path):
        dummy_mp4 = tmp_path / "bad_fps.mp4"
        dummy_mp4.write_bytes(b"placeholder")

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 0.0,
            cv2.CAP_PROP_FRAME_COUNT: 10,
            cv2.CAP_PROP_FRAME_WIDTH: 320,
            cv2.CAP_PROP_FRAME_HEIGHT: 240,
        }.get(prop, 0.0)

        with patch("backend.interpretability.video_frame_extractor.cv2.VideoCapture", return_value=mock_cap):
            with pytest.raises(InvalidVideoError, match="FPS"):
                extract_video_frames(dummy_mp4)
        mock_cap.release.assert_called_once()

    def test_frame_retrieve_failure_raises_frame_decode_error(self, tmp_path: Path):
        dummy_mp4 = tmp_path / "decode_fail.mp4"
        dummy_mp4.write_bytes(b"placeholder")

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 24.0,
            cv2.CAP_PROP_FRAME_COUNT: 24,
            cv2.CAP_PROP_FRAME_WIDTH: 320,
            cv2.CAP_PROP_FRAME_HEIGHT: 240,
        }.get(prop, 0.0)
        mock_cap.grab.return_value = True
        mock_cap.retrieve.return_value = (False, None)

        with patch("backend.interpretability.video_frame_extractor.cv2.VideoCapture", return_value=mock_cap):
            with pytest.raises(FrameDecodeError):
                extract_video_frames(dummy_mp4)
        mock_cap.release.assert_called_once()

    def test_zero_readable_frames_raises_invalid_video_error(self, tmp_path: Path):
        dummy_mp4 = tmp_path / "zero_frames.mp4"
        dummy_mp4.write_bytes(b"placeholder")

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 24.0,
            cv2.CAP_PROP_FRAME_COUNT: 10,
            cv2.CAP_PROP_FRAME_WIDTH: 320,
            cv2.CAP_PROP_FRAME_HEIGHT: 240,
        }.get(prop, 0.0)
        mock_cap.grab.return_value = False

        with patch("backend.interpretability.video_frame_extractor.cv2.VideoCapture", return_value=mock_cap):
            with pytest.raises(InvalidVideoError, match="No readable frames"):
                extract_video_frames(dummy_mp4)
        mock_cap.release.assert_called_once()
