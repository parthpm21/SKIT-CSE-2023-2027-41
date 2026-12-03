"""
TruthLens - Video Frame Extraction Utility
Author: TruthLens Development Team
User Story 3: Interpretability Support (Part 3 - Video Frame Extraction)

This module provides a simple, efficient OpenCV-based video frame extractor
that extracts ordered RGB frames at a configurable time interval while
preserving each frame's frame number and timestamp.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from backend.data.validator import PreprocessingValidator
from backend.data.video_preprocessor import VideoFrameMetadata

logger = logging.getLogger(__name__)


class VideoFrameExtractionError(Exception):
    """Base exception for video frame extraction failures."""


class UnsupportedVideoFormatError(VideoFrameExtractionError, ValueError):
    """Raised when the input file uses an unsupported video format or extension."""


class InvalidVideoError(VideoFrameExtractionError, ValueError):
    """Raised when a video file is empty, corrupted, or lacks valid stream metadata."""


class FrameDecodeError(VideoFrameExtractionError, RuntimeError):
    """Raised when OpenCV fails to decode a frame during extraction."""


@dataclass
class ExtractedFrame:
    """
    Represents a single extracted video frame and its temporal position.

    Attributes:
        frame_number: Zero-based frame index in the video stream.
        timestamp_seconds: Frame timestamp in seconds relative to stream start.
        image: Decoded RGB frame array of shape (H, W, 3) with dtype uint8.
        width: Frame width in pixels.
        height: Frame height in pixels.
    """

    frame_number: int
    timestamp_seconds: float
    image: np.ndarray
    width: int
    height: int

    def to_video_frame_metadata(self) -> VideoFrameMetadata:
        """Convert to TruthLens VideoFrameMetadata for downstream compatibility."""
        return VideoFrameMetadata(
            frame_index=self.frame_number,
            timestamp_seconds=self.timestamp_seconds,
            original_size=(self.width, self.height),
            scale_factor=1.0,
            pad_offsets=(0, 0, 0, 0),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable metadata for this extracted frame."""
        return {
            "frame_number": self.frame_number,
            "timestamp_seconds": self.timestamp_seconds,
            "width": self.width,
            "height": self.height,
            "shape": list(self.image.shape),
            "dtype": str(self.image.dtype),
        }


@dataclass
class VideoExtractionResult:
    """
    Container holding extracted video frames and stream metadata.

    Attributes:
        video_path: Path to the source video file.
        fps: Frames per second reported by the video stream.
        total_frames: Total frame count in the video stream.
        duration_seconds: Video duration in seconds.
        interval_seconds: Configured extraction interval in seconds.
        resolution: Video frame resolution as (width, height).
        frames: Ordered list of ExtractedFrame objects.
    """

    video_path: str
    fps: float
    total_frames: int
    duration_seconds: float
    interval_seconds: float
    resolution: Tuple[int, int]
    frames: List[ExtractedFrame] = field(default_factory=list)

    @property
    def extracted_count(self) -> int:
        """Return the total number of extracted frames."""
        return len(self.frames)

    @property
    def frame_numbers(self) -> List[int]:
        """Return extracted frame numbers in chronological order."""
        return [frame.frame_number for frame in self.frames]

    @property
    def timestamps(self) -> List[float]:
        """Return extracted frame timestamps (in seconds) in chronological order."""
        return [frame.timestamp_seconds for frame in self.frames]

    def to_frame_metadata_list(self) -> List[VideoFrameMetadata]:
        """Convert all extracted frames' metadata to VideoFrameMetadata objects."""
        return [frame.to_video_frame_metadata() for frame in self.frames]

    def to_dict(self) -> Dict[str, Any]:
        """Convert extraction result metadata to a JSON-serializable dictionary."""
        return {
            "video_path": self.video_path,
            "fps": self.fps,
            "total_frames": self.total_frames,
            "duration_seconds": self.duration_seconds,
            "interval_seconds": self.interval_seconds,
            "resolution": list(self.resolution),
            "extracted_count": self.extracted_count,
            "frames": [frame.to_dict() for frame in self.frames],
        }


class VideoFrameExtractor:
    """
    OpenCV-based video frame extractor operating at a configurable time interval.
    """

    def __init__(
        self,
        interval_seconds: float = 1.0,
        max_frames: Optional[int] = None,
        supported_extensions: Optional[Collection[str]] = None,
    ) -> None:
        """
        Initialize the VideoFrameExtractor.

        Args:
            interval_seconds: Time interval between extracted frames in seconds. Must be > 0.
            max_frames: Optional maximum number of frames to extract. Must be > 0 if set.
            supported_extensions: Optional collection of allowed file extensions (with leading dot).
                Defaults to PreprocessingValidator.SUPPORTED_VIDEO_EXTS.
        """
        self.interval_seconds = self._validate_interval(interval_seconds)
        self.max_frames = self._validate_max_frames(max_frames)
        if supported_extensions is None:
            self.supported_extensions = frozenset(PreprocessingValidator.SUPPORTED_VIDEO_EXTS)
        else:
            self.supported_extensions = frozenset(ext.lower() for ext in supported_extensions)

    @staticmethod
    def _validate_interval(interval_seconds: float) -> float:
        if isinstance(interval_seconds, bool) or not isinstance(interval_seconds, (int, float)):
            raise TypeError(
                f"interval_seconds must be a positive number, got {type(interval_seconds).__name__}."
            )
        value = float(interval_seconds)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"interval_seconds must be a finite number greater than 0, got {interval_seconds}."
            )
        return value

    @staticmethod
    def _validate_max_frames(max_frames: Optional[int]) -> Optional[int]:
        if max_frames is None:
            return None
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise TypeError(
                f"max_frames must be a positive integer or None, got {type(max_frames).__name__}."
            )
        if max_frames <= 0:
            raise ValueError(f"max_frames must be greater than 0, got {max_frames}.")
        return max_frames

    def _validate_video_path(self, video_path: Union[str, Path]) -> Path:
        if video_path is None:
            raise ValueError("video_path cannot be None.")
        if not isinstance(video_path, (str, Path)):
            raise TypeError(
                f"video_path must be a str or Path, got {type(video_path).__name__}."
            )
        if isinstance(video_path, str) and not video_path.strip():
            raise ValueError("video_path cannot be empty.")

        path_obj = Path(video_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        if not path_obj.is_file():
            raise InvalidVideoError(f"Video path is not a file: {video_path}")

        suffix = path_obj.suffix.lower()
        if suffix not in self.supported_extensions:
            supported_str = ", ".join(sorted(self.supported_extensions))
            raise UnsupportedVideoFormatError(
                f"Unsupported video format '{suffix or '<none>'}' for file '{path_obj.name}'. "
                f"Supported formats: {supported_str}."
            )

        if path_obj.stat().st_size == 0:
            raise InvalidVideoError(f"Video file is empty (0 bytes): {video_path}")

        return path_obj

    def extract(
        self,
        video_path: Union[str, Path],
        interval_seconds: Optional[float] = None,
        max_frames: Optional[int] = None,
    ) -> VideoExtractionResult:
        """
        Extract RGB frames from a video file at the configured time interval.

        Args:
            video_path: Path to the input video file.
            interval_seconds: Optional override for time interval in seconds.
            max_frames: Optional override for maximum number of frames to extract.

        Returns:
            VideoExtractionResult containing ordered ExtractedFrame instances and metadata.

        Raises:
            FileNotFoundError: If the video file does not exist.
            UnsupportedVideoFormatError: If the video extension is not supported.
            InvalidVideoError: If the video is empty, cannot be opened, or has invalid stream metadata.
            FrameDecodeError: If OpenCV fails while decoding a target frame.
            ValueError: If parameters like interval_seconds or max_frames are invalid.
            TypeError: If input arguments have invalid types.
        """
        effective_interval = (
            self._validate_interval(interval_seconds)
            if interval_seconds is not None
            else self.interval_seconds
        )
        effective_max_frames = (
            self._validate_max_frames(max_frames)
            if max_frames is not None
            else self.max_frames
        )
        path_obj = self._validate_video_path(video_path)

        cap = cv2.VideoCapture(str(path_obj))
        try:
            if not cap.isOpened():
                raise InvalidVideoError(f"Failed to open video file: {path_obj}")

            fps = float(cap.get(cv2.CAP_PROP_FPS))
            raw_total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if not math.isfinite(fps) or fps <= 0.0:
                raise InvalidVideoError(
                    f"Video stream has invalid FPS ({fps}): {path_obj}"
                )

            if width <= 0 or height <= 0:
                raise InvalidVideoError(
                    f"Video stream has invalid resolution ({width}x{height}): {path_obj}"
                )

            extracted_frames: List[ExtractedFrame] = []
            sample_step = 0
            next_target_frame = 0
            current_frame = 0

            while True:
                if effective_max_frames is not None and len(extracted_frames) >= effective_max_frames:
                    break
                if raw_total_frames > 0 and next_target_frame >= raw_total_frames:
                    break

                try:
                    grabbed = cap.grab()
                except cv2.error as exc:
                    raise FrameDecodeError(
                        f"OpenCV error while reading frame {current_frame} from '{path_obj}': {exc}"
                    ) from exc

                if not grabbed:
                    break

                if current_frame == next_target_frame:
                    try:
                        ret, frame_bgr = cap.retrieve()
                    except cv2.error as exc:
                        raise FrameDecodeError(
                            f"OpenCV error while decoding frame {current_frame} from '{path_obj}': {exc}"
                        ) from exc

                    if not ret or frame_bgr is None or frame_bgr.size == 0:
                        raise FrameDecodeError(
                            f"Failed to decode frame {current_frame} from video '{path_obj}'."
                        )

                    try:
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    except cv2.error as exc:
                        raise FrameDecodeError(
                            f"Failed to convert frame {current_frame} to RGB in '{path_obj}': {exc}"
                        ) from exc

                    frame_h, frame_w = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])
                    timestamp = round(current_frame / fps, 6)

                    extracted_frames.append(
                        ExtractedFrame(
                            frame_number=current_frame,
                            timestamp_seconds=timestamp,
                            image=frame_rgb,
                            width=frame_w,
                            height=frame_h,
                        )
                    )

                    # Advance to the next distinct frame index matching the time interval
                    while next_target_frame <= current_frame:
                        sample_step += 1
                        next_target_frame = int(round(sample_step * effective_interval * fps))

                current_frame += 1

            if not extracted_frames:
                raise InvalidVideoError(
                    f"No readable frames could be extracted from video: {path_obj}"
                )

            total_frames = raw_total_frames if raw_total_frames > 0 else current_frame
            duration_seconds = round(total_frames / fps, 6)

            return VideoExtractionResult(
                video_path=str(path_obj),
                fps=fps,
                total_frames=total_frames,
                duration_seconds=duration_seconds,
                interval_seconds=effective_interval,
                resolution=(width, height),
                frames=extracted_frames,
            )
        finally:
            cap.release()


def extract_video_frames(
    video_path: Union[str, Path],
    interval_seconds: float = 1.0,
    max_frames: Optional[int] = None,
) -> VideoExtractionResult:
    """
    Convenience function to extract frames from a video file at a given time interval.

    Args:
        video_path: Path to the input video file.
        interval_seconds: Time interval between extracted frames in seconds.
        max_frames: Optional maximum number of frames to extract.

    Returns:
        VideoExtractionResult containing ordered frames, frame numbers, and timestamps.
    """
    extractor = VideoFrameExtractor(
        interval_seconds=interval_seconds,
        max_frames=max_frames,
    )
    return extractor.extract(video_path)
