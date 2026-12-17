"""
TruthLens - Video Frame Analysis
Author: TruthLens Development Team
User Story 3: Interpretability Support (Part 4 - Video Frame Analysis)

This module connects Part 3 (VideoFrameExtractor) with Part 2
(ImageInterpretabilityPipeline) to analyze extracted video frames in
chronological order while preserving frame numbers and timestamps, isolating
missing or invalid frames, and handling analysis errors safely.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from backend.data.image_preprocessor import ImagePreprocessor
from backend.interpretability.attention_rollout import AttentionRolloutEngine
from backend.interpretability.gradcam import GradCAMEngine
from backend.interpretability.image_integration import (
    ImageExplanation,
    ImageInterpretabilityPipeline,
)
from backend.interpretability.video_frame_extractor import (
    ExtractedFrame,
    VideoExtractionResult,
    VideoFrameExtractor,
)

logger = logging.getLogger(__name__)


@dataclass
class AnalyzedFrame:
    """
    Analysis and interpretability result for a single extracted video frame.

    Attributes:
        frame_number: Zero-based frame index in the source video stream (None if frame missing).
        timestamp_seconds: Frame timestamp in seconds relative to stream start (None if unavailable).
        width: Frame width in pixels, if known.
        height: Frame height in pixels, if known.
        explanation: ImageExplanation produced by ImageInterpretabilityPipeline, or None on failure.
        status: Execution status ("analyzed", "missing", "invalid", or "error").
        error: Descriptive error message when frame validation or analysis fails.
    """

    frame_number: Optional[int]
    timestamp_seconds: Optional[float]
    width: Optional[int] = None
    height: Optional[int] = None
    explanation: Optional[ImageExplanation] = None
    status: str = "analyzed"
    error: Optional[str] = None

    @property
    def is_analyzed(self) -> bool:
        """Return True when the frame was analyzed without errors."""
        return (
            self.status == "analyzed"
            and self.error is None
            and self.explanation is not None
            and self.explanation.error is None
        )

    @property
    def gradcam_available(self) -> bool:
        """Return True if a valid Grad-CAM heatmap was generated for this frame."""
        return self.explanation is not None and self.explanation.gradcam_available

    @property
    def attention_available(self) -> bool:
        """Return True if an Attention Rollout explanation was generated for this frame."""
        return self.explanation is not None and self.explanation.attention_available

    def to_dict(self) -> Dict[str, Any]:
        """Convert the analyzed frame result to a JSON-serializable dictionary."""
        return {
            "frame_number": self.frame_number,
            "timestamp_seconds": self.timestamp_seconds,
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "is_analyzed": self.is_analyzed,
            "gradcam_available": self.gradcam_available,
            "attention_available": self.attention_available,
            "error": self.error,
            "explanation": self.explanation.to_dict() if self.explanation is not None else None,
        }


@dataclass
class VideoFrameAnalysisResult:
    """
    Ordered collection of per-frame analysis results and stream-level metadata.

    Attributes:
        video_path: Source video path when derived from a video file or VideoExtractionResult.
        fps: Frames per second of the source video stream, if available.
        total_video_frames: Total frames reported in the source video stream, if available.
        duration_seconds: Video duration in seconds, if available.
        interval_seconds: Frame extraction interval in seconds, if available.
        resolution: Video resolution as (width, height), if available.
        frames: Ordered list of AnalyzedFrame results matching frame sequence order.
        status_message: Human-readable summary of video frame analysis.
        summary: Structured counts summarizing analysis outcomes.
    """

    video_path: Optional[str] = None
    fps: Optional[float] = None
    total_video_frames: Optional[int] = None
    duration_seconds: Optional[float] = None
    interval_seconds: Optional[float] = None
    resolution: Optional[Tuple[int, int]] = None
    frames: List[AnalyzedFrame] = field(default_factory=list)
    status_message: str = ""
    summary: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_frames(self) -> int:
        """Return total number of frame slots processed."""
        return len(self.frames)

    @property
    def analyzed_count(self) -> int:
        """Return count of frames successfully analyzed."""
        return sum(1 for frame in self.frames if frame.is_analyzed)

    @property
    def failed_count(self) -> int:
        """Return count of frames that were missing, invalid, or failed analysis."""
        return sum(1 for frame in self.frames if not frame.is_analyzed)

    @property
    def gradcam_available(self) -> bool:
        """Return True if at least one frame produced a Grad-CAM heatmap."""
        return any(frame.gradcam_available for frame in self.frames)

    @property
    def attention_available(self) -> bool:
        """Return True if at least one frame produced an Attention Rollout explanation."""
        return any(frame.attention_available for frame in self.frames)

    @property
    def frame_numbers(self) -> List[Optional[int]]:
        """Return frame numbers in preserved sequence order."""
        return [frame.frame_number for frame in self.frames]

    @property
    def timestamps(self) -> List[Optional[float]]:
        """Return frame timestamps (in seconds) in preserved sequence order."""
        return [frame.timestamp_seconds for frame in self.frames]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the video frame analysis result to a JSON-serializable dictionary."""
        return {
            "video_path": self.video_path,
            "fps": self.fps,
            "total_video_frames": self.total_video_frames,
            "duration_seconds": self.duration_seconds,
            "interval_seconds": self.interval_seconds,
            "resolution": list(self.resolution) if self.resolution is not None else None,
            "total_frames": self.total_frames,
            "analyzed_count": self.analyzed_count,
            "failed_count": self.failed_count,
            "gradcam_available": self.gradcam_available,
            "attention_available": self.attention_available,
            "status_message": self.status_message,
            "summary": self.summary,
            "frames": [frame.to_dict() for frame in self.frames],
        }


class VideoFrameAnalyzer:
    """
    Analyzes extracted video frames using ImageInterpretabilityPipeline while
    preserving frame ordering, frame numbers, and timestamps.
    """

    def __init__(
        self,
        frame_extractor: Optional[VideoFrameExtractor] = None,
        image_pipeline: Optional[ImageInterpretabilityPipeline] = None,
        gradcam_engine: Optional[GradCAMEngine] = None,
        attention_rollout_engine: Optional[AttentionRolloutEngine] = None,
        image_preprocessor: Optional[ImagePreprocessor] = None,
    ) -> None:
        """
        Initialize the VideoFrameAnalyzer.

        Args:
            frame_extractor: Optional VideoFrameExtractor instance. Defaults to a standard extractor.
            image_pipeline: Optional preconfigured ImageInterpretabilityPipeline instance.
            gradcam_engine: Optional GradCAMEngine used when image_pipeline is not provided.
            attention_rollout_engine: Optional AttentionRolloutEngine used when image_pipeline is not provided.
            image_preprocessor: Optional ImagePreprocessor used when image_pipeline is not provided.
        """
        if image_pipeline is not None and any(
            arg is not None
            for arg in (gradcam_engine, attention_rollout_engine, image_preprocessor)
        ):
            raise ValueError(
                "Provide either image_pipeline or individual engine/preprocessor arguments, not both."
            )

        self.frame_extractor = frame_extractor or VideoFrameExtractor()
        self.image_pipeline = image_pipeline or ImageInterpretabilityPipeline(
            gradcam_engine=gradcam_engine,
            attention_rollout_engine=attention_rollout_engine,
            image_preprocessor=image_preprocessor,
        )

    def analyze_video(
        self,
        video_path: Union[str, Path],
        interval_seconds: Optional[float] = None,
        max_frames: Optional[int] = None,
        frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        target_class: Optional[int] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        align_to_original_resolution: bool = False,
    ) -> VideoFrameAnalysisResult:
        """
        Extract frames from a video file and analyze each frame with the image pipeline.

        Args:
            video_path: Path to the input video file.
            interval_seconds: Optional extraction interval override in seconds.
            max_frames: Optional maximum frame count override.
            frame_attention_matrices: Optional per-frame sequence of Transformer attention matrices.
            target_class: Optional target class index for Grad-CAM.
            grid_size: Optional (grid_h, grid_w) patch grid for Attention Rollout.
            align_to_original_resolution: If True, aligns heatmaps back to original frame dimensions.

        Returns:
            VideoFrameAnalysisResult containing ordered per-frame analyses and metadata.
        """
        self._validate_attention_sequence(frame_attention_matrices)
        extraction_result = self.frame_extractor.extract(
            video_path=video_path,
            interval_seconds=interval_seconds,
            max_frames=max_frames,
        )
        return self.analyze_extraction_result(
            extraction_result=extraction_result,
            frame_attention_matrices=frame_attention_matrices,
            target_class=target_class,
            grid_size=grid_size,
            align_to_original_resolution=align_to_original_resolution,
        )

    def analyze_extraction_result(
        self,
        extraction_result: VideoExtractionResult,
        frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        target_class: Optional[int] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        align_to_original_resolution: bool = False,
    ) -> VideoFrameAnalysisResult:
        """
        Analyze frames from an existing VideoExtractionResult.

        Args:
            extraction_result: Result produced by VideoFrameExtractor.
            frame_attention_matrices: Optional per-frame sequence of Transformer attention matrices.
            target_class: Optional target class index for Grad-CAM.
            grid_size: Optional (grid_h, grid_w) patch grid for Attention Rollout.
            align_to_original_resolution: If True, aligns heatmaps back to original frame dimensions.

        Returns:
            VideoFrameAnalysisResult preserving stream metadata, frame order, and timestamps.
        """
        if extraction_result is None:
            raise ValueError("extraction_result cannot be None.")
        if not isinstance(extraction_result, VideoExtractionResult):
            raise TypeError(
                f"extraction_result must be a VideoExtractionResult, got {type(extraction_result).__name__}."
            )
        if extraction_result.frames is None:
            raise ValueError("extraction_result.frames cannot be None.")
        if not isinstance(extraction_result.frames, Sequence) or isinstance(
            extraction_result.frames, (str, bytes)
        ):
            raise TypeError(
                "extraction_result.frames must be a sequence of ExtractedFrame objects."
            )

        self._validate_attention_sequence(frame_attention_matrices)

        return self._analyze_frame_sequence(
            frames=extraction_result.frames,
            frame_attention_matrices=frame_attention_matrices,
            target_class=target_class,
            grid_size=grid_size,
            align_to_original_resolution=align_to_original_resolution,
            stream_metadata={
                "video_path": extraction_result.video_path,
                "fps": extraction_result.fps,
                "total_video_frames": extraction_result.total_frames,
                "duration_seconds": extraction_result.duration_seconds,
                "interval_seconds": extraction_result.interval_seconds,
                "resolution": extraction_result.resolution,
            },
        )

    def analyze_frames(
        self,
        frames: Sequence[Optional[ExtractedFrame]],
        frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        target_class: Optional[int] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        align_to_original_resolution: bool = False,
    ) -> VideoFrameAnalysisResult:
        """
        Analyze a sequence of ExtractedFrame objects using ImageInterpretabilityPipeline.

        Args:
            frames: Ordered sequence of ExtractedFrame objects (None entries are isolated as missing).
            frame_attention_matrices: Optional per-frame sequence of Transformer attention matrices.
            target_class: Optional target class index for Grad-CAM.
            grid_size: Optional (grid_h, grid_w) patch grid for Attention Rollout.
            align_to_original_resolution: If True, aligns heatmaps back to original frame dimensions.

        Returns:
            VideoFrameAnalysisResult preserving frame order, frame numbers, and timestamps.
        """
        if frames is None:
            raise ValueError("frames cannot be None.")
        if not isinstance(frames, Sequence) or isinstance(frames, (str, bytes)):
            raise TypeError(
                f"frames must be a sequence of ExtractedFrame objects, got {type(frames).__name__}."
            )

        self._validate_attention_sequence(frame_attention_matrices)

        return self._analyze_frame_sequence(
            frames=frames,
            frame_attention_matrices=frame_attention_matrices,
            target_class=target_class,
            grid_size=grid_size,
            align_to_original_resolution=align_to_original_resolution,
            stream_metadata={},
        )

    def _analyze_frame_sequence(
        self,
        frames: Sequence[Optional[ExtractedFrame]],
        frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]],
        target_class: Optional[int],
        grid_size: Optional[Tuple[int, int]],
        align_to_original_resolution: bool,
        stream_metadata: Dict[str, Any],
    ) -> VideoFrameAnalysisResult:
        if len(frames) == 0:
            return VideoFrameAnalysisResult(
                video_path=stream_metadata.get("video_path"),
                fps=stream_metadata.get("fps"),
                total_video_frames=stream_metadata.get("total_video_frames"),
                duration_seconds=stream_metadata.get("duration_seconds"),
                interval_seconds=stream_metadata.get("interval_seconds"),
                resolution=stream_metadata.get("resolution"),
                frames=[],
                status_message="No frames available for analysis.",
                summary={
                    "total_frames": 0,
                    "analyzed_count": 0,
                    "missing_count": 0,
                    "invalid_count": 0,
                    "error_count": 0,
                    "gradcam_generated_count": 0,
                    "attention_generated_count": 0,
                    "technique_error_count": 0,
                },
            )

        analyzed_frames: List[AnalyzedFrame] = []

        for idx, frame in enumerate(frames):
            attn_matrices = (
                frame_attention_matrices[idx]
                if frame_attention_matrices is not None and idx < len(frame_attention_matrices)
                else None
            )

            analyzed = self._analyze_single_frame(
                position=idx,
                frame=frame,
                attention_matrices=attn_matrices,
                target_class=target_class,
                grid_size=grid_size,
                align_to_original_resolution=align_to_original_resolution,
            )
            analyzed_frames.append(analyzed)

        total_frames = len(analyzed_frames)
        analyzed_count = sum(1 for item in analyzed_frames if item.is_analyzed)
        missing_count = sum(1 for item in analyzed_frames if item.status == "missing")
        invalid_count = sum(1 for item in analyzed_frames if item.status == "invalid")
        error_count = sum(1 for item in analyzed_frames if item.status == "error")
        gradcam_count = sum(1 for item in analyzed_frames if item.gradcam_available)
        attention_count = sum(1 for item in analyzed_frames if item.attention_available)
        technique_error_count = sum(
            1
            for item in analyzed_frames
            if item.explanation is not None
            and (
                item.explanation.gradcam_status.startswith("error")
                or item.explanation.attention_status.startswith("error")
            )
        )

        status_parts = [f"Analyzed {analyzed_count}/{total_frames} frames."]
        if gradcam_count > 0:
            status_parts.append(f"Grad-CAM generated for {gradcam_count}/{total_frames} frames.")
        else:
            status_parts.append("Grad-CAM: unavailable across analyzed frames.")

        if attention_count > 0:
            status_parts.append(
                f"Attention Rollout generated for {attention_count}/{total_frames} frames."
            )
        else:
            status_parts.append("Attention Rollout: unavailable across analyzed frames.")

        if missing_count or invalid_count or error_count:
            status_parts.append(
                f"Issues: {missing_count} missing, {invalid_count} invalid, {error_count} error."
            )

        summary = {
            "total_frames": total_frames,
            "analyzed_count": analyzed_count,
            "missing_count": missing_count,
            "invalid_count": invalid_count,
            "error_count": error_count,
            "gradcam_generated_count": gradcam_count,
            "attention_generated_count": attention_count,
            "technique_error_count": technique_error_count,
        }

        return VideoFrameAnalysisResult(
            video_path=stream_metadata.get("video_path"),
            fps=stream_metadata.get("fps"),
            total_video_frames=stream_metadata.get("total_video_frames"),
            duration_seconds=stream_metadata.get("duration_seconds"),
            interval_seconds=stream_metadata.get("interval_seconds"),
            resolution=stream_metadata.get("resolution"),
            frames=analyzed_frames,
            status_message=" ".join(status_parts),
            summary=summary,
        )

    def _analyze_single_frame(
        self,
        position: int,
        frame: Optional[ExtractedFrame],
        attention_matrices: Optional[Sequence[Any]],
        target_class: Optional[int],
        grid_size: Optional[Tuple[int, int]],
        align_to_original_resolution: bool,
    ) -> AnalyzedFrame:
        if frame is None:
            return AnalyzedFrame(
                frame_number=None,
                timestamp_seconds=None,
                status="missing",
                error=f"Missing frame at position {position}: frame is None.",
            )

        if not isinstance(frame, ExtractedFrame):
            return AnalyzedFrame(
                frame_number=None,
                timestamp_seconds=None,
                status="invalid",
                error=(
                    f"Invalid frame at position {position}: expected ExtractedFrame, "
                    f"got {type(frame).__name__}."
                ),
            )

        valid_meta, meta_error, safe_frame_num, safe_timestamp = self._validate_frame_metadata(
            position, frame
        )
        raw_w = frame.width if isinstance(frame.width, int) and not isinstance(frame.width, bool) else None
        raw_h = frame.height if isinstance(frame.height, int) and not isinstance(frame.height, bool) else None

        if not valid_meta:
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=raw_w,
                height=raw_h,
                status="invalid",
                error=meta_error,
            )

        image = frame.image
        if image is None:
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=raw_w,
                height=raw_h,
                status="missing",
                error=f"Missing image data for frame {safe_frame_num} at position {position}.",
            )

        if not isinstance(image, np.ndarray):
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=raw_w,
                height=raw_h,
                status="invalid",
                error=(
                    f"Invalid image data for frame {safe_frame_num}: expected numpy.ndarray, "
                    f"got {type(image).__name__}."
                ),
            )

        if image.size == 0:
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=raw_w,
                height=raw_h,
                status="missing",
                error=f"Empty image array for frame {safe_frame_num} at position {position}.",
            )

        if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=raw_w,
                height=raw_h,
                status="invalid",
                error=(
                    f"Invalid image shape for frame {safe_frame_num}: expected (H, W, 3), "
                    f"got {image.shape}."
                ),
            )

        frame_h, frame_w = int(image.shape[0]), int(image.shape[1])

        if not np.issubdtype(image.dtype, np.number) or not np.all(np.isfinite(image)):
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=frame_w,
                height=frame_h,
                status="invalid",
                error=f"Image for frame {safe_frame_num} contains invalid or non-finite values.",
            )

        if image.dtype != np.uint8:
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=frame_w,
                height=frame_h,
                status="invalid",
                error=(
                    f"Invalid image dtype for frame {safe_frame_num}: expected uint8 RGB, "
                    f"got {image.dtype}."
                ),
            )

        try:
            explanation = self.image_pipeline.process_image(
                image_input=image,
                attention_matrices=attention_matrices,
                target_class=target_class,
                grid_size=grid_size,
                align_to_original_resolution=align_to_original_resolution,
            )
        except Exception as exc:
            logger.warning(
                "Analysis failed for frame %s (timestamp=%ss): %s",
                safe_frame_num,
                safe_timestamp,
                exc,
            )
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=frame_w,
                height=frame_h,
                explanation=None,
                status="error",
                error=f"Analysis failed for frame {safe_frame_num}: {exc}",
            )

        if explanation.error is not None:
            return AnalyzedFrame(
                frame_number=safe_frame_num,
                timestamp_seconds=safe_timestamp,
                width=frame_w,
                height=frame_h,
                explanation=explanation,
                status="error",
                error=explanation.error,
            )

        return AnalyzedFrame(
            frame_number=safe_frame_num,
            timestamp_seconds=safe_timestamp,
            width=frame_w,
            height=frame_h,
            explanation=explanation,
            status="analyzed",
            error=None,
        )

    @staticmethod
    def _validate_frame_metadata(
        position: int, frame: ExtractedFrame
    ) -> Tuple[bool, Optional[str], Optional[int], Optional[float]]:
        frame_num = frame.frame_number
        timestamp = frame.timestamp_seconds

        valid_num = (
            isinstance(frame_num, int)
            and not isinstance(frame_num, bool)
            and frame_num >= 0
        )
        valid_ts = (
            isinstance(timestamp, (int, float))
            and not isinstance(timestamp, bool)
            and math.isfinite(float(timestamp))
            and float(timestamp) >= 0.0
        )

        safe_num = frame_num if valid_num else None
        safe_ts = float(timestamp) if valid_ts else None

        if not valid_num:
            return (
                False,
                f"Invalid frame_number at position {position}: {frame_num!r}.",
                safe_num,
                safe_ts,
            )
        if not valid_ts:
            return (
                False,
                f"Invalid timestamp_seconds for frame {safe_num}: {timestamp!r}.",
                safe_num,
                safe_ts,
            )

        return True, None, safe_num, safe_ts

    @staticmethod
    def _validate_attention_sequence(
        frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]],
    ) -> None:
        if frame_attention_matrices is None:
            return
        if not isinstance(frame_attention_matrices, Sequence) or isinstance(
            frame_attention_matrices, (str, bytes)
        ):
            raise TypeError(
                "frame_attention_matrices must be a sequence of per-frame attention matrices or None, "
                f"got {type(frame_attention_matrices).__name__}."
            )


def analyze_video_frames(
    video_or_frames: Union[str, Path, VideoExtractionResult, Sequence[Optional[ExtractedFrame]]],
    interval_seconds: Optional[float] = None,
    max_frames: Optional[int] = None,
    frame_extractor: Optional[VideoFrameExtractor] = None,
    image_pipeline: Optional[ImageInterpretabilityPipeline] = None,
    gradcam_engine: Optional[GradCAMEngine] = None,
    attention_rollout_engine: Optional[AttentionRolloutEngine] = None,
    image_preprocessor: Optional[ImagePreprocessor] = None,
    frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]] = None,
    target_class: Optional[int] = None,
    grid_size: Optional[Tuple[int, int]] = None,
    align_to_original_resolution: bool = False,
) -> VideoFrameAnalysisResult:
    """
    Convenience function to analyze extracted video frames using TruthLens's
    video frame extractor and image interpretability pipeline.

    Args:
        video_or_frames: Video file path, VideoExtractionResult, or sequence of ExtractedFrame objects.
        interval_seconds: Optional extraction interval in seconds (used when input is a video path).
        max_frames: Optional maximum number of frames to extract (used when input is a video path).
        frame_extractor: Optional VideoFrameExtractor instance.
        image_pipeline: Optional ImageInterpretabilityPipeline instance.
        gradcam_engine: Optional GradCAMEngine instance.
        attention_rollout_engine: Optional AttentionRolloutEngine instance.
        image_preprocessor: Optional ImagePreprocessor instance.
        frame_attention_matrices: Optional per-frame sequence of Transformer attention matrices.
        target_class: Optional target class index for Grad-CAM.
        grid_size: Optional (grid_h, grid_w) patch grid for Attention Rollout.
        align_to_original_resolution: If True, aligns heatmaps back to original frame dimensions.

    Returns:
        VideoFrameAnalysisResult containing ordered per-frame analyses and metadata.
    """
    if video_or_frames is None:
        raise ValueError("video_or_frames cannot be None.")

    analyzer = VideoFrameAnalyzer(
        frame_extractor=frame_extractor,
        image_pipeline=image_pipeline,
        gradcam_engine=gradcam_engine,
        attention_rollout_engine=attention_rollout_engine,
        image_preprocessor=image_preprocessor,
    )

    if isinstance(video_or_frames, (str, Path)):
        return analyzer.analyze_video(
            video_path=video_or_frames,
            interval_seconds=interval_seconds,
            max_frames=max_frames,
            frame_attention_matrices=frame_attention_matrices,
            target_class=target_class,
            grid_size=grid_size,
            align_to_original_resolution=align_to_original_resolution,
        )

    if isinstance(video_or_frames, VideoExtractionResult):
        return analyzer.analyze_extraction_result(
            extraction_result=video_or_frames,
            frame_attention_matrices=frame_attention_matrices,
            target_class=target_class,
            grid_size=grid_size,
            align_to_original_resolution=align_to_original_resolution,
        )

    if isinstance(video_or_frames, Sequence) and not isinstance(video_or_frames, (str, bytes)):
        return analyzer.analyze_frames(
            frames=video_or_frames,
            frame_attention_matrices=frame_attention_matrices,
            target_class=target_class,
            grid_size=grid_size,
            align_to_original_resolution=align_to_original_resolution,
        )

    raise TypeError(
        "video_or_frames must be a video path (str or Path), VideoExtractionResult, "
        f"or sequence of ExtractedFrame objects, got {type(video_or_frames).__name__}."
    )
