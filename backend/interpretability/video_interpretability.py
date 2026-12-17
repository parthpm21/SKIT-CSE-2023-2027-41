"""
TruthLens - Video Interpretability Integration
Author: TruthLens Development Team
User Story 3: Interpretability Support (Part 5 - Video Interpretability Integration)

This module connects Part 3 (VideoFrameExtractor) and Part 4 (VideoFrameAnalyzer),
reusing Part 1 (Grad-CAM / Attention Rollout) and Part 2 (ImageInterpretabilityPipeline),
into one complete end-to-end video interpretability pipeline.

Workflow:
1. Validate and extract ordered RGB video frames using VideoFrameExtractor (Part 3),
   preserving frame numbers, timestamps, and stream metadata.
2. Analyze extracted frames in chronological order via VideoFrameAnalyzer (Part 4) and
   ImageInterpretabilityPipeline (Part 2), reusing Grad-CAM and Attention Rollout (Part 1).
3. Isolate per-frame or per-technique failures so remaining frames continue processing.
4. Handle invalid videos, extraction failures, empty frame extractions, and unavailable
   models honestly and consistently without generating fake heatmaps or results.
5. Return a structured, JSON-serializable VideoInterpretabilityResult.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from backend.data.image_preprocessor import ImagePreprocessor
from backend.interpretability.attention_rollout import AttentionRolloutEngine
from backend.interpretability.gradcam import GradCAMEngine
from backend.interpretability.image_integration import ImageInterpretabilityPipeline
from backend.interpretability.video_frame_analyzer import (
    AnalyzedFrame,
    VideoFrameAnalysisResult,
    VideoFrameAnalyzer,
)
from backend.interpretability.video_frame_extractor import (
    VideoExtractionResult,
    VideoFrameExtractor,
)

logger = logging.getLogger(__name__)


@dataclass
class VideoInterpretabilityResult:
    """
    Complete end-to-end video interpretability output combining Part 3 extraction
    metadata, Part 4 per-frame interpretability analysis, and structured error reporting.

    Attributes:
        video_path: Path to the analyzed video file, if available.
        success: True when the pipeline completed with at least one analyzed frame.
        status: High-level pipeline outcome ("completed", "partial", "empty", "failed", or "error").
        fps: Frames per second of the source video stream, if known.
        total_video_frames: Total frames reported in the source video stream, if known.
        duration_seconds: Video duration in seconds, if known.
        interval_seconds: Frame extraction interval in seconds, if known.
        resolution: Video frame resolution as (width, height), if known.
        extracted_count: Number of frames extracted by VideoFrameExtractor.
        frames: Ordered list of AnalyzedFrame results preserving sequence, frame numbers, and timestamps.
        gradcam_available: True if at least one frame produced a valid Grad-CAM heatmap.
        attention_available: True if at least one frame produced an Attention Rollout explanation.
        gradcam_status: Summary status for Grad-CAM across the video.
        attention_status: Summary status for Attention Rollout across the video.
        error: Top-level error message when video extraction or overall analysis fails.
        errors: Structured list of extraction, frame-level, or technique-level error records.
        status_message: Human-readable summary of pipeline execution and method availability.
        summary: Structured counts and availability flags.
        extraction_result: Underlying Part 3 VideoExtractionResult, if extraction succeeded.
        analysis_result: Underlying Part 4 VideoFrameAnalysisResult, if analysis ran.
    """

    video_path: Optional[str] = None
    success: bool = False
    status: str = "error"
    fps: Optional[float] = None
    total_video_frames: Optional[int] = None
    duration_seconds: Optional[float] = None
    interval_seconds: Optional[float] = None
    resolution: Optional[Tuple[int, int]] = None
    extracted_count: int = 0
    frames: List[AnalyzedFrame] = field(default_factory=list)
    gradcam_available: bool = False
    attention_available: bool = False
    gradcam_status: str = "unavailable"
    attention_status: str = "unavailable"
    error: Optional[str] = None
    errors: List[Dict[str, Any]] = field(default_factory=list)
    status_message: str = ""
    summary: Dict[str, Any] = field(default_factory=dict)
    extraction_result: Optional[VideoExtractionResult] = None
    analysis_result: Optional[VideoFrameAnalysisResult] = None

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
    def has_errors(self) -> bool:
        """Return True if any video-level, frame-level, or technique-level errors occurred."""
        return self.error is not None or len(self.errors) > 0

    @property
    def frame_numbers(self) -> List[Optional[int]]:
        """Return frame numbers in preserved chronological order."""
        return [frame.frame_number for frame in self.frames]

    @property
    def timestamps(self) -> List[Optional[float]]:
        """Return frame timestamps (in seconds) in preserved chronological order."""
        return [frame.timestamp_seconds for frame in self.frames]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the integrated video interpretability result to a JSON-serializable dict."""
        return {
            "video_path": self.video_path,
            "success": self.success,
            "status": self.status,
            "fps": self.fps,
            "total_video_frames": self.total_video_frames,
            "duration_seconds": self.duration_seconds,
            "interval_seconds": self.interval_seconds,
            "resolution": list(self.resolution) if self.resolution is not None else None,
            "extracted_count": self.extracted_count,
            "total_frames": self.total_frames,
            "analyzed_count": self.analyzed_count,
            "failed_count": self.failed_count,
            "gradcam_available": self.gradcam_available,
            "attention_available": self.attention_available,
            "gradcam_status": self.gradcam_status,
            "attention_status": self.attention_status,
            "has_errors": self.has_errors,
            "error": self.error,
            "errors": self.errors,
            "status_message": self.status_message,
            "summary": self.summary,
            "frames": [frame.to_dict() for frame in self.frames],
        }


class VideoInterpretabilityIntegration:
    """
    End-to-end integration pipeline connecting Part 3 (VideoFrameExtractor)
    with Part 4 (VideoFrameAnalyzer) and existing Grad-CAM / Attention Rollout engines.
    """

    def __init__(
        self,
        frame_extractor: Optional[VideoFrameExtractor] = None,
        frame_analyzer: Optional[VideoFrameAnalyzer] = None,
        image_pipeline: Optional[ImageInterpretabilityPipeline] = None,
        gradcam_engine: Optional[GradCAMEngine] = None,
        attention_rollout_engine: Optional[AttentionRolloutEngine] = None,
        image_preprocessor: Optional[ImagePreprocessor] = None,
    ) -> None:
        """
        Initialize the VideoInterpretabilityIntegration pipeline.

        Args:
            frame_extractor: Optional Part 3 VideoFrameExtractor instance.
            frame_analyzer: Optional Part 4 VideoFrameAnalyzer instance.
            image_pipeline: Optional Part 2 ImageInterpretabilityPipeline used when
                frame_analyzer is not provided.
            gradcam_engine: Optional GradCAMEngine used when frame_analyzer and
                image_pipeline are not provided.
            attention_rollout_engine: Optional AttentionRolloutEngine used when
                frame_analyzer and image_pipeline are not provided.
            image_preprocessor: Optional ImagePreprocessor used when frame_analyzer
                and image_pipeline are not provided.
        """
        if frame_analyzer is not None and any(
            arg is not None
            for arg in (image_pipeline, gradcam_engine, attention_rollout_engine, image_preprocessor)
        ):
            raise ValueError(
                "Provide either frame_analyzer or image_pipeline/engine/preprocessor arguments, not both."
            )

        if frame_extractor is not None:
            self.frame_extractor = frame_extractor
        elif frame_analyzer is not None:
            self.frame_extractor = getattr(frame_analyzer, "frame_extractor", None) or VideoFrameExtractor()
        else:
            self.frame_extractor = VideoFrameExtractor()

        self.frame_analyzer = frame_analyzer or VideoFrameAnalyzer(
            frame_extractor=self.frame_extractor,
            image_pipeline=image_pipeline,
            gradcam_engine=gradcam_engine,
            attention_rollout_engine=attention_rollout_engine,
            image_preprocessor=image_preprocessor,
        )

    def process_video(
        self,
        video_path: Union[str, Path],
        interval_seconds: Optional[float] = None,
        max_frames: Optional[int] = None,
        frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        target_class: Optional[int] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        align_to_original_resolution: bool = False,
        raise_on_error: bool = False,
    ) -> VideoInterpretabilityResult:
        """
        Run the complete video interpretability pipeline on a video file:
        extract ordered frames (Part 3) and analyze each frame (Part 4).

        Args:
            video_path: Path to the input video file.
            interval_seconds: Optional frame extraction interval override in seconds.
            max_frames: Optional maximum frame count override.
            frame_attention_matrices: Optional per-frame sequence of Transformer attention matrices.
            target_class: Optional target class index for Grad-CAM.
            grid_size: Optional (grid_h, grid_w) patch grid for Attention Rollout.
            align_to_original_resolution: If True, aligns heatmaps back to original frame size.
            raise_on_error: If True, re-raises extraction or top-level validation errors instead
                of returning an error VideoInterpretabilityResult.

        Returns:
            VideoInterpretabilityResult with ordered frame analyses, method statuses, and errors.
        """
        safe_video_path = str(video_path) if isinstance(video_path, (str, Path)) else None
        image_pipeline = getattr(self.frame_analyzer, "image_pipeline", None)
        gradcam_ready = self._is_engine_available(getattr(image_pipeline, "gradcam_engine", None))
        attention_ready = self._is_engine_available(
            getattr(image_pipeline, "attention_rollout_engine", None)
        )

        # Validate per-frame attention sequence shape before extraction
        try:
            self.frame_analyzer._validate_attention_sequence(frame_attention_matrices)
        except Exception as exc:
            if raise_on_error:
                raise
            return self._build_failure_result(
                video_path=safe_video_path,
                stage="validation",
                exc=exc,
                gradcam_ready=gradcam_ready,
                attention_ready=attention_ready,
            )

        # Step 1: Extract ordered frames using Part 3 VideoFrameExtractor
        try:
            extraction_result = self.frame_extractor.extract(
                video_path=video_path,
                interval_seconds=interval_seconds,
                max_frames=max_frames,
            )
            if extraction_result is None or not isinstance(extraction_result, VideoExtractionResult):
                raise TypeError(
                    "VideoFrameExtractor.extract() must return a VideoExtractionResult, "
                    f"got {type(extraction_result).__name__}."
                )
        except Exception as exc:
            logger.warning("Video frame extraction failed for %r: %s", safe_video_path, exc)
            if raise_on_error:
                raise
            return self._build_failure_result(
                video_path=safe_video_path,
                stage="extraction",
                exc=exc,
                gradcam_ready=gradcam_ready,
                attention_ready=attention_ready,
            )

        # Step 2: Analyze extracted frames in chronological order using Part 4 VideoFrameAnalyzer
        try:
            analysis_result = self.frame_analyzer.analyze_extraction_result(
                extraction_result=extraction_result,
                frame_attention_matrices=frame_attention_matrices,
                target_class=target_class,
                grid_size=grid_size,
                align_to_original_resolution=align_to_original_resolution,
            )
        except Exception as exc:
            logger.warning("Video frame analysis failed for %r: %s", extraction_result.video_path, exc)
            if raise_on_error:
                raise
            return self._build_failure_result(
                video_path=extraction_result.video_path,
                stage="analysis",
                exc=exc,
                gradcam_ready=gradcam_ready,
                attention_ready=attention_ready,
                extraction_result=extraction_result,
            )

        return self._build_integrated_result(
            extraction_result=extraction_result,
            analysis_result=analysis_result,
            gradcam_ready=gradcam_ready,
            attention_ready=attention_ready,
            has_explicit_attention=frame_attention_matrices is not None,
        )

    def _build_integrated_result(
        self,
        extraction_result: VideoExtractionResult,
        analysis_result: VideoFrameAnalysisResult,
        gradcam_ready: bool,
        attention_ready: bool,
        has_explicit_attention: bool,
    ) -> VideoInterpretabilityResult:
        frames = analysis_result.frames
        errors = self._collect_frame_errors(frames)

        gradcam_status = self._resolve_gradcam_status(frames, gradcam_ready)
        attention_status = self._resolve_attention_status(
            frames, attention_ready, has_explicit_attention
        )

        if extraction_result.extracted_count == 0 or analysis_result.total_frames == 0:
            empty_msg = "No frames were extracted from the video."
            errors.append(
                {
                    "stage": "extraction",
                    "frame_number": None,
                    "timestamp_seconds": None,
                    "status": "empty",
                    "message": empty_msg,
                }
            )
            summary = {
                **analysis_result.summary,
                "extracted_count": extraction_result.extracted_count,
                "gradcam_engine_available": gradcam_ready,
                "attention_engine_available": attention_ready,
                "error_record_count": len(errors),
            }
            return VideoInterpretabilityResult(
                video_path=extraction_result.video_path,
                success=False,
                status="empty",
                fps=extraction_result.fps,
                total_video_frames=extraction_result.total_frames,
                duration_seconds=extraction_result.duration_seconds,
                interval_seconds=extraction_result.interval_seconds,
                resolution=extraction_result.resolution,
                extracted_count=0,
                frames=[],
                gradcam_available=False,
                attention_available=False,
                gradcam_status=gradcam_status,
                attention_status=attention_status,
                error=empty_msg,
                errors=errors,
                status_message=empty_msg,
                summary=summary,
                extraction_result=extraction_result,
                analysis_result=analysis_result,
            )

        analyzed_count = analysis_result.analyzed_count
        failed_count = analysis_result.failed_count

        if analyzed_count == 0:
            status = "failed"
            success = False
            top_error: Optional[str] = "All extracted frames failed analysis."
        elif failed_count > 0 or len(errors) > 0:
            status = "partial"
            success = True
            top_error = None
        else:
            status = "completed"
            success = True
            top_error = None

        summary = {
            **analysis_result.summary,
            "extracted_count": extraction_result.extracted_count,
            "gradcam_engine_available": gradcam_ready,
            "attention_engine_available": attention_ready,
            "error_record_count": len(errors),
        }

        return VideoInterpretabilityResult(
            video_path=extraction_result.video_path,
            success=success,
            status=status,
            fps=extraction_result.fps,
            total_video_frames=extraction_result.total_frames,
            duration_seconds=extraction_result.duration_seconds,
            interval_seconds=extraction_result.interval_seconds,
            resolution=extraction_result.resolution,
            extracted_count=extraction_result.extracted_count,
            frames=frames,
            gradcam_available=analysis_result.gradcam_available,
            attention_available=analysis_result.attention_available,
            gradcam_status=gradcam_status,
            attention_status=attention_status,
            error=top_error,
            errors=errors,
            status_message=analysis_result.status_message,
            summary=summary,
            extraction_result=extraction_result,
            analysis_result=analysis_result,
        )

    @staticmethod
    def _build_failure_result(
        video_path: Optional[str],
        stage: str,
        exc: Exception,
        gradcam_ready: bool,
        attention_ready: bool,
        extraction_result: Optional[VideoExtractionResult] = None,
    ) -> VideoInterpretabilityResult:
        err_msg = str(exc) or type(exc).__name__
        errors = [
            {
                "stage": stage,
                "frame_number": None,
                "timestamp_seconds": None,
                "status": "error",
                "error_type": type(exc).__name__,
                "message": err_msg,
            }
        ]
        gradcam_status = (
            "unavailable: no compatible model/target layer loaded in TruthLens"
            if not gradcam_ready
            else "skipped"
        )
        attention_status = (
            "unavailable: no compatible Transformer model or attention matrices available"
            if not attention_ready
            else "skipped"
        )
        summary = {
            "extracted_count": extraction_result.extracted_count if extraction_result else 0,
            "total_frames": 0,
            "analyzed_count": 0,
            "missing_count": 0,
            "invalid_count": 0,
            "error_count": 1,
            "gradcam_generated_count": 0,
            "attention_generated_count": 0,
            "technique_error_count": 0,
            "gradcam_engine_available": gradcam_ready,
            "attention_engine_available": attention_ready,
            "error_record_count": len(errors),
        }
        return VideoInterpretabilityResult(
            video_path=video_path,
            success=False,
            status="error",
            fps=extraction_result.fps if extraction_result else None,
            total_video_frames=extraction_result.total_frames if extraction_result else None,
            duration_seconds=extraction_result.duration_seconds if extraction_result else None,
            interval_seconds=extraction_result.interval_seconds if extraction_result else None,
            resolution=extraction_result.resolution if extraction_result else None,
            extracted_count=extraction_result.extracted_count if extraction_result else 0,
            frames=[],
            gradcam_available=False,
            attention_available=False,
            gradcam_status=gradcam_status,
            attention_status=attention_status,
            error=err_msg,
            errors=errors,
            status_message=f"Video interpretability {stage} failed: {err_msg}",
            summary=summary,
            extraction_result=extraction_result,
            analysis_result=None,
        )

    @staticmethod
    def _collect_frame_errors(frames: Sequence[AnalyzedFrame]) -> List[Dict[str, Any]]:
        errors: List[Dict[str, Any]] = []
        for frame in frames:
            if not frame.is_analyzed:
                errors.append(
                    {
                        "stage": "frame_analysis",
                        "frame_number": frame.frame_number,
                        "timestamp_seconds": frame.timestamp_seconds,
                        "status": frame.status,
                        "message": frame.error or "Frame analysis failed.",
                    }
                )
                continue

            if frame.explanation is None:
                continue

            if frame.explanation.gradcam_status.startswith("error"):
                errors.append(
                    {
                        "stage": "gradcam",
                        "frame_number": frame.frame_number,
                        "timestamp_seconds": frame.timestamp_seconds,
                        "status": "error",
                        "message": frame.explanation.gradcam_status,
                    }
                )

            if frame.explanation.attention_status.startswith("error"):
                errors.append(
                    {
                        "stage": "attention_rollout",
                        "frame_number": frame.frame_number,
                        "timestamp_seconds": frame.timestamp_seconds,
                        "status": "error",
                        "message": frame.explanation.attention_status,
                    }
                )

        return errors

    @staticmethod
    def _resolve_gradcam_status(frames: Sequence[AnalyzedFrame], gradcam_ready: bool) -> str:
        if not frames:
            return (
                "unavailable: no compatible model/target layer loaded in TruthLens"
                if not gradcam_ready
                else "skipped"
            )

        generated = sum(1 for frame in frames if frame.gradcam_available)
        if generated == len(frames):
            return "generated"
        if generated > 0:
            return "partial"

        for frame in frames:
            if frame.explanation is not None and frame.explanation.gradcam_status.startswith("error"):
                return frame.explanation.gradcam_status

        if not gradcam_ready:
            return "unavailable: no compatible model/target layer loaded in TruthLens"
        return "unavailable"

    @staticmethod
    def _resolve_attention_status(
        frames: Sequence[AnalyzedFrame],
        attention_ready: bool,
        has_explicit_attention: bool,
    ) -> str:
        if not frames:
            if not attention_ready and not has_explicit_attention:
                return "unavailable: no compatible Transformer model or attention matrices available"
            return "skipped"

        generated = sum(1 for frame in frames if frame.attention_available)
        if generated == len(frames):
            return "generated"
        if generated > 0:
            return "partial"

        for frame in frames:
            if frame.explanation is not None and frame.explanation.attention_status.startswith("error"):
                return frame.explanation.attention_status

        if not attention_ready and not has_explicit_attention:
            return "unavailable: no compatible Transformer model or attention matrices available"
        return "unavailable"

    @staticmethod
    def _is_engine_available(engine: Optional[Any]) -> bool:
        if engine is None:
            return False
        try:
            return bool(engine.is_available())
        except Exception:
            return False


def explain_video(
    video_path: Union[str, Path],
    interval_seconds: Optional[float] = None,
    max_frames: Optional[int] = None,
    frame_extractor: Optional[VideoFrameExtractor] = None,
    frame_analyzer: Optional[VideoFrameAnalyzer] = None,
    image_pipeline: Optional[ImageInterpretabilityPipeline] = None,
    gradcam_engine: Optional[GradCAMEngine] = None,
    attention_rollout_engine: Optional[AttentionRolloutEngine] = None,
    image_preprocessor: Optional[ImagePreprocessor] = None,
    frame_attention_matrices: Optional[Sequence[Optional[Sequence[Any]]]] = None,
    target_class: Optional[int] = None,
    grid_size: Optional[Tuple[int, int]] = None,
    align_to_original_resolution: bool = False,
    raise_on_error: bool = False,
) -> VideoInterpretabilityResult:
    """
    Convenience function to run the complete Part 5 video interpretability pipeline:
    extract frames from a video (Part 3) and analyze each frame with Grad-CAM and
    Attention Rollout (Parts 1, 2, and 4).

    Args:
        video_path: Path to the input video file.
        interval_seconds: Optional extraction interval override in seconds.
        max_frames: Optional maximum number of frames to extract.
        frame_extractor: Optional VideoFrameExtractor instance.
        frame_analyzer: Optional VideoFrameAnalyzer instance.
        image_pipeline: Optional ImageInterpretabilityPipeline instance.
        gradcam_engine: Optional GradCAMEngine instance.
        attention_rollout_engine: Optional AttentionRolloutEngine instance.
        image_preprocessor: Optional ImagePreprocessor instance.
        frame_attention_matrices: Optional per-frame sequence of Transformer attention matrices.
        target_class: Optional target class index for Grad-CAM.
        grid_size: Optional (grid_h, grid_w) patch grid for Attention Rollout.
        align_to_original_resolution: If True, aligns heatmaps back to original frame dimensions.
        raise_on_error: If True, raises extraction/validation exceptions instead of returning an error result.

    Returns:
        VideoInterpretabilityResult containing frame-level analysis, timestamps, and error info.
    """
    pipeline = VideoInterpretabilityIntegration(
        frame_extractor=frame_extractor,
        frame_analyzer=frame_analyzer,
        image_pipeline=image_pipeline,
        gradcam_engine=gradcam_engine,
        attention_rollout_engine=attention_rollout_engine,
        image_preprocessor=image_preprocessor,
    )
    return pipeline.process_video(
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames,
        frame_attention_matrices=frame_attention_matrices,
        target_class=target_class,
        grid_size=grid_size,
        align_to_original_resolution=align_to_original_resolution,
        raise_on_error=raise_on_error,
    )
