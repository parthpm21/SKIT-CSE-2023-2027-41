"""
TruthLens - Trust Score Engine (User Story 3 - Part 6)

Provides an evidence-gated, modular Trust Score Engine that consumes existing
TruthLens interpretability outputs without duplicating analysis:
- ImageExplanation (Part 2 - image_integration.py)
- VideoFrameAnalysisResult (Part 4 - video_frame_analyzer.py)
- VideoInterpretabilityResult (Part 5 - video_interpretability.py)

Current Status (Deferred Scoring Methodology):
----------------------------------------------
No trained detection model or approved numeric scoring formula / verdict
thresholds are currently defined in the TruthLens repository. Accordingly,
this engine strictly enforces truthful, evidence-gated reporting:
- `trust_score` is always `None` (never random, fabricated, or arbitrary).
- `verdict` is always `"inconclusive"` (no unapproved 70/40 thresholds or
  `"likely_authentic"` / `"potentially_manipulated"` labels).
- `status` is `"insufficient_evidence"` when valid analysis completes without
  an approved detection model scoring pipeline, `"scoring_deferred"` if raw
  prediction payloads are attached purely as informational data, and
  `"failed"` / `"error"` when analysis failed or no usable frames exist.
- EXIF metadata, noise residuals, Grad-CAM, and Attention Rollout are reported
  as informational evidence / availability flags only and are NEVER treated as
  proof of authenticity or manipulation.

Documented Future Proposal (NOT ACTIVE):
----------------------------------------
Once a calibrated ML detection model and approved scoring specification are
integrated, a candidate baseline would map normalized model authenticity
probability p in [0.0, 1.0] to [0, 100] (e.g., round(p * 100, 2) for images,
and the arithmetic mean across validly scored frames for videos alongside
frame coverage). This proposal is documented here for review only and is NOT
implemented or activated in this module.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from backend.interpretability.image_integration import ImageExplanation
from backend.interpretability.video_frame_analyzer import (
    AnalyzedFrame,
    VideoFrameAnalysisResult,
)
from backend.interpretability.video_interpretability import VideoInterpretabilityResult

logger = logging.getLogger(__name__)

DEFAULT_SCORE_RANGE: Tuple[int, int] = (0, 100)
VERDICT_INCONCLUSIVE = "inconclusive"


def _to_json_safe(value: Any) -> Any:
    """Recursively convert values into strictly JSON-serializable primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, np.generic):
        py_val = value.item()
        if isinstance(py_val, float) and not math.isfinite(py_val):
            return None
        return py_val

    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())

    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]

    if hasattr(value, "item") and callable(value.item):
        try:
            return _to_json_safe(value.item())
        except Exception:
            return str(value)

    return str(value)


def _normalize_status_text(status: Optional[str], default: str = "unavailable") -> str:
    """Return a clean non-empty status string."""
    if isinstance(status, str) and status.strip():
        return status.strip()
    return default


def _build_method_warnings(
    gradcam_available: bool,
    gradcam_status: str,
    attention_available: bool,
    attention_status: str,
) -> List[str]:
    """Generate neutral warnings explaining interpretability availability."""
    warnings: List[str] = []
    if not gradcam_available:
        warnings.append(
            f"Grad-CAM is not available ({gradcam_status}). "
            "This does not indicate that the media is authentic or manipulated."
        )
    if not attention_available:
        warnings.append(
            f"Attention Rollout is not available ({attention_status}). "
            "This does not indicate that the media is authentic or manipulated."
        )
    return warnings


@dataclass
class TrustScoreResult:
    """
    Structured, JSON-serializable output of the TruthLens Trust Score Engine.

    Attributes:
        trust_score: Numeric trust score in score_range, or None when scoring
            cannot be reliably computed (always None while formula is deferred).
        score_range: Expected numeric bounds [min, max] for future active scoring.
        verdict: Verdict string (currently always "inconclusive").
        status: Engine outcome ("insufficient_evidence", "scoring_deferred",
            "failed", or "error").
        media_type: "image" or "video".
        explanation: Human-readable explanation of available evidence and why
            no numeric score or authenticity verdict was issued.
        method_availability: Availability flags/statuses for Grad-CAM and
            Attention Rollout (never used to imply fake/genuine).
        evidence_summary: Informational metadata and counts extracted from the
            existing analysis result.
        warnings: Non-fatal notices describing missing models, deferred scoring,
            or partial frame failures.
        error: Error message when analysis failed or was invalid.
        scoring_formula_active: Explicit flag indicating whether a numeric
            scoring formula is active (False while deferred).
    """

    trust_score: Optional[float] = None
    score_range: Tuple[int, int] = DEFAULT_SCORE_RANGE
    verdict: str = VERDICT_INCONCLUSIVE
    status: str = "insufficient_evidence"
    media_type: str = "unknown"
    explanation: str = ""
    method_availability: Dict[str, Any] = field(default_factory=dict)
    evidence_summary: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    scoring_formula_active: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert the trust score result to a JSON-serializable dictionary."""
        return {
            "trust_score": _to_json_safe(self.trust_score),
            "score_range": [int(self.score_range[0]), int(self.score_range[1])],
            "verdict": self.verdict,
            "status": self.status,
            "media_type": self.media_type,
            "explanation": self.explanation,
            "scoring_formula_active": bool(self.scoring_formula_active),
            "method_availability": _to_json_safe(self.method_availability),
            "evidence_summary": _to_json_safe(self.evidence_summary),
            "warnings": [str(w) for w in self.warnings],
            "error": self.error,
        }


class TrustScoreEngine:
    """
    Evidence-gated Trust Score Engine consuming existing TruthLens image and
    video interpretability outputs without fabricating scores or verdicts.
    """

    def __init__(self, score_range: Tuple[int, int] = DEFAULT_SCORE_RANGE) -> None:
        if (
            not isinstance(score_range, (tuple, list))
            or len(score_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in score_range)
            or score_range[0] >= score_range[1]
        ):
            raise ValueError(
                f"score_range must be a (min, max) pair with min < max, got {score_range!r}."
            )
        self.score_range: Tuple[int, int] = (int(score_range[0]), int(score_range[1]))

    def evaluate(
        self,
        analysis_result: Union[
            ImageExplanation,
            VideoInterpretabilityResult,
            VideoFrameAnalysisResult,
        ],
    ) -> TrustScoreResult:
        """
        Evaluate a supported image or video analysis result.

        Raises:
            ValueError: If analysis_result is None.
            TypeError: If analysis_result is not a supported TruthLens result type.
        """
        if analysis_result is None:
            raise ValueError("analysis_result cannot be None.")

        if isinstance(analysis_result, ImageExplanation):
            return self.evaluate_image(analysis_result)

        if isinstance(analysis_result, (VideoInterpretabilityResult, VideoFrameAnalysisResult)):
            return self.evaluate_video(analysis_result)

        raise TypeError(
            "Unsupported analysis_result type: "
            f"{type(analysis_result).__name__}. Expected ImageExplanation, "
            "VideoInterpretabilityResult, or VideoFrameAnalysisResult."
        )

    def evaluate_image(self, explanation: ImageExplanation) -> TrustScoreResult:
        """
        Produce an evidence-gated TrustScoreResult for an ImageExplanation (Part 2).

        Raises:
            ValueError: If explanation is None.
            TypeError: If explanation is not an ImageExplanation instance.
        """
        if explanation is None:
            raise ValueError("explanation cannot be None.")
        if not isinstance(explanation, ImageExplanation):
            raise TypeError(
                f"Expected ImageExplanation, got {type(explanation).__name__}."
            )

        gradcam_available = bool(explanation.gradcam_available)
        attention_available = bool(explanation.attention_available)
        gradcam_status = _normalize_status_text(explanation.gradcam_status)
        attention_status = _normalize_status_text(explanation.attention_status)

        method_availability: Dict[str, Any] = {
            "gradcam_available": gradcam_available,
            "gradcam_status": gradcam_status,
            "attention_available": attention_available,
            "attention_status": attention_status,
            "used_for_scoring": False,
        }

        metadata = explanation.metadata if isinstance(explanation.metadata, dict) else {}
        has_prediction = isinstance(explanation.prediction, dict) and len(explanation.prediction) > 0

        evidence_summary: Dict[str, Any] = {
            "original_size": _to_json_safe(metadata.get("original_size")),
            "target_size": _to_json_safe(metadata.get("target_size")),
            "scale_factor": _to_json_safe(metadata.get("scale_factor")),
            "pad_offsets": _to_json_safe(metadata.get("pad_offsets")),
            "exif_present": bool(metadata.get("exif_present", False)),
            "has_editing_signature": bool(metadata.get("has_editing_signature", False)),
            "noise_residual_present": bool(metadata.get("noise_residual_present", False)),
            "prediction_present": has_prediction,
            "prediction_informational": _to_json_safe(explanation.prediction) if has_prediction else None,
            "informational_only_signals": [
                "exif_metadata",
                "noise_residual",
                "gradcam_availability",
                "attention_rollout_availability",
            ],
        }

        warnings = _build_method_warnings(
            gradcam_available=gradcam_available,
            gradcam_status=gradcam_status,
            attention_available=attention_available,
            attention_status=attention_status,
        )

        if metadata.get("has_editing_signature"):
            warnings.append(
                "EXIF metadata indicates possible editing software. This is informational "
                "only and does not determine authenticity."
            )

        if explanation.error:
            logger.info("Image trust score evaluation encountered analysis error: %s", explanation.error)
            return TrustScoreResult(
                trust_score=None,
                score_range=self.score_range,
                verdict=VERDICT_INCONCLUSIVE,
                status="error",
                media_type="image",
                explanation=(
                    f"Image analysis failed ({explanation.error}). No trust score or "
                    "authenticity verdict could be produced."
                ),
                method_availability=method_availability,
                evidence_summary=evidence_summary,
                warnings=warnings,
                error=str(explanation.error),
                scoring_formula_active=False,
            )

        if has_prediction:
            status = "scoring_deferred"
            warnings.append(
                "Informational prediction metadata is present, but no numeric trust score "
                "was computed because the scoring formula and verdict thresholds are deferred."
            )
            message = (
                "Image analysis completed and prediction metadata is recorded for "
                "informational purposes only. No numeric trust score or authenticity "
                "verdict is assigned because the scoring formula and verdict thresholds "
                "have not been approved yet."
            )
        else:
            status = "insufficient_evidence"
            warnings.append(
                "No detection model prediction evidence is available; scoring formula "
                "and verdict thresholds are deferred."
            )
            message = (
                "Image preprocessing and interpretability checks completed, but no "
                "detection model prediction evidence is loaded in TruthLens. Therefore, "
                "a trust score cannot be calculated and the verdict remains inconclusive."
            )

        return TrustScoreResult(
            trust_score=None,
            score_range=self.score_range,
            verdict=VERDICT_INCONCLUSIVE,
            status=status,
            media_type="image",
            explanation=message,
            method_availability=method_availability,
            evidence_summary=evidence_summary,
            warnings=warnings,
            error=None,
            scoring_formula_active=False,
        )

    def evaluate_video(
        self,
        result: Union[VideoInterpretabilityResult, VideoFrameAnalysisResult],
    ) -> TrustScoreResult:
        """
        Produce an evidence-gated TrustScoreResult for a VideoInterpretabilityResult
        (Part 5) or VideoFrameAnalysisResult (Part 4).

        Raises:
            ValueError: If result is None.
            TypeError: If result is not a VideoInterpretabilityResult or VideoFrameAnalysisResult.
        """
        if result is None:
            raise ValueError("result cannot be None.")
        if not isinstance(result, (VideoInterpretabilityResult, VideoFrameAnalysisResult)):
            raise TypeError(
                "Expected VideoInterpretabilityResult or VideoFrameAnalysisResult, "
                f"got {type(result).__name__}."
            )

        is_integrated = isinstance(result, VideoInterpretabilityResult)
        frames: List[AnalyzedFrame] = list(result.frames) if isinstance(result.frames, list) else []

        total_frames = len(frames)
        analyzed_count = sum(1 for f in frames if isinstance(f, AnalyzedFrame) and f.is_analyzed)
        failed_count = total_frames - analyzed_count
        missing_count = sum(1 for f in frames if isinstance(f, AnalyzedFrame) and f.status == "missing")
        invalid_count = sum(1 for f in frames if isinstance(f, AnalyzedFrame) and f.status == "invalid")
        error_frame_count = sum(1 for f in frames if isinstance(f, AnalyzedFrame) and f.status == "error")

        gradcam_frames = sum(
            1 for f in frames if isinstance(f, AnalyzedFrame) and f.gradcam_available
        )
        attention_frames = sum(
            1 for f in frames if isinstance(f, AnalyzedFrame) and f.attention_available
        )
        frames_with_predictions = [
            {
                "frame_number": f.frame_number,
                "timestamp_seconds": f.timestamp_seconds,
                "prediction": _to_json_safe(f.explanation.prediction),
            }
            for f in frames
            if isinstance(f, AnalyzedFrame)
            and f.is_analyzed
            and f.explanation is not None
            and isinstance(f.explanation.prediction, dict)
            and len(f.explanation.prediction) > 0
        ]

        gradcam_available = bool(result.gradcam_available)
        attention_available = bool(result.attention_available)

        if is_integrated:
            gradcam_status = _normalize_status_text(result.gradcam_status)
            attention_status = _normalize_status_text(result.attention_status)
            pipeline_status = _normalize_status_text(result.status, default="unknown")
            top_error = result.error
            extracted_count = int(result.extracted_count)
            error_records = list(result.errors) if isinstance(result.errors, list) else []
        else:
            gradcam_status = "generated" if gradcam_available else "unavailable"
            attention_status = "generated" if attention_available else "unavailable"
            if total_frames == 0:
                pipeline_status = "empty"
                top_error = "No frames were available for analysis."
            elif analyzed_count == 0:
                pipeline_status = "failed"
                top_error = "All frames failed analysis."
            elif failed_count > 0:
                pipeline_status = "partial"
                top_error = None
            else:
                pipeline_status = "completed"
                top_error = None
            extracted_count = total_frames
            error_records = []

        method_availability: Dict[str, Any] = {
            "gradcam_available": gradcam_available,
            "gradcam_status": gradcam_status,
            "gradcam_frame_count": gradcam_frames,
            "attention_available": attention_available,
            "attention_status": attention_status,
            "attention_frame_count": attention_frames,
            "used_for_scoring": False,
        }

        analysis_coverage = round(analyzed_count / total_frames, 4) if total_frames > 0 else 0.0

        evidence_summary: Dict[str, Any] = {
            "pipeline_status": pipeline_status,
            "fps": _to_json_safe(result.fps),
            "duration_seconds": _to_json_safe(result.duration_seconds),
            "interval_seconds": _to_json_safe(result.interval_seconds),
            "resolution": _to_json_safe(result.resolution),
            "total_video_frames": _to_json_safe(result.total_video_frames),
            "extracted_count": extracted_count,
            "total_frames": total_frames,
            "analyzed_count": analyzed_count,
            "failed_count": failed_count,
            "missing_count": missing_count,
            "invalid_count": invalid_count,
            "error_frame_count": error_frame_count,
            "analysis_coverage": analysis_coverage,
            "error_record_count": len(error_records),
            "prediction_present": len(frames_with_predictions) > 0,
            "prediction_frame_count": len(frames_with_predictions),
            "predictions_informational": frames_with_predictions,
            "informational_only_signals": [
                "frame_analysis_counts",
                "gradcam_availability",
                "attention_rollout_availability",
            ],
        }

        warnings = _build_method_warnings(
            gradcam_available=gradcam_available,
            gradcam_status=gradcam_status,
            attention_available=attention_available,
            attention_status=attention_status,
        )

        # Failed / empty / error pipeline cases
        if pipeline_status in ("error", "failed", "empty") or total_frames == 0 or analyzed_count == 0:
            err_detail = top_error or f"Video analysis ended with status '{pipeline_status}'."
            status = "error" if pipeline_status == "error" else "failed"
            logger.info("Video trust score evaluation failed (status=%s): %s", status, err_detail)
            return TrustScoreResult(
                trust_score=None,
                score_range=self.score_range,
                verdict=VERDICT_INCONCLUSIVE,
                status=status,
                media_type="video",
                explanation=(
                    f"Video analysis could not complete usable frame evaluation "
                    f"({err_detail}). No trust score or authenticity verdict could be produced."
                ),
                method_availability=method_availability,
                evidence_summary=evidence_summary,
                warnings=warnings,
                error=str(err_detail),
                scoring_formula_active=False,
            )

        if failed_count > 0:
            warnings.append(
                f"{failed_count} of {total_frames} extracted frame(s) were missing, invalid, "
                "or failed analysis."
            )

        if len(frames_with_predictions) > 0:
            status = "scoring_deferred"
            warnings.append(
                "Informational per-frame prediction metadata is present, but no numeric trust "
                "score was computed because the scoring formula and verdict thresholds are deferred."
            )
            message = (
                f"Analyzed {analyzed_count}/{total_frames} video frame(s). Per-frame prediction "
                "metadata is recorded for informational purposes only. No numeric trust score or "
                "authenticity verdict is assigned because the scoring formula and verdict "
                "thresholds have not been approved yet."
            )
        else:
            status = "insufficient_evidence"
            warnings.append(
                "No detection model prediction evidence is available; scoring formula "
                "and verdict thresholds are deferred."
            )
            message = (
                f"Analyzed {analyzed_count}/{total_frames} video frame(s) in chronological order, "
                "but no detection model prediction evidence is loaded in TruthLens. Therefore, "
                "a trust score cannot be calculated and the verdict remains inconclusive."
            )

        return TrustScoreResult(
            trust_score=None,
            score_range=self.score_range,
            verdict=VERDICT_INCONCLUSIVE,
            status=status,
            media_type="video",
            explanation=message,
            method_availability=method_availability,
            evidence_summary=evidence_summary,
            warnings=warnings,
            error=None,
            scoring_formula_active=False,
        )


def compute_image_trust_score(
    explanation: ImageExplanation,
    score_range: Tuple[int, int] = DEFAULT_SCORE_RANGE,
) -> TrustScoreResult:
    """Convenience function to evaluate an ImageExplanation with TrustScoreEngine."""
    return TrustScoreEngine(score_range=score_range).evaluate_image(explanation)


def compute_video_trust_score(
    result: Union[VideoInterpretabilityResult, VideoFrameAnalysisResult],
    score_range: Tuple[int, int] = DEFAULT_SCORE_RANGE,
) -> TrustScoreResult:
    """Convenience function to evaluate a video interpretability result with TrustScoreEngine."""
    return TrustScoreEngine(score_range=score_range).evaluate_video(result)


def compute_trust_score(
    analysis_result: Union[
        ImageExplanation,
        VideoInterpretabilityResult,
        VideoFrameAnalysisResult,
    ],
    score_range: Tuple[int, int] = DEFAULT_SCORE_RANGE,
) -> TrustScoreResult:
    """Convenience function to evaluate any supported image or video analysis result."""
    return TrustScoreEngine(score_range=score_range).evaluate(analysis_result)
