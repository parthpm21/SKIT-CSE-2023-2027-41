"""
TruthLens - Unit Tests for Part 6: Trust Score Engine
"""

from __future__ import annotations

import json
import numpy as np
import pytest

from backend.interpretability.image_integration import ImageExplanation
from backend.interpretability.trust_score import (
    TrustScoreEngine,
    TrustScoreResult,
    compute_image_trust_score,
    compute_trust_score,
    compute_video_trust_score,
)
from backend.interpretability.video_frame_analyzer import (
    AnalyzedFrame,
    VideoFrameAnalysisResult,
)
from backend.interpretability.video_interpretability import VideoInterpretabilityResult


@pytest.mark.unit
class TestTrustScoreEngine:
    """Tests for evidence-gated TrustScoreEngine behavior (deferred scoring formula)."""

    def test_image_without_model_evidence_returns_null_inconclusive(self):
        explanation = ImageExplanation(
            gradcam_heatmap=None,
            gradcam_status="unavailable: no compatible model/target layer loaded in TruthLens",
            attention_heatmap=None,
            attention_rollout=None,
            attention_status="unavailable: no compatible Transformer model or attention matrices available",
            prediction=None,
            error=None,
            metadata={
                "original_size": (640, 480),
                "target_size": (224, 224),
                "scale_factor": 0.35,
                "pad_offsets": (28, 28, 0, 0),
                "exif_present": False,
                "has_editing_signature": False,
                "noise_residual_present": True,
            },
        )

        result = compute_image_trust_score(explanation)
        assert isinstance(result, TrustScoreResult)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "insufficient_evidence"
        assert result.media_type == "image"
        assert result.scoring_formula_active is False
        assert result.score_range == (0, 100)
        assert result.error is None
        assert result.method_availability["gradcam_available"] is False
        assert result.method_availability["attention_available"] is False
        assert result.method_availability["used_for_scoring"] is False
        assert "inconclusive" in result.explanation.lower()

    def test_interpretability_availability_does_not_create_score_or_verdict(self):
        heatmap = np.linspace(0.0, 1.0, 16, dtype=np.float32).reshape(4, 4)
        explanation = ImageExplanation(
            gradcam_heatmap=heatmap,
            gradcam_status="generated",
            attention_heatmap=heatmap,
            attention_rollout=np.eye(5, dtype=np.float32),
            attention_status="generated",
            prediction=None,
            metadata={"exif_present": True, "has_editing_signature": True},
        )

        result = TrustScoreEngine().evaluate_image(explanation)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "insufficient_evidence"
        assert result.method_availability["gradcam_available"] is True
        assert result.method_availability["attention_available"] is True
        assert result.method_availability["used_for_scoring"] is False
        assert any("editing software" in w.lower() for w in result.warnings)

    def test_prediction_metadata_kept_informational_scoring_deferred(self):
        explanation = ImageExplanation(
            gradcam_heatmap=None,
            gradcam_status="unavailable",
            attention_heatmap=None,
            attention_status="unavailable",
            prediction={"authenticity_probability": 0.92, "target_class": 0},
            metadata={"exif_present": True},
        )

        result = compute_trust_score(explanation)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "scoring_deferred"
        assert result.scoring_formula_active is False
        assert result.evidence_summary["prediction_present"] is True
        assert result.evidence_summary["prediction_informational"]["authenticity_probability"] == 0.92

    def test_prediction_with_non_finite_values_serializes_safely(self):
        explanation = ImageExplanation(
            prediction={"score": float("nan"), "alt": float("inf")},
        )
        result = compute_image_trust_score(explanation)
        payload = result.to_dict()
        assert payload["evidence_summary"]["prediction_informational"]["score"] is None
        assert payload["evidence_summary"]["prediction_informational"]["alt"] is None
        dumped = json.dumps(payload)
        assert "NaN" not in dumped
        assert "Infinity" not in dumped

    def test_image_error_returns_error_status(self):
        explanation = ImageExplanation(
            gradcam_status="skipped",
            attention_status="skipped",
            error="Invalid image tensor: Tensor contains non-finite values",
        )
        result = compute_image_trust_score(explanation)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "error"
        assert result.error == explanation.error
        assert "failed" in result.explanation.lower()

    def test_video_completed_without_model_evidence(self):
        frames = [
            AnalyzedFrame(
                frame_number=0,
                timestamp_seconds=0.0,
                width=64,
                height=64,
                explanation=ImageExplanation(
                    gradcam_status="unavailable: no compatible model",
                    attention_status="unavailable: no compatible Transformer model",
                ),
                status="analyzed",
            ),
            AnalyzedFrame(
                frame_number=15,
                timestamp_seconds=0.5,
                width=64,
                height=64,
                explanation=ImageExplanation(
                    gradcam_status="unavailable: no compatible model",
                    attention_status="unavailable: no compatible Transformer model",
                ),
                status="analyzed",
            ),
        ]
        video_res = VideoInterpretabilityResult(
            video_path="clip.mp4",
            success=True,
            status="completed",
            fps=30.0,
            total_video_frames=30,
            duration_seconds=1.0,
            interval_seconds=0.5,
            resolution=(64, 64),
            extracted_count=2,
            frames=frames,
            gradcam_available=False,
            attention_available=False,
            gradcam_status="unavailable",
            attention_status="unavailable",
        )

        result = compute_video_trust_score(video_res)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "insufficient_evidence"
        assert result.media_type == "video"
        assert result.evidence_summary["analyzed_count"] == 2
        assert result.evidence_summary["total_frames"] == 2
        assert result.evidence_summary["analysis_coverage"] == 1.0
        assert result.error is None

    def test_video_partial_failures_recorded_honestly(self):
        frames = [
            AnalyzedFrame(
                frame_number=0,
                timestamp_seconds=0.0,
                width=64,
                height=64,
                explanation=ImageExplanation(),
                status="analyzed",
            ),
            AnalyzedFrame(
                frame_number=None,
                timestamp_seconds=None,
                status="missing",
                error="Missing frame at position 1",
            ),
        ]
        video_res = VideoInterpretabilityResult(
            success=True,
            status="partial",
            extracted_count=2,
            frames=frames,
            gradcam_status="unavailable",
            attention_status="unavailable",
        )

        result = compute_trust_score(video_res)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "insufficient_evidence"
        assert result.evidence_summary["analyzed_count"] == 1
        assert result.evidence_summary["failed_count"] == 1
        assert result.evidence_summary["missing_count"] == 1
        assert result.evidence_summary["analysis_coverage"] == 0.5
        assert any("1 of 2" in w for w in result.warnings)

    def test_video_empty_and_failed_results(self):
        empty_res = VideoInterpretabilityResult(
            success=False,
            status="empty",
            extracted_count=0,
            frames=[],
            error="No frames were extracted from the video.",
        )
        result_empty = compute_video_trust_score(empty_res)
        assert result_empty.trust_score is None
        assert result_empty.verdict == "inconclusive"
        assert result_empty.status == "failed"
        assert result_empty.error is not None

        error_res = VideoInterpretabilityResult(
            success=False,
            status="error",
            extracted_count=0,
            frames=[],
            error="Failed to open video file.",
        )
        result_error = compute_video_trust_score(error_res)
        assert result_error.trust_score is None
        assert result_error.verdict == "inconclusive"
        assert result_error.status == "error"

    def test_video_frame_analysis_result_supported_directly(self):
        analysis = VideoFrameAnalysisResult(
            video_path="sample.mp4",
            fps=10.0,
            frames=[
                AnalyzedFrame(
                    frame_number=0,
                    timestamp_seconds=0.0,
                    width=32,
                    height=32,
                    explanation=ImageExplanation(
                        prediction={"fake_probability": 0.8},
                    ),
                    status="analyzed",
                )
            ],
        )
        result = compute_trust_score(analysis)
        assert result.trust_score is None
        assert result.verdict == "inconclusive"
        assert result.status == "scoring_deferred"
        assert result.evidence_summary["prediction_frame_count"] == 1

    def test_invalid_inputs_raise_clear_errors(self):
        engine = TrustScoreEngine()
        with pytest.raises(ValueError):
            engine.evaluate(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            engine.evaluate({"not": "a result"})  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            engine.evaluate_image(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            engine.evaluate_image("invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            engine.evaluate_video(None)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            engine.evaluate_video(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            TrustScoreEngine(score_range=(100, 0))
        with pytest.raises(ValueError):
            TrustScoreEngine(score_range=(0,))  # type: ignore[arg-type]

    def test_json_serialization_contract(self):
        explanation = ImageExplanation(
            metadata={
                "original_size": (100, 200),
                "target_size": (224, 224),
                "scale_factor": np.float32(1.12),
                "pad_offsets": (0, 0, 56, 56),
                "exif_present": False,
                "noise_residual_present": True,
            }
        )
        payload = compute_image_trust_score(explanation).to_dict()
        serialized = json.dumps(payload)
        parsed = json.loads(serialized)

        assert parsed["trust_score"] is None
        assert parsed["score_range"] == [0, 100]
        assert parsed["verdict"] == "inconclusive"
        assert parsed["status"] == "insufficient_evidence"
        assert parsed["scoring_formula_active"] is False
        assert parsed["method_availability"]["used_for_scoring"] is False
