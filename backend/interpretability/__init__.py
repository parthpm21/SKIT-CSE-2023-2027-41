"""
TruthLens Interpretability Module.

This package provides visual explainability utilities including Grad-CAM,
Attention Rollout, and multimodal interpretability integrations for deep
learning forensic analysis.
"""

from backend.interpretability.gradcam import compute_gradcam_heatmap, GradCAMEngine
from backend.interpretability.attention_rollout import (
    compute_attention_rollout,
    rollout_to_heatmap,
    compute_attention_rollout_heatmap,
    AttentionRolloutEngine,
)
from backend.interpretability.image_integration import (
    ImageExplanation,
    ImageInterpretabilityPipeline,
    explain_image,
    unpad_and_resize_heatmap,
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
from backend.interpretability.video_frame_analyzer import (
    AnalyzedFrame,
    VideoFrameAnalysisResult,
    VideoFrameAnalyzer,
    analyze_video_frames,
)
from backend.interpretability.video_interpretability import (
    VideoInterpretabilityIntegration,
    VideoInterpretabilityResult,
    explain_video,
)
from backend.interpretability.trust_score import (
    TrustScoreEngine,
    TrustScoreResult,
    compute_image_trust_score,
    compute_trust_score,
    compute_video_trust_score,
)

__all__ = [
    "compute_gradcam_heatmap",
    "GradCAMEngine",
    "compute_attention_rollout",
    "rollout_to_heatmap",
    "compute_attention_rollout_heatmap",
    "AttentionRolloutEngine",
    "ImageExplanation",
    "ImageInterpretabilityPipeline",
    "explain_image",
    "unpad_and_resize_heatmap",
    "ExtractedFrame",
    "FrameDecodeError",
    "InvalidVideoError",
    "UnsupportedVideoFormatError",
    "VideoExtractionResult",
    "VideoFrameExtractionError",
    "VideoFrameExtractor",
    "extract_video_frames",
    "AnalyzedFrame",
    "VideoFrameAnalysisResult",
    "VideoFrameAnalyzer",
    "analyze_video_frames",
    "VideoInterpretabilityIntegration",
    "VideoInterpretabilityResult",
    "explain_video",
    "TrustScoreEngine",
    "TrustScoreResult",
    "compute_image_trust_score",
    "compute_trust_score",
    "compute_video_trust_score",
]
