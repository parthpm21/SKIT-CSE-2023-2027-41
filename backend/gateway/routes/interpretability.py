"""
TruthLens - Interpretability & Trust Score API Routes (User Story 3 - Part 7A)

Provides FastAPI endpoints integrating the existing TruthLens interpretability
pipeline (Parts 1-5) and the Part 6 Trust Score Engine without modifying
existing ingestion routes (`ingest.py`) or schemas (`schemas.py`):
- POST /api/v1/interpretability/image
- POST /api/v1/interpretability/video
"""

from __future__ import annotations

import base64
import logging
import math
import os
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from ...data.image_preprocessor import (
    ImagePreprocessor,
    NormalizationMode,
    ProcessedImage,
    ResizeMode,
)
from ...data.validator import PreprocessingValidator
from ...interpretability.image_integration import (
    ImageExplanation,
    ImageInterpretabilityPipeline,
)
from ...interpretability.trust_score import TrustScoreEngine
from ...interpretability.video_frame_extractor import (
    InvalidVideoError,
    UnsupportedVideoFormatError,
    VideoFrameExtractor,
)
from ...interpretability.video_interpretability import (
    VideoInterpretabilityIntegration,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/interpretability", tags=["Interpretability"])


# ---------------------------------------------------------------------------
# Local Pydantic response models (keeps backend/gateway/schemas.py untouched)
# ---------------------------------------------------------------------------


class TrustScorePayload(BaseModel):
    trust_score: Optional[float] = None
    score_range: List[int] = Field(default_factory=lambda: [0, 100])
    verdict: str = "inconclusive"
    status: str
    media_type: str
    explanation: str
    scoring_formula_active: bool = False
    method_availability: Dict[str, Any] = Field(default_factory=dict)
    evidence_summary: Dict[str, Any] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class ImageInterpretabilityPayload(BaseModel):
    gradcam_available: bool
    gradcam_status: str
    gradcam_shape: Optional[List[int]] = None
    gradcam_heatmap_data_url: Optional[str] = None
    attention_available: bool
    attention_status: str
    attention_heatmap_shape: Optional[List[int]] = None
    attention_rollout_shape: Optional[List[int]] = None
    attention_heatmap_data_url: Optional[str] = None
    prediction: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    status_message: str


class ImageInterpretabilityResponse(BaseModel):
    success: bool
    media_type: str = "image"
    filename: str
    status: str
    original_size: Tuple[int, int]
    target_size: Tuple[int, int]
    scale_factor: float
    pad_offsets: Tuple[int, int, int, int]
    exif_present: bool
    exif_data: Dict[str, Any]
    noise_residual_present: bool
    noise_residual_mean: Optional[float] = None
    interpretability: ImageInterpretabilityPayload
    trust_score: TrustScorePayload
    processing_time_ms: float


class VideoFrameInterpretabilityPayload(BaseModel):
    frame_number: Optional[int] = None
    timestamp_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    status: str
    is_analyzed: bool
    gradcam_available: bool
    gradcam_status: str
    gradcam_heatmap_data_url: Optional[str] = None
    attention_available: bool
    attention_status: str
    attention_heatmap_data_url: Optional[str] = None
    error: Optional[str] = None
    explanation_status_message: Optional[str] = None


class VideoInterpretabilityPayload(BaseModel):
    success: bool
    status: str
    extracted_count: int
    total_frames: int
    analyzed_count: int
    failed_count: int
    gradcam_available: bool
    attention_available: bool
    gradcam_status: str
    attention_status: str
    has_errors: bool
    error: Optional[str] = None
    errors: List[Dict[str, Any]] = Field(default_factory=list)
    status_message: str
    summary: Dict[str, Any] = Field(default_factory=dict)


class VideoInterpretabilityResponse(BaseModel):
    success: bool
    media_type: str = "video"
    filename: str
    status: str
    fps: Optional[float] = None
    total_video_frames: Optional[int] = None
    duration_seconds: Optional[float] = None
    interval_seconds: Optional[float] = None
    resolution: Optional[List[int]] = None
    extracted_count: int
    frames: List[VideoFrameInterpretabilityPayload]
    interpretability: VideoInterpretabilityPayload
    trust_score: TrustScorePayload
    processing_time_ms: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _encode_heatmap_data_url(heatmap: Optional[np.ndarray]) -> Optional[str]:
    """
    Convert a genuine 2D normalized heatmap [0, 1] into a PNG data URL.
    Returns None when no valid heatmap array exists (never generates fake overlays).
    """
    if heatmap is None or not isinstance(heatmap, np.ndarray) or heatmap.ndim != 2:
        return None
    if heatmap.size == 0 or not np.all(np.isfinite(heatmap)):
        return None

    clipped = np.clip(heatmap.astype(np.float32), 0.0, 1.0)
    gray_u8 = (clipped * 255.0).round().astype(np.uint8)
    colored_bgr = cv2.applyColorMap(gray_u8, cv2.COLORMAP_JET)
    ok, buffer = cv2.imencode(".png", colored_bgr)
    if not ok:
        return None

    encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _json_safe_exif(exif_data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure EXIF metadata dictionary contains only JSON-serializable values."""
    cleaned: Dict[str, Any] = {}
    for key, value in exif_data.items():
        if value is None or isinstance(value, (bool, int, str)):
            cleaned[str(key)] = value
        elif isinstance(value, float):
            cleaned[str(key)] = value if math.isfinite(value) else None
        elif isinstance(value, (list, tuple)):
            cleaned[str(key)] = [
                v if isinstance(v, (bool, int, str, type(None))) else str(v)
                for v in value
            ]
        elif isinstance(value, dict):
            cleaned[str(key)] = _json_safe_exif(value)
        else:
            cleaned[str(key)] = str(value)
    return cleaned


def _get_image_pipeline(preprocessor: ImagePreprocessor) -> ImageInterpretabilityPipeline:
    """Instantiate ImageInterpretabilityPipeline (reusing TruthLens Part 2)."""
    return ImageInterpretabilityPipeline(image_preprocessor=preprocessor)


def _get_video_integration(interval_seconds: float, max_frames: int) -> VideoInterpretabilityIntegration:
    """Instantiate VideoInterpretabilityIntegration (reusing Parts 3, 4, and 5)."""
    extractor = VideoFrameExtractor(
        interval_seconds=interval_seconds,
        max_frames=max_frames,
    )
    return VideoInterpretabilityIntegration(frame_extractor=extractor)


def _get_trust_score_engine() -> TrustScoreEngine:
    """Instantiate TrustScoreEngine (Part 6)."""
    return TrustScoreEngine()


def _validate_extension(filename: str, allowed_exts: set[str], media_label: str) -> str:
    """Validate uploaded filename extension against TruthLens supported formats."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in allowed_exts:
        supported = ", ".join(sorted(allowed_exts))
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported {media_label} format '{ext or '<none>'}'. "
                f"Supported formats: {supported}."
            ),
        )
    return ext


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/image", response_model=ImageInterpretabilityResponse)
async def analyze_image_interpretability(
    file: UploadFile = File(...),
    target_width: int = Form(224),
    target_height: int = Form(224),
    normalization: str = Form("imagenet"),
    resize_mode: str = Form("letterbox"),
    extract_noise_residuals: bool = Form(True),
    align_to_original_resolution: bool = Form(True),
) -> ImageInterpretabilityResponse:
    """
    Run image preprocessing, Part 2 interpretability integration, and Part 6
    evidence-gated Trust Score evaluation in a single pass.
    """
    start_time = time.perf_counter()

    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    _validate_extension(
        file.filename,
        PreprocessingValidator.SUPPORTED_IMAGE_EXTS,
        "image",
    )

    if not (32 <= target_width <= 4096 and 32 <= target_height <= 4096):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="target_width and target_height must be between 32 and 4096.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )

    try:
        norm_enum = NormalizationMode(normalization)
        resize_enum = ResizeMode(resize_mode)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid parameter value: {err}",
        ) from err

    preprocessor = ImagePreprocessor(
        target_size=(target_width, target_height),
        normalization=norm_enum,
        resize_mode=resize_enum,
        extract_noise_residuals=extract_noise_residuals,
    )

    try:
        processed: ProcessedImage = preprocessor.process(content)
    except Exception as exc:
        logger.warning("Image preprocessing failed for %r: %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image preprocessing failed: {exc}",
        ) from exc

    try:
        # Reuse the already-computed ProcessedImage to avoid duplicate decoding/preprocessing.
        pipeline = _get_image_pipeline(preprocessor)
        explanation: ImageExplanation = pipeline.process_image(
            image_input=processed,
            align_to_original_resolution=align_to_original_resolution,
        )
        trust_result = _get_trust_score_engine().evaluate_image(explanation)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Image interpretability/trust score failed for %r", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Image interpretability analysis failed: {exc}",
        ) from exc

    expl_dict = explanation.to_dict()
    trust_dict = trust_result.to_dict()

    noise_mean: Optional[float] = None
    if processed.noise_residual is not None:
        raw_mean = float(processed.noise_residual.mean())
        noise_mean = round(raw_mean, 6) if math.isfinite(raw_mean) else None

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
    is_success = explanation.error is None
    response_status = "completed" if is_success else "error"

    return ImageInterpretabilityResponse(
        success=is_success,
        media_type="image",
        filename=file.filename,
        status=response_status,
        original_size=processed.original_size,
        target_size=processed.target_size,
        scale_factor=round(float(processed.scale_factor), 4),
        pad_offsets=processed.pad_offsets,
        exif_present=processed.exif_present,
        exif_data=_json_safe_exif(processed.exif_data or {}),
        noise_residual_present=processed.noise_residual is not None,
        noise_residual_mean=noise_mean,
        interpretability=ImageInterpretabilityPayload(
            gradcam_available=expl_dict["gradcam_available"],
            gradcam_status=expl_dict["gradcam_status"],
            gradcam_shape=expl_dict["gradcam_shape"],
            gradcam_heatmap_data_url=_encode_heatmap_data_url(explanation.gradcam_heatmap),
            attention_available=expl_dict["attention_available"],
            attention_status=expl_dict["attention_status"],
            attention_heatmap_shape=expl_dict["attention_heatmap_shape"],
            attention_rollout_shape=expl_dict["attention_rollout_shape"],
            attention_heatmap_data_url=_encode_heatmap_data_url(explanation.attention_heatmap),
            prediction=expl_dict["prediction"],
            error=expl_dict["error"],
            metadata=expl_dict["metadata"],
            status_message=expl_dict["status_message"],
        ),
        trust_score=TrustScorePayload(**trust_dict),
        processing_time_ms=elapsed_ms,
    )


@router.post("/video", response_model=VideoInterpretabilityResponse)
async def analyze_video_interpretability(
    file: UploadFile = File(...),
    interval_seconds: float = Form(1.0),
    max_frames: int = Form(16),
    align_to_original_resolution: bool = Form(True),
) -> VideoInterpretabilityResponse:
    """
    Run Parts 3-5 video interpretability pipeline (frame extraction, ordered
    frame analysis, integrated error handling) and Part 6 evidence-gated Trust
    Score evaluation.
    """
    start_time = time.perf_counter()

    if not file.filename or not file.filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video must have a valid filename.",
        )

    suffix = _validate_extension(
        file.filename,
        PreprocessingValidator.SUPPORTED_VIDEO_EXTS,
        "video",
    )

    if not math.isfinite(interval_seconds) or interval_seconds <= 0.0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="interval_seconds must be a finite number greater than 0.",
        )

    if not (1 <= max_frames <= 128):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="max_frames must be between 1 and 128.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded video file is empty.",
        )

    tmp_path: Optional[str] = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as tmp_file:
            tmp_file.write(content)

        integration = _get_video_integration(
            interval_seconds=interval_seconds,
            max_frames=max_frames,
        )
        video_result = integration.process_video(
            video_path=tmp_path,
            interval_seconds=interval_seconds,
            max_frames=max_frames,
            align_to_original_resolution=align_to_original_resolution,
            raise_on_error=False,
        )
        trust_result = _get_trust_score_engine().evaluate_video(video_result)
    except UnsupportedVideoFormatError as exc:
        logger.warning("Unsupported video format for %r: %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=str(exc),
        ) from exc
    except InvalidVideoError as exc:
        logger.warning("Invalid video upload %r: %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Video interpretability/trust score failed for %r", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Video interpretability analysis failed: {exc}",
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError as cleanup_exc:
                logger.warning("Failed to remove temp video file %r: %s", tmp_path, cleanup_exc)

    # Surface invalid/corrupted videos clearly as HTTP 400 when extraction failed.
    if not video_result.success and video_result.extracted_count == 0 and video_result.error:
        lower_err = video_result.error.lower()
        if any(
            token in lower_err
            for token in (
                "failed to open video",
                "invalid fps",
                "invalid resolution",
                "no readable frames",
                "empty",
                "unsupported video format",
            )
        ):
            status_code = (
                status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
                if "unsupported video format" in lower_err
                else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(
                status_code=status_code,
                detail=video_result.error,
            )

    frame_payloads: List[VideoFrameInterpretabilityPayload] = []
    for frame in video_result.frames:
        expl = frame.explanation
        frame_payloads.append(
            VideoFrameInterpretabilityPayload(
                frame_number=frame.frame_number,
                timestamp_seconds=frame.timestamp_seconds,
                width=frame.width,
                height=frame.height,
                status=frame.status,
                is_analyzed=frame.is_analyzed,
                gradcam_available=frame.gradcam_available,
                gradcam_status=expl.gradcam_status if expl is not None else "skipped",
                gradcam_heatmap_data_url=(
                    _encode_heatmap_data_url(expl.gradcam_heatmap) if expl is not None else None
                ),
                attention_available=frame.attention_available,
                attention_status=expl.attention_status if expl is not None else "skipped",
                attention_heatmap_data_url=(
                    _encode_heatmap_data_url(expl.attention_heatmap) if expl is not None else None
                ),
                error=frame.error,
                explanation_status_message=expl.status_message if expl is not None else None,
            )
        )

    video_dict = video_result.to_dict()
    trust_dict = trust_result.to_dict()
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return VideoInterpretabilityResponse(
        success=video_dict["success"],
        media_type="video",
        filename=file.filename,
        status=video_dict["status"],
        fps=video_dict["fps"],
        total_video_frames=video_dict["total_video_frames"],
        duration_seconds=video_dict["duration_seconds"],
        interval_seconds=video_dict["interval_seconds"],
        resolution=video_dict["resolution"],
        extracted_count=video_dict["extracted_count"],
        frames=frame_payloads,
        interpretability=VideoInterpretabilityPayload(
            success=video_dict["success"],
            status=video_dict["status"],
            extracted_count=video_dict["extracted_count"],
            total_frames=video_dict["total_frames"],
            analyzed_count=video_dict["analyzed_count"],
            failed_count=video_dict["failed_count"],
            gradcam_available=video_dict["gradcam_available"],
            attention_available=video_dict["attention_available"],
            gradcam_status=video_dict["gradcam_status"],
            attention_status=video_dict["attention_status"],
            has_errors=video_dict["has_errors"],
            error=video_dict["error"],
            errors=video_dict["errors"],
            status_message=video_dict["status_message"],
            summary=video_dict["summary"],
        ),
        trust_score=TrustScorePayload(**trust_dict),
        processing_time_ms=elapsed_ms,
    )
