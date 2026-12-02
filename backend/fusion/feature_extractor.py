"""
TruthLens — Multi-Branch Feature Extractor & Adapter Pipeline
Author: Pratham Yadav
Sprint: Feature-branch support for the Fusion Engine (User Story 4 - Part 2).

Orchestrates upstream inference branches (CLIP:ViT probe, DDIM/DIRE residual
engine, dual-stream video backbone, and SRM/PRNU noise-fingerprint extractor)
and adapts their outputs into unified FusionInput payloads with graceful
partial-branch fallback and batch support.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from backend.fusion.adapters import build_fusion_input
from backend.fusion.contracts import FusionInput

log = logging.getLogger("fusion.feature_extractor")


@dataclass
class ExtractionConfig:
    """Configuration for multi-branch feature extraction."""

    enable_clip: bool = True
    enable_dire: bool = True
    enable_video: bool = True
    enable_noise: bool = True
    num_dire_steps: int = 15
    num_frames: int = 16


@dataclass
class ExtractionResult:
    """Container for extracted FusionInput and per-branch diagnostics."""

    sample_id: str
    fusion_input: FusionInput
    branches_extracted: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    elapsed_ms: float = 0.0


class MultiBranchFeatureExtractor:
    """Unified extractor converting raw image/video files into FusionInput."""

    def __init__(
        self,
        config: Optional[ExtractionConfig] = None,
        clip_probe: Optional[Any] = None,
        dire_analyzer: Optional[Any] = None,
        video_loader: Optional[Callable[[str, int], Any]] = None,
        face_pipeline: Optional[Any] = None,
        video_backbone: Optional[Any] = None,
        noise_extractor: Optional[Any] = None,
    ):
        self.config = config or ExtractionConfig()
        self._clip_probe = clip_probe
        self._dire_analyzer = dire_analyzer
        self._video_loader = video_loader
        self._face_pipeline = face_pipeline
        self._video_backbone = video_backbone
        self._noise_extractor = noise_extractor

    def _get_image_services(self):
        if self._clip_probe is None or self._dire_analyzer is None:
            from backend.inference.clip_dire_service import clip_dire_service

            if self._clip_probe is None:
                self._clip_probe = clip_dire_service.clip_probe
            if self._dire_analyzer is None:
                self._dire_analyzer = clip_dire_service.dire_analyzer
        return self._clip_probe, self._dire_analyzer

    def _get_video_services(self):
        if self._video_loader is None:
            from backend.ingestion.preprocessing import preprocess_video_file

            self._video_loader = lambda p, n: preprocess_video_file(p, num_frames=n)
        if self._face_pipeline is None:
            from backend.inference.face_aligner import video_face_pipeline

            self._face_pipeline = video_face_pipeline
        if self._video_backbone is None:
            from backend.inference.video_backbone import dual_stream_backbone

            self._video_backbone = dual_stream_backbone
        if self._noise_extractor is None:
            from backend.inference.noise_fingerprint import noise_fingerprint_extractor

            self._noise_extractor = noise_fingerprint_extractor
        return (
            self._video_loader,
            self._face_pipeline,
            self._video_backbone,
            self._noise_extractor,
        )

    def extract_image(self, path: str, sample_id: str) -> ExtractionResult:
        """Extract CLIP:ViT and/or DDIM/DIRE features for an image file."""
        t0 = time.perf_counter()
        clip_probe, dire_analyzer = self._get_image_services()
        clip_res = None
        dire_res = None
        errors: Dict[str, str] = {}
        extracted: List[str] = []

        if self.config.enable_clip:
            try:
                clip_res = clip_probe.probe(path)
                extracted.append("image")
            except Exception as exc:
                log.warning("CLIP probe failed for %s: %s", sample_id, exc)
                errors["image"] = str(exc)

        if self.config.enable_dire:
            try:
                dire_res = dire_analyzer.analyze(path, num_steps=self.config.num_dire_steps)
                extracted.append("diffusion")
            except Exception as exc:
                log.warning("DIRE analysis failed for %s: %s", sample_id, exc)
                errors["diffusion"] = str(exc)

        if clip_res is None and dire_res is None:
            raise RuntimeError(
                f"All enabled image branches failed for {sample_id}: {errors}"
            )

        fusion_input = build_fusion_input(
            sample_id=sample_id,
            clip_result=clip_res,
            dire_result=dire_res,
        )
        return ExtractionResult(
            sample_id=sample_id,
            fusion_input=fusion_input,
            branches_extracted=extracted,
            errors=errors,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def extract_video(self, path: str, sample_id: str) -> ExtractionResult:
        """Extract dual-stream video backbone and/or noise-fingerprint features."""
        t0 = time.perf_counter()
        loader, face_pipe, backbone, noise_ext = self._get_video_services()
        frames = loader(path, self.config.num_frames)
        if getattr(frames, "shape", (0,))[0] == 0:
            raise ValueError(f"No frames could be read from {path}")

        aligned = face_pipe.process_frames(frames).aligned_frames
        frame_embeddings = None
        frame_scores = None
        noise_res = None
        errors: Dict[str, str] = {}
        extracted: List[str] = []

        if self.config.enable_video:
            try:
                spatial = backbone.predict_video_sequence(aligned)
                frame_embeddings = spatial.frame_embeddings
                frame_scores = spatial.frame_scores
                extracted.append("video")
            except Exception as exc:
                log.warning("Video backbone failed for %s: %s", sample_id, exc)
                errors["video"] = str(exc)

        if self.config.enable_noise:
            try:
                noise_res = noise_ext.analyze_sequence(aligned)
                extracted.append("noise")
            except Exception as exc:
                log.warning("Noise fingerprint failed for %s: %s", sample_id, exc)
                errors["noise"] = str(exc)

        if frame_embeddings is None and noise_res is None:
            raise RuntimeError(
                f"All enabled video branches failed for {sample_id}: {errors}"
            )

        fusion_input = build_fusion_input(
            sample_id=sample_id,
            frame_embeddings=frame_embeddings,
            frame_scores=frame_scores,
            noise_result=noise_res,
        )
        return ExtractionResult(
            sample_id=sample_id,
            fusion_input=fusion_input,
            branches_extracted=extracted,
            errors=errors,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def extract_batch(
        self, items: Sequence[Dict[str, str]]
    ) -> Dict[str, Any]:
        """
        Extract features for a sequence of {'sample_id', 'media_type', 'file_path'}.

        Returns {'results': List[ExtractionResult], 'failed': Dict[str, str]}.
        """
        results: List[ExtractionResult] = []
        failed: Dict[str, str] = {}
        for item in items:
            sid = item["sample_id"]
            media_type = item["media_type"]
            path = item["file_path"]
            try:
                if media_type == "image":
                    results.append(self.extract_image(path, sid))
                elif media_type == "video":
                    results.append(self.extract_video(path, sid))
                else:
                    raise ValueError(f"Unsupported media_type: {media_type}")
            except Exception as exc:
                log.warning("Batch extraction failed for %s: %s", sid, exc)
                failed[sid] = str(exc)
        return {"results": results, "failed": failed}
