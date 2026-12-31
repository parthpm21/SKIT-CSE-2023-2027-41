"""
TruthLens - Integration Tests for Part 7A: Backend Interpretability & Trust Score API
"""

from __future__ import annotations

import base64
import json
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.gateway.routes import interpretability as interp_route
from backend.interpretability.image_integration import ImageExplanation
from backend.interpretability.video_frame_analyzer import AnalyzedFrame
from backend.interpretability.video_interpretability import VideoInterpretabilityResult


@pytest.mark.integration
class TestInterpretabilityAPIIntegration:
    """Integration tests for /api/v1/interpretability/* endpoints."""

    def test_image_interpretability_endpoint_success(
        self, client: TestClient, sample_rgb_bytes: bytes
    ):
        files = {"file": ("photo.png", sample_rgb_bytes, "image/png")}
        data = {
            "target_width": "224",
            "target_height": "224",
            "normalization": "imagenet",
            "resize_mode": "letterbox",
            "extract_noise_residuals": "true",
            "align_to_original_resolution": "true",
        }
        response = client.post("/api/v1/interpretability/image", files=files, data=data)
        assert response.status_code == 200

        payload = response.json()
        # Verify strictly JSON-serializable response
        json.dumps(payload)

        assert payload["success"] is True
        assert payload["media_type"] == "image"
        assert payload["filename"] == "photo.png"
        assert payload["status"] == "completed"
        assert payload["original_size"] == [300, 200]
        assert payload["target_size"] == [224, 224]
        assert payload["noise_residual_present"] is True
        assert payload["processing_time_ms"] >= 0

        interp = payload["interpretability"]
        assert interp["gradcam_available"] is False
        assert interp["attention_available"] is False
        assert interp["gradcam_heatmap_data_url"] is None
        assert interp["attention_heatmap_data_url"] is None
        assert "unavailable" in interp["gradcam_status"].lower()
        assert "unavailable" in interp["attention_status"].lower()

        ts = payload["trust_score"]
        assert ts["trust_score"] is None
        assert ts["score_range"] == [0, 100]
        assert ts["verdict"] == "inconclusive"
        assert ts["status"] == "insufficient_evidence"
        assert ts["scoring_formula_active"] is False
        assert ts["method_availability"]["used_for_scoring"] is False

    def test_image_interpretability_encodes_real_heatmap_when_present(
        self, client: TestClient, sample_rgb_bytes: bytes, monkeypatch: pytest.MonkeyPatch
    ):
        fake_heatmap = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape(8, 8)

        class StubPipeline:
            def __init__(self, image_preprocessor=None):
                self.image_preprocessor = image_preprocessor

            def process_image(self, image_input, align_to_original_resolution=False):
                return ImageExplanation(
                    gradcam_heatmap=fake_heatmap,
                    gradcam_status="generated",
                    attention_heatmap=None,
                    attention_status="unavailable",
                    metadata={"exif_present": False, "noise_residual_present": True},
                    status_message="Grad-CAM heatmap generated.",
                )

        monkeypatch.setattr(interp_route, "ImageInterpretabilityPipeline", StubPipeline)

        files = {"file": ("photo.png", sample_rgb_bytes, "image/png")}
        response = client.post("/api/v1/interpretability/image", files=files)
        assert response.status_code == 200
        payload = response.json()
        assert payload["interpretability"]["gradcam_available"] is True
        assert payload["interpretability"]["gradcam_heatmap_data_url"].startswith(
            "data:image/png;base64,"
        )
        assert payload["interpretability"]["attention_heatmap_data_url"] is None
        # Still inconclusive because scoring formula is deferred and no model score exists
        assert payload["trust_score"]["trust_score"] is None
        assert payload["trust_score"]["verdict"] == "inconclusive"

    def test_image_endpoint_rejects_empty_file(self, client: TestClient):
        files = {"file": ("empty.png", b"", "image/png")}
        response = client.post("/api/v1/interpretability/image", files=files)
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    def test_image_endpoint_rejects_unsupported_format(self, client: TestClient):
        files = {"file": ("document.pdf", b"%PDF-1.4", "application/pdf")}
        response = client.post("/api/v1/interpretability/image", files=files)
        assert response.status_code == 415
        assert "unsupported" in response.json()["detail"].lower()

    def test_image_endpoint_rejects_corrupted_bytes(self, client: TestClient):
        files = {"file": ("corrupt.png", b"not-a-real-png-image", "image/png")}
        response = client.post("/api/v1/interpretability/image", files=files)
        assert response.status_code == 400
        assert "preprocessing failed" in response.json()["detail"].lower()

    def test_video_interpretability_endpoint_success(
        self, client: TestClient, sample_synthetic_video_bytes: bytes
    ):
        files = {"file": ("clip.mp4", sample_synthetic_video_bytes, "video/mp4")}
        data = {
            "interval_seconds": "0.5",
            "max_frames": "6",
            "align_to_original_resolution": "true",
        }
        response = client.post("/api/v1/interpretability/video", files=files, data=data)
        assert response.status_code == 200

        payload = response.json()
        json.dumps(payload)

        assert payload["success"] is True
        assert payload["media_type"] == "video"
        assert payload["filename"] == "clip.mp4"
        assert payload["status"] == "completed"
        assert payload["extracted_count"] >= 1
        assert len(payload["frames"]) == payload["extracted_count"]

        # Verify strict chronological ordering of frames and timestamps
        frame_numbers = [f["frame_number"] for f in payload["frames"]]
        timestamps = [f["timestamp_seconds"] for f in payload["frames"]]
        assert frame_numbers == sorted(frame_numbers)
        assert timestamps == sorted(timestamps)
        assert all(f["is_analyzed"] is True for f in payload["frames"])
        assert all(f["gradcam_available"] is False for f in payload["frames"])
        assert all(f["attention_available"] is False for f in payload["frames"])
        assert all(f["gradcam_heatmap_data_url"] is None for f in payload["frames"])

        ts = payload["trust_score"]
        assert ts["trust_score"] is None
        assert ts["verdict"] == "inconclusive"
        assert ts["status"] == "insufficient_evidence"
        assert ts["scoring_formula_active"] is False

    def test_video_endpoint_rejects_empty_file(self, client: TestClient):
        files = {"file": ("empty.mp4", b"", "video/mp4")}
        response = client.post("/api/v1/interpretability/video", files=files)
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    def test_video_endpoint_rejects_unsupported_format(self, client: TestClient):
        files = {"file": ("notes.txt", b"hello world", "text/plain")}
        response = client.post("/api/v1/interpretability/video", files=files)
        assert response.status_code == 415
        assert "unsupported" in response.json()["detail"].lower()

    def test_video_endpoint_rejects_corrupted_video(self, client: TestClient):
        files = {"file": ("bad.mp4", b"corrupted-video-bytes", "video/mp4")}
        response = client.post("/api/v1/interpretability/video", files=files)
        assert response.status_code == 400

    def test_video_endpoint_rejects_invalid_interval(
        self, client: TestClient, sample_synthetic_video_bytes: bytes
    ):
        files = {"file": ("clip.mp4", sample_synthetic_video_bytes, "video/mp4")}
        response = client.post(
            "/api/v1/interpretability/video",
            files=files,
            data={"interval_seconds": "0"},
        )
        assert response.status_code == 422

    def test_existing_gateway_routes_remain_compatible(
        self, client: TestClient, sample_rgb_bytes: bytes
    ):
        # Health
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        # Existing ingest/image unchanged
        files = {"file": ("compat.png", sample_rgb_bytes, "image/png")}
        ingest = client.post("/api/v1/ingest/image", files=files)
        assert ingest.status_code == 200
        ingest_payload = ingest.json()
        assert ingest_payload["success"] is True
        assert ingest_payload["tensor_shape"] == [3, 224, 224]

        # Existing manifest summary unchanged
        manifest = client.get("/api/v1/manifest/summary")
        assert manifest.status_code == 200
        assert manifest.json()["total_samples"] >= 4

    def test_heatmap_data_url_encoding_validation(self):
        # Valid [0, 1] heatmap decodes to a PNG with identical spatial dimensions
        heatmap = np.linspace(0.0, 1.0, 12 * 16, dtype=np.float32).reshape(12, 16)
        data_url = interp_route._encode_heatmap_data_url(heatmap)
        assert data_url is not None
        assert data_url.startswith("data:image/png;base64,")
        raw_png = base64.b64decode(data_url.split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None
        assert decoded.shape[:2] == (12, 16)

        # Constant and slightly out-of-range heatmaps encode cleanly without crashing
        assert interp_route._encode_heatmap_data_url(np.zeros((8, 8), dtype=np.float32)) is not None
        assert interp_route._encode_heatmap_data_url(np.array([[-0.5, 1.5], [0.2, 0.8]], dtype=np.float32)) is not None

        # Invalid inputs strictly return None (never produce placeholder images)
        assert interp_route._encode_heatmap_data_url(None) is None
        assert interp_route._encode_heatmap_data_url(np.array([], dtype=np.float32).reshape(0, 0)) is None
        assert interp_route._encode_heatmap_data_url(np.ones((4,), dtype=np.float32)) is None
        assert interp_route._encode_heatmap_data_url(np.ones((4, 4, 3), dtype=np.float32)) is None
        assert interp_route._encode_heatmap_data_url(np.array([[np.nan, 0.5], [0.1, 0.2]], dtype=np.float32)) is None
        assert interp_route._encode_heatmap_data_url(np.array([[np.inf, 0.5], [0.1, 0.2]], dtype=np.float32)) is None

    def test_image_endpoint_exif_editing_signature_stays_inconclusive(
        self, client: TestClient, sample_exif_image_bytes: bytes
    ):
        files = {"file": ("edited.jpg", sample_exif_image_bytes, "image/jpeg")}
        response = client.post("/api/v1/interpretability/image", files=files)
        assert response.status_code == 200
        payload = response.json()
        json.dumps(payload)

        assert payload["exif_present"] is True
        ts = payload["trust_score"]
        assert ts["trust_score"] is None
        assert ts["verdict"] == "inconclusive"
        assert ts["status"] == "insufficient_evidence"
        assert ts["evidence_summary"]["has_editing_signature"] is True
        assert any("editing software" in w.lower() for w in ts["warnings"])

    def test_image_endpoint_rejects_invalid_params(
        self, client: TestClient, sample_rgb_bytes: bytes
    ):
        files = {"file": ("photo.png", sample_rgb_bytes, "image/png")}
        bad_dims = client.post(
            "/api/v1/interpretability/image",
            files=files,
            data={"target_width": "16", "target_height": "224"},
        )
        assert bad_dims.status_code == 422

        bad_norm = client.post(
            "/api/v1/interpretability/image",
            files=files,
            data={"normalization": "unknown_mode"},
        )
        assert bad_norm.status_code == 422

        bad_resize = client.post(
            "/api/v1/interpretability/image",
            files=files,
            data={"resize_mode": "unknown_resize"},
        )
        assert bad_resize.status_code == 422

    def test_image_endpoint_aligns_letterboxed_heatmap_to_original_size(
        self, client: TestClient, sample_rgb_bytes: bytes, monkeypatch: pytest.MonkeyPatch
    ):
        # Synthetic 224x224 heatmap with active center region
        synth_cam = np.zeros((224, 224), dtype=np.float32)
        synth_cam[38:186, :] = 0.75

        class AlignedStubPipeline:
            def __init__(self, image_preprocessor=None):
                self.image_preprocessor = image_preprocessor

            def process_image(self, image_input, align_to_original_resolution=False):
                orig_w, orig_h = image_input.original_size
                cam = (
                    cv2.resize(synth_cam, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
                    if align_to_original_resolution
                    else synth_cam
                )
                return ImageExplanation(
                    gradcam_heatmap=cam.astype(np.float32),
                    gradcam_status="generated",
                    attention_heatmap=cam.astype(np.float32),
                    attention_rollout=np.eye(5, dtype=np.float32),
                    attention_status="generated",
                    metadata={
                        "original_size": image_input.original_size,
                        "target_size": image_input.target_size,
                        "pad_offsets": image_input.pad_offsets,
                    },
                    status_message="Grad-CAM and Attention Rollout generated.",
                )

        monkeypatch.setattr(interp_route, "ImageInterpretabilityPipeline", AlignedStubPipeline)

        files = {"file": ("photo.png", sample_rgb_bytes, "image/png")}
        response = client.post(
            "/api/v1/interpretability/image",
            files=files,
            data={"align_to_original_resolution": "true"},
        )
        assert response.status_code == 200
        payload = response.json()
        interp = payload["interpretability"]
        # sample_rgb_bytes is 300x200 (W x H) -> heatmap array shape is [H, W] = [200, 300]
        assert interp["gradcam_shape"] == [200, 300]
        assert interp["attention_heatmap_shape"] == [200, 300]
        raw_png = base64.b64decode(interp["gradcam_heatmap_data_url"].split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape[:2] == (200, 300)
        assert payload["trust_score"]["trust_score"] is None
        assert payload["trust_score"]["verdict"] == "inconclusive"

    def test_video_endpoint_encodes_per_frame_heatmaps_and_handles_partial_failures(
        self, client: TestClient, sample_synthetic_video_bytes: bytes, monkeypatch: pytest.MonkeyPatch
    ):
        frame_heatmap = np.linspace(0.0, 1.0, 16 * 20, dtype=np.float32).reshape(16, 20)

        class StubVideoIntegration:
            def __init__(self, frame_extractor=None):
                self.frame_extractor = frame_extractor

            def process_video(
                self,
                video_path,
                interval_seconds=1.0,
                max_frames=16,
                align_to_original_resolution=True,
                raise_on_error=False,
            ):
                return VideoInterpretabilityResult(
                    video_path=video_path,
                    success=True,
                    status="partial",
                    fps=24.0,
                    total_video_frames=24,
                    duration_seconds=1.0,
                    interval_seconds=interval_seconds,
                    resolution=(20, 16),
                    extracted_count=2,
                    frames=[
                        AnalyzedFrame(
                            frame_number=0,
                            timestamp_seconds=0.0,
                            width=20,
                            height=16,
                            explanation=ImageExplanation(
                                gradcam_heatmap=frame_heatmap,
                                gradcam_status="generated",
                                attention_heatmap=frame_heatmap,
                                attention_rollout=np.eye(5, dtype=np.float32),
                                attention_status="generated",
                                status_message="Generated both heatmaps.",
                            ),
                            status="analyzed",
                        ),
                        AnalyzedFrame(
                            frame_number=12,
                            timestamp_seconds=0.5,
                            width=20,
                            height=16,
                            explanation=None,
                            status="error",
                            error="Simulated decode failure on frame 12",
                        ),
                    ],
                    gradcam_available=True,
                    attention_available=True,
                    gradcam_status="partial",
                    attention_status="partial",
                    status_message="Analyzed 1/2 frames with 1 failure.",
                    summary={"total_frames": 2, "analyzed_count": 1, "error_count": 1},
                )

        monkeypatch.setattr(interp_route, "VideoInterpretabilityIntegration", StubVideoIntegration)

        files = {"file": ("clip.mp4", sample_synthetic_video_bytes, "video/mp4")}
        response = client.post("/api/v1/interpretability/video", files=files)
        assert response.status_code == 200
        payload = response.json()
        json.dumps(payload)

        assert payload["status"] == "partial"
        assert len(payload["frames"]) == 2
        f0, f1 = payload["frames"]

        assert f0["is_analyzed"] is True
        assert f0["gradcam_available"] is True
        assert f0["attention_available"] is True
        assert f0["gradcam_heatmap_data_url"].startswith("data:image/png;base64,")
        assert f0["attention_heatmap_data_url"].startswith("data:image/png;base64,")
        raw_png = base64.b64decode(f0["gradcam_heatmap_data_url"].split(",", 1)[1])
        decoded = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape[:2] == (16, 20)

        assert f1["is_analyzed"] is False
        assert f1["status"] == "error"
        assert f1["gradcam_heatmap_data_url"] is None
        assert f1["attention_heatmap_data_url"] is None
        assert "frame 12" in f1["error"].lower()

        ts = payload["trust_score"]
        assert ts["trust_score"] is None
        assert ts["verdict"] == "inconclusive"
        assert ts["status"] == "insufficient_evidence"
        assert ts["evidence_summary"]["failed_count"] == 1
        assert ts["evidence_summary"]["analysis_coverage"] == 0.5

    def test_video_endpoint_rejects_invalid_max_frames_and_non_finite_interval(
        self, client: TestClient, sample_synthetic_video_bytes: bytes
    ):
        files = {"file": ("clip.mp4", sample_synthetic_video_bytes, "video/mp4")}
        assert client.post("/api/v1/interpretability/video", files=files, data={"max_frames": "0"}).status_code == 422
        assert client.post("/api/v1/interpretability/video", files=files, data={"max_frames": "129"}).status_code == 422
        assert client.post("/api/v1/interpretability/video", files=files, data={"interval_seconds": "-1"}).status_code == 422
        assert client.post("/api/v1/interpretability/video", files=files, data={"interval_seconds": "nan"}).status_code == 422
        assert client.post("/api/v1/interpretability/video", files=files, data={"interval_seconds": "inf"}).status_code == 422
