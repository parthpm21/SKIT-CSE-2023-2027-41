"""
TruthLens - Integration Tests for Part 7A: Backend Interpretability & Trust Score API
"""

from __future__ import annotations

import json
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.gateway.routes import interpretability as interp_route
from backend.interpretability.image_integration import ImageExplanation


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
