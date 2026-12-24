"""
TruthLens — Tests for the Multi-Branch Feature Extractor & Adapter Pipeline
Author: Pratham Yadav
Sprint: Feature-branch support for the Fusion Engine (User Story 4 - Part 2).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from backend.fusion.engine import fusion_engine
from backend.fusion.feature_extractor import (
    ExtractionConfig,
    MultiBranchFeatureExtractor,
)


def _mock_clip_probe(fail: bool = False):
    def _probe(path: str):
        if fail:
            raise RuntimeError("clip failure")
        return SimpleNamespace(
            cls_embedding=np.ones(768, dtype=np.float32),
            synthetic_prob=0.82,
        )

    return SimpleNamespace(probe=_probe)


def _mock_dire_analyzer(fail: bool = False):
    def _analyze(path: str, num_steps: int = 15):
        if fail:
            raise RuntimeError("dire failure")
        return SimpleNamespace(
            residual_map=np.full((64, 64), 0.25, dtype=np.float32),
            diffusion_score=0.74,
            mse=0.015,
        )

    return SimpleNamespace(analyze=_analyze)


def _mock_video_loader(num_frames: int = 6):
    def _load(path: str, n: int):
        if num_frames == 0:
            return np.zeros((0, 64, 64, 3), dtype=np.uint8)
        return np.zeros((num_frames, 64, 64, 3), dtype=np.uint8)

    return _load


def _mock_face_pipeline():
    return SimpleNamespace(
        process_frames=lambda frames: SimpleNamespace(aligned_frames=frames)
    )


def _mock_video_backbone(fail: bool = False):
    def _predict(aligned):
        if fail:
            raise RuntimeError("backbone failure")
        t = aligned.shape[0]
        return SimpleNamespace(
            frame_embeddings=np.ones((t, 512), dtype=np.float32),
            frame_scores=[0.1 * (i + 1) for i in range(t)],
        )

    return SimpleNamespace(predict_video_sequence=_predict)


def _mock_noise_extractor(fail: bool = False):
    def _analyze(aligned):
        if fail:
            raise RuntimeError("noise failure")
        t = aligned.shape[0]
        return SimpleNamespace(
            temporal_inconsistency_score=0.55,
            mean_noise_energy=0.02,
            face_bg_noise_discrepancy=0.25,
            frame_noise_energies=[0.02] * t,
        )

    return SimpleNamespace(analyze_sequence=_analyze)


@pytest.mark.unit
class TestMultiBranchFeatureExtractor:
    def test_extract_image_all_branches(self):
        ext = MultiBranchFeatureExtractor(
            clip_probe=_mock_clip_probe(),
            dire_analyzer=_mock_dire_analyzer(),
        )
        res = ext.extract_image("dummy.png", "img_1")
        assert res.sample_id == "img_1"
        assert res.branches_extracted == ["image", "diffusion"]
        assert res.errors == {}
        assert res.elapsed_ms >= 0.0
        assert res.fusion_input.image is not None
        assert res.fusion_input.diffusion is not None
        assert len(res.fusion_input.image.cls_embedding) == 768

        # End-to-end check with FusionEngine
        out = fusion_engine.run(res.fusion_input)
        assert out.sample_id == "img_1"
        assert set(out.branches_used) == {"image", "diffusion"}

    def test_extract_image_partial_fallback(self):
        ext = MultiBranchFeatureExtractor(
            clip_probe=_mock_clip_probe(),
            dire_analyzer=_mock_dire_analyzer(fail=True),
        )
        res = ext.extract_image("dummy.png", "img_2")
        assert res.branches_extracted == ["image"]
        assert "diffusion" in res.errors
        assert res.fusion_input.image is not None
        assert res.fusion_input.diffusion is None

    def test_extract_image_all_fail_raises(self):
        ext = MultiBranchFeatureExtractor(
            clip_probe=_mock_clip_probe(fail=True),
            dire_analyzer=_mock_dire_analyzer(fail=True),
        )
        with pytest.raises(RuntimeError, match="All enabled image branches failed"):
            ext.extract_image("dummy.png", "img_fail")

    def test_extract_video_all_branches(self):
        ext = MultiBranchFeatureExtractor(
            video_loader=_mock_video_loader(num_frames=5),
            face_pipeline=_mock_face_pipeline(),
            video_backbone=_mock_video_backbone(),
            noise_extractor=_mock_noise_extractor(),
        )
        res = ext.extract_video("dummy.mp4", "vid_1")
        assert res.branches_extracted == ["video", "noise"]
        assert res.errors == {}
        assert len(res.fusion_input.video.frame_scores) == 5
        assert len(res.fusion_input.noise.frame_noise_energies) == 5

        out = fusion_engine.run(res.fusion_input)
        assert out.sample_id == "vid_1"
        assert set(out.branches_used) == {"video", "noise"}

    def test_extract_video_empty_frames_raises(self):
        ext = MultiBranchFeatureExtractor(
            video_loader=_mock_video_loader(num_frames=0),
            face_pipeline=_mock_face_pipeline(),
            video_backbone=_mock_video_backbone(),
            noise_extractor=_mock_noise_extractor(),
        )
        with pytest.raises(ValueError, match="No frames could be read"):
            ext.extract_video("empty.mp4", "vid_empty")

    def test_extract_video_partial_fallback(self):
        ext = MultiBranchFeatureExtractor(
            video_loader=_mock_video_loader(num_frames=4),
            face_pipeline=_mock_face_pipeline(),
            video_backbone=_mock_video_backbone(fail=True),
            noise_extractor=_mock_noise_extractor(),
        )
        res = ext.extract_video("dummy.mp4", "vid_2")
        assert res.branches_extracted == ["noise"]
        assert "video" in res.errors
        assert res.fusion_input.video is None
        assert res.fusion_input.noise is not None

    def test_extract_batch_mixed_and_failures(self):
        ext = MultiBranchFeatureExtractor(
            config=ExtractionConfig(enable_dire=False),
            clip_probe=_mock_clip_probe(),
            dire_analyzer=_mock_dire_analyzer(),
            video_loader=_mock_video_loader(num_frames=4),
            face_pipeline=_mock_face_pipeline(),
            video_backbone=_mock_video_backbone(),
            noise_extractor=_mock_noise_extractor(),
        )
        batch = ext.extract_batch(
            [
                {"sample_id": "i1", "media_type": "image", "file_path": "a.png"},
                {"sample_id": "v1", "media_type": "video", "file_path": "b.mp4"},
                {"sample_id": "bad", "media_type": "audio", "file_path": "c.wav"},
            ]
        )
        assert len(batch["results"]) == 2
        assert batch["results"][0].branches_extracted == ["image"]
        assert batch["results"][1].branches_extracted == ["video", "noise"]
        assert "bad" in batch["failed"]
