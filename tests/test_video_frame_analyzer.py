"""
TruthLens - Unit Tests for Video Frame Analysis
User Story 3: Interpretability Support (Part 4 - Video Frame Analysis)
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Generator, List
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from backend.data.image_preprocessor import ImagePreprocessor
from backend.interpretability import (
    AnalyzedFrame as ExportedAnalyzedFrame,
    VideoFrameAnalysisResult as ExportedVideoFrameAnalysisResult,
    VideoFrameAnalyzer as ExportedVideoFrameAnalyzer,
    analyze_video_frames as exported_analyze_video_frames,
)
from backend.interpretability.attention_rollout import AttentionRolloutEngine
from backend.interpretability.gradcam import GradCAMEngine
from backend.interpretability.image_integration import (
    ImageExplanation,
    ImageInterpretabilityPipeline,
)
from backend.interpretability.video_frame_analyzer import (
    AnalyzedFrame,
    VideoFrameAnalysisResult,
    VideoFrameAnalyzer,
    analyze_video_frames,
)
from backend.interpretability.video_frame_extractor import (
    ExtractedFrame,
    InvalidVideoError,
    UnsupportedVideoFormatError,
    VideoExtractionResult,
    VideoFrameExtractor,
)


@pytest.fixture
def multi_second_video_path() -> Generator[str, None, None]:
    """Create a deterministic 2-second (48-frame at 24fps) 160x120 MP4 test video."""
    fd, temp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)

    width, height = 160, 120
    fps = 24.0
    total_frames = 48

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(temp_path, fourcc, fps, (width, height))

    for idx in range(total_frames):
        frame_bgr = np.zeros((height, width, 3), dtype=np.uint8)
        if idx < 12:
            frame_bgr[:, :] = (200, 20, 20)
        elif idx < 24:
            frame_bgr[:, :] = (20, 200, 20)
        elif idx < 36:
            frame_bgr[:, :] = (20, 20, 200)
        else:
            frame_bgr[:, :] = (200, 200, 20)
        writer.write(frame_bgr)

    writer.release()
    yield temp_path

    if os.path.exists(temp_path):
        try:
            os.remove(temp_path)
        except OSError:
            pass


@pytest.fixture
def sample_extracted_frames() -> List[ExtractedFrame]:
    """Create 3 ordered synthetic RGB ExtractedFrame objects."""
    frames: List[ExtractedFrame] = []
    specs = [
        (0, 0.0, [200, 30, 30]),
        (12, 0.5, [30, 200, 30]),
        (24, 1.0, [30, 30, 200]),
    ]
    for frame_num, timestamp, rgb in specs:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :] = rgb
        frames.append(
            ExtractedFrame(
                frame_number=frame_num,
                timestamp_seconds=timestamp,
                image=img,
                width=160,
                height=120,
            )
        )
    return frames


@pytest.fixture
def synthetic_attention_layers() -> List[np.ndarray]:
    """Generate 2 layers of synthetic multi-head attention matrices (17 tokens = CLS + 4x4)."""
    rng = np.random.RandomState(7)
    layers: List[np.ndarray] = []
    for _ in range(2):
        raw = rng.uniform(0.1, 1.0, (4, 17, 17)).astype(np.float32)
        exp = np.exp(raw - np.max(raw, axis=-1, keepdims=True))
        layers.append(exp / np.sum(exp, axis=-1, keepdims=True))
    return layers


@pytest.mark.unit
class TestVideoFrameAnalyzerSetupAndDefaults:
    """Tests for initialization, package exports, and default no-model behavior."""

    def test_package_exports(self):
        assert ExportedAnalyzedFrame is AnalyzedFrame
        assert ExportedVideoFrameAnalysisResult is VideoFrameAnalysisResult
        assert ExportedVideoFrameAnalyzer is VideoFrameAnalyzer
        assert exported_analyze_video_frames is analyze_video_frames

    def test_default_initialization_reuses_existing_components(self):
        analyzer = VideoFrameAnalyzer()
        assert isinstance(analyzer.frame_extractor, VideoFrameExtractor)
        assert isinstance(analyzer.image_pipeline, ImageInterpretabilityPipeline)
        assert analyzer.image_pipeline.gradcam_engine is None
        assert analyzer.image_pipeline.attention_rollout_engine is None
        assert isinstance(analyzer.image_pipeline.image_preprocessor, ImagePreprocessor)

    def test_conflicting_pipeline_and_engine_args_raise_value_error(self):
        pipeline = ImageInterpretabilityPipeline()
        mock_engine = MagicMock(spec=GradCAMEngine)
        with pytest.raises(ValueError, match="either image_pipeline"):
            VideoFrameAnalyzer(image_pipeline=pipeline, gradcam_engine=mock_engine)

    def test_analyze_video_without_models_preserves_order_and_truthful_status(
        self, multi_second_video_path: str
    ):
        analyzer = VideoFrameAnalyzer()
        result = analyzer.analyze_video(
            multi_second_video_path,
            interval_seconds=0.5,
        )

        assert isinstance(result, VideoFrameAnalysisResult)
        assert result.video_path == multi_second_video_path
        assert result.fps == pytest.approx(24.0)
        assert result.total_video_frames == 48
        assert result.duration_seconds == pytest.approx(2.0)
        assert result.interval_seconds == 0.5
        assert result.resolution == (160, 120)

        assert result.total_frames == 4
        assert result.analyzed_count == 4
        assert result.failed_count == 0
        assert result.frame_numbers == [0, 12, 24, 36]
        assert result.timestamps == [0.0, 0.5, 1.0, 1.5]
        assert result.gradcam_available is False
        assert result.attention_available is False

        for frame in result.frames:
            assert isinstance(frame, AnalyzedFrame)
            assert frame.is_analyzed is True
            assert frame.status == "analyzed"
            assert frame.error is None
            assert frame.width == 160
            assert frame.height == 120
            assert isinstance(frame.explanation, ImageExplanation)
            assert frame.explanation.gradcam_available is False
            assert frame.explanation.attention_available is False
            assert "unavailable" in frame.explanation.gradcam_status.lower()
            assert "unavailable" in frame.explanation.attention_status.lower()
            assert frame.explanation.metadata["original_size"] == (160, 120)
            assert frame.explanation.metadata["noise_residual_present"] is True

    def test_analyze_video_with_pathlib_and_max_frames(self, multi_second_video_path: str):
        result = analyze_video_frames(
            Path(multi_second_video_path),
            interval_seconds=0.25,
            max_frames=3,
        )

        assert result.total_frames == 3
        assert result.analyzed_count == 3
        assert result.frame_numbers == [0, 6, 12]
        assert result.timestamps == [0.0, 0.25, 0.5]

    def test_analyze_extraction_result_and_frame_sequence(
        self,
        multi_second_video_path: str,
        sample_extracted_frames: List[ExtractedFrame],
    ):
        extractor = VideoFrameExtractor(interval_seconds=1.0)
        extraction = extractor.extract(multi_second_video_path)

        res_from_extraction = analyze_video_frames(extraction)
        assert res_from_extraction.video_path == multi_second_video_path
        assert res_from_extraction.frame_numbers == [0, 24]
        assert res_from_extraction.timestamps == [0.0, 1.0]
        assert res_from_extraction.analyzed_count == 2

        res_from_frames = analyze_video_frames(sample_extracted_frames)
        assert res_from_frames.video_path is None
        assert res_from_frames.frame_numbers == [0, 12, 24]
        assert res_from_frames.timestamps == [0.0, 0.5, 1.0]
        assert res_from_frames.analyzed_count == 3


@pytest.mark.unit
class TestVideoFrameAnalyzerInterpretability:
    """Tests for Grad-CAM, Attention Rollout, and spatial alignment on extracted frames."""

    def test_mock_gradcam_and_original_resolution_alignment(
        self, sample_extracted_frames: List[ExtractedFrame]
    ):
        mock_gradcam = MagicMock(spec=GradCAMEngine)
        mock_gradcam.is_available.return_value = True

        def fake_heatmap(input_tensor, target_class=None, target_size=None):
            h, w = target_size if target_size is not None else (224, 224)
            return np.full((h, w), 0.75, dtype=np.float32)

        mock_gradcam.generate_heatmap.side_effect = fake_heatmap

        analyzer = VideoFrameAnalyzer(gradcam_engine=mock_gradcam)
        result = analyzer.analyze_frames(
            sample_extracted_frames,
            target_class=1,
            align_to_original_resolution=True,
        )

        assert result.analyzed_count == 3
        assert result.gradcam_available is True
        assert result.summary["gradcam_generated_count"] == 3
        assert mock_gradcam.generate_heatmap.call_count == 3

        for frame in result.frames:
            assert frame.gradcam_available is True
            assert frame.explanation is not None
            assert frame.explanation.gradcam_status == "generated"
            # Original frame resolution is (width=160, height=120) -> shape (120, 160)
            assert frame.explanation.gradcam_heatmap.shape == (120, 160)
            assert frame.explanation.prediction == {"target_class": 1}

    def test_per_frame_attention_rollout_matrices_and_partial_list(
        self,
        sample_extracted_frames: List[ExtractedFrame],
        synthetic_attention_layers: List[np.ndarray],
    ):
        analyzer = VideoFrameAnalyzer()
        # Provide attention matrices for frame 0, None for frame 1, and omit frame 2
        result = analyzer.analyze_frames(
            sample_extracted_frames,
            frame_attention_matrices=[synthetic_attention_layers, None],
            grid_size=(4, 4),
            align_to_original_resolution=True,
        )

        assert result.analyzed_count == 3
        assert result.attention_available is True
        assert result.summary["attention_generated_count"] == 1

        f0, f1, f2 = result.frames
        assert f0.attention_available is True
        assert f0.explanation is not None
        assert f0.explanation.attention_status == "generated"
        assert f0.explanation.attention_rollout.shape == (17, 17)
        assert f0.explanation.attention_heatmap.shape == (120, 160)

        assert f1.attention_available is False
        assert f2.attention_available is False

    def test_mock_attention_rollout_engine_per_frame(
        self, sample_extracted_frames: List[ExtractedFrame]
    ):
        mock_attn = MagicMock(spec=AttentionRolloutEngine)
        mock_attn.is_available.return_value = True
        mock_attn.generate_rollout.return_value = np.eye(17, dtype=np.float32)
        mock_attn.generate_heatmap.return_value = np.ones((224, 224), dtype=np.float32)

        analyzer = VideoFrameAnalyzer(attention_rollout_engine=mock_attn)
        result = analyzer.analyze_frames(sample_extracted_frames)

        assert result.attention_available is True
        assert result.summary["attention_generated_count"] == 3
        assert mock_attn.generate_rollout.call_count == 3
        assert mock_attn.generate_heatmap.call_count == 3


@pytest.mark.unit
class TestVideoFrameAnalyzerErrorAndEdgeHandling:
    """Tests for missing frames, invalid inputs, and per-frame error isolation."""

    def test_empty_frame_sequence_and_empty_extraction_result(self):
        analyzer = VideoFrameAnalyzer()

        empty_seq_result = analyzer.analyze_frames([])
        assert empty_seq_result.total_frames == 0
        assert empty_seq_result.analyzed_count == 0
        assert empty_seq_result.failed_count == 0
        assert "no frames available" in empty_seq_result.status_message.lower()

        empty_extraction = VideoExtractionResult(
            video_path="sample.mp4",
            fps=24.0,
            total_frames=0,
            duration_seconds=0.0,
            interval_seconds=1.0,
            resolution=(160, 120),
            frames=[],
        )
        empty_ext_result = analyzer.analyze_extraction_result(empty_extraction)
        assert empty_ext_result.total_frames == 0
        assert empty_ext_result.video_path == "sample.mp4"
        assert "no frames available" in empty_ext_result.status_message.lower()

    def test_missing_frame_slots_isolated_without_stopping_other_frames(
        self, sample_extracted_frames: List[ExtractedFrame]
    ):
        missing_image_frame = ExtractedFrame(
            frame_number=12,
            timestamp_seconds=0.5,
            image=None,  # type: ignore[arg-type]
            width=160,
            height=120,
        )
        empty_array_frame = ExtractedFrame(
            frame_number=18,
            timestamp_seconds=0.75,
            image=np.empty((0, 0, 3), dtype=np.uint8),
            width=0,
            height=0,
        )

        frames = [
            sample_extracted_frames[0],
            None,
            missing_image_frame,
            empty_array_frame,
            sample_extracted_frames[2],
        ]

        result = analyze_video_frames(frames)

        assert result.total_frames == 5
        assert result.analyzed_count == 2
        assert result.failed_count == 3
        assert result.summary["missing_count"] == 3
        assert result.frame_numbers == [0, None, 12, 18, 24]
        assert result.timestamps == [0.0, None, 0.5, 0.75, 1.0]

        assert result.frames[0].is_analyzed is True
        assert result.frames[1].status == "missing"
        assert "none" in (result.frames[1].error or "").lower()
        assert result.frames[2].status == "missing"
        assert result.frames[3].status == "missing"
        assert result.frames[4].is_analyzed is True

    def test_invalid_frames_isolated_while_valid_frames_succeed(
        self, sample_extracted_frames: List[ExtractedFrame]
    ):
        wrong_channels = ExtractedFrame(
            frame_number=6,
            timestamp_seconds=0.25,
            image=np.zeros((120, 160), dtype=np.uint8),
            width=160,
            height=120,
        )
        float_with_nan = ExtractedFrame(
            frame_number=9,
            timestamp_seconds=0.375,
            image=np.full((120, 160, 3), np.nan, dtype=np.float32),
            width=160,
            height=120,
        )
        bad_frame_num = ExtractedFrame(
            frame_number=-1,
            timestamp_seconds=0.6,
            image=np.zeros((120, 160, 3), dtype=np.uint8),
            width=160,
            height=120,
        )
        bad_timestamp = ExtractedFrame(
            frame_number=15,
            timestamp_seconds=-0.5,
            image=np.zeros((120, 160, 3), dtype=np.uint8),
            width=160,
            height=120,
        )

        frames = [
            sample_extracted_frames[0],
            "not_an_extracted_frame",  # type: ignore[list-item]
            wrong_channels,
            float_with_nan,
            bad_frame_num,
            bad_timestamp,
            sample_extracted_frames[2],
        ]

        result = analyze_video_frames(frames)

        assert result.total_frames == 7
        assert result.analyzed_count == 2
        assert result.summary["invalid_count"] == 5
        assert result.frames[0].is_analyzed is True
        assert result.frames[1].status == "invalid"
        assert result.frames[2].status == "invalid"
        assert result.frames[3].status == "invalid"
        assert result.frames[4].status == "invalid"
        assert result.frames[5].status == "invalid"
        assert result.frames[6].is_analyzed is True
        assert result.frames[6].frame_number == 24
        assert result.frames[6].timestamp_seconds == 1.0

    def test_pipeline_exception_and_explanation_error_isolated_per_frame(
        self, sample_extracted_frames: List[ExtractedFrame]
    ):
        mock_pipeline = MagicMock(spec=ImageInterpretabilityPipeline)
        ok_explanation = ImageExplanation(
            gradcam_status="unavailable",
            attention_status="unavailable",
            status_message="OK",
        )
        err_explanation = ImageExplanation(
            gradcam_status="skipped",
            attention_status="skipped",
            error="Invalid image tensor: NaN",
            status_message="Skipped",
        )
        mock_pipeline.process_image.side_effect = [
            ok_explanation,
            RuntimeError("Synthetic per-frame failure"),
            err_explanation,
        ]

        analyzer = VideoFrameAnalyzer(image_pipeline=mock_pipeline)
        result = analyzer.analyze_frames(sample_extracted_frames)

        assert result.total_frames == 3
        assert result.analyzed_count == 1
        assert result.failed_count == 2
        assert result.summary["error_count"] == 2
        assert result.frame_numbers == [0, 12, 24]
        assert result.timestamps == [0.0, 0.5, 1.0]

        assert result.frames[0].is_analyzed is True
        assert result.frames[1].status == "error"
        assert "Synthetic per-frame failure" in (result.frames[1].error or "")
        assert result.frames[2].status == "error"
        assert result.frames[2].error == "Invalid image tensor: NaN"

    def test_gradcam_error_on_single_frame_is_isolated(
        self, sample_extracted_frames: List[ExtractedFrame]
    ):
        mock_gradcam = MagicMock(spec=GradCAMEngine)
        mock_gradcam.is_available.return_value = True
        mock_gradcam.generate_heatmap.side_effect = [
            np.ones((224, 224), dtype=np.float32),
            RuntimeError("Hook failure on frame 12"),
            np.ones((224, 224), dtype=np.float32),
        ]

        analyzer = VideoFrameAnalyzer(gradcam_engine=mock_gradcam)
        result = analyzer.analyze_frames(sample_extracted_frames)

        assert result.analyzed_count == 3
        assert result.summary["gradcam_generated_count"] == 2
        assert result.summary["technique_error_count"] == 1
        assert result.frames[0].gradcam_available is True
        assert result.frames[1].gradcam_available is False
        assert "Hook failure on frame 12" in result.frames[1].explanation.gradcam_status
        assert result.frames[2].gradcam_available is True

    def test_invalid_top_level_inputs_raise_expected_exceptions(self, tmp_path: Path):
        analyzer = VideoFrameAnalyzer()

        with pytest.raises(ValueError):
            analyze_video_frames(None)  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            analyze_video_frames(12345)  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            analyzer.analyze_frames(None)  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            analyzer.analyze_frames("not_a_frame_sequence")  # type: ignore[arg-type]

        with pytest.raises(ValueError):
            analyzer.analyze_extraction_result(None)  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            analyzer.analyze_extraction_result("not_an_extraction")  # type: ignore[arg-type]

        with pytest.raises(TypeError):
            analyzer.analyze_frames([], frame_attention_matrices="invalid")  # type: ignore[arg-type]

        with pytest.raises(FileNotFoundError):
            analyzer.analyze_video("nonexistent_video.mp4")

        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("not video", encoding="utf-8")
        with pytest.raises(UnsupportedVideoFormatError):
            analyzer.analyze_video(bad_ext)

        corrupt_mp4 = tmp_path / "corrupt.mp4"
        corrupt_mp4.write_bytes(b"corrupt_payload")
        with pytest.raises(InvalidVideoError):
            analyzer.analyze_video(corrupt_mp4)

    def test_to_dict_is_json_serializable(self, multi_second_video_path: str):
        result = analyze_video_frames(multi_second_video_path, interval_seconds=1.0)
        payload = result.to_dict()

        serialized = json.dumps(payload)
        decoded = json.loads(serialized)

        assert decoded["total_frames"] == 2
        assert decoded["analyzed_count"] == 2
        assert decoded["resolution"] == [160, 120]
        assert decoded["frames"][0]["frame_number"] == 0
        assert decoded["frames"][0]["timestamp_seconds"] == 0.0
        assert decoded["frames"][1]["frame_number"] == 24
        assert decoded["frames"][1]["timestamp_seconds"] == 1.0
        assert decoded["frames"][1]["explanation"]["metadata"]["original_size"] == [160, 120]
