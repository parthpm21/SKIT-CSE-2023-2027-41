"""
TruthLens - Unit Tests for Video Interpretability Integration
User Story 3: Interpretability Support (Part 5 - Video Interpretability Integration)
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
    VideoInterpretabilityIntegration as ExportedVideoInterpretabilityIntegration,
    VideoInterpretabilityResult as ExportedVideoInterpretabilityResult,
    explain_video as exported_explain_video,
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
)
from backend.interpretability.video_frame_extractor import (
    ExtractedFrame,
    InvalidVideoError,
    UnsupportedVideoFormatError,
    VideoExtractionResult,
    VideoFrameExtractor,
)
from backend.interpretability.video_interpretability import (
    VideoInterpretabilityIntegration,
    VideoInterpretabilityResult,
    explain_video,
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
def sample_extraction_result() -> VideoExtractionResult:
    """Create a deterministic Part 3 VideoExtractionResult with 3 ordered frames."""
    specs = [
        (0, 0.0, [200, 30, 30]),
        (12, 0.5, [30, 200, 30]),
        (24, 1.0, [30, 30, 200]),
    ]
    frames: List[ExtractedFrame] = []
    for frame_num, ts, rgb in specs:
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[:, :] = rgb
        frames.append(
            ExtractedFrame(
                frame_number=frame_num,
                timestamp_seconds=ts,
                image=img,
                width=160,
                height=120,
            )
        )
    return VideoExtractionResult(
        video_path="synthetic_clip.mp4",
        fps=24.0,
        total_frames=36,
        duration_seconds=1.5,
        interval_seconds=0.5,
        resolution=(160, 120),
        frames=frames,
    )


@pytest.fixture
def synthetic_attention_layers() -> List[np.ndarray]:
    """Generate 2 layers of synthetic multi-head attention matrices (17 tokens = CLS + 4x4)."""
    rng = np.random.RandomState(11)
    layers: List[np.ndarray] = []
    for _ in range(2):
        raw = rng.uniform(0.1, 1.0, (4, 17, 17)).astype(np.float32)
        exp = np.exp(raw - np.max(raw, axis=-1, keepdims=True))
        layers.append(exp / np.sum(exp, axis=-1, keepdims=True))
    return layers


@pytest.mark.unit
class TestVideoInterpretabilityIntegrationWiring:
    """Tests for initialization, package exports, and Part 3 -> Part 4 wiring."""

    def test_package_exports(self):
        assert ExportedVideoInterpretabilityIntegration is VideoInterpretabilityIntegration
        assert ExportedVideoInterpretabilityResult is VideoInterpretabilityResult
        assert exported_explain_video is explain_video

    def test_default_initialization_reuses_parts_3_and_4(self):
        integration = VideoInterpretabilityIntegration()
        assert isinstance(integration.frame_extractor, VideoFrameExtractor)
        assert isinstance(integration.frame_analyzer, VideoFrameAnalyzer)
        assert integration.frame_analyzer.frame_extractor is integration.frame_extractor
        assert isinstance(integration.frame_analyzer.image_pipeline, ImageInterpretabilityPipeline)
        assert isinstance(
            integration.frame_analyzer.image_pipeline.image_preprocessor,
            ImagePreprocessor,
        )

    def test_conflicting_analyzer_and_engine_args_raise_value_error(self):
        analyzer = VideoFrameAnalyzer()
        mock_gradcam = MagicMock(spec=GradCAMEngine)
        with pytest.raises(ValueError, match="either frame_analyzer"):
            VideoInterpretabilityIntegration(
                frame_analyzer=analyzer,
                gradcam_engine=mock_gradcam,
            )

    def test_part3_extractor_connected_to_part4_analyzer(
        self, sample_extraction_result: VideoExtractionResult
    ):
        mock_extractor = MagicMock(spec=VideoFrameExtractor)
        mock_extractor.extract.return_value = sample_extraction_result

        real_analyzer = VideoFrameAnalyzer(frame_extractor=mock_extractor)
        spy_analyze = MagicMock(wraps=real_analyzer.analyze_extraction_result)
        real_analyzer.analyze_extraction_result = spy_analyze  # type: ignore[method-assign]

        integration = VideoInterpretabilityIntegration(
            frame_extractor=mock_extractor,
            frame_analyzer=real_analyzer,
        )
        result = integration.process_video(
            "synthetic_clip.mp4",
            interval_seconds=0.5,
            max_frames=3,
        )

        mock_extractor.extract.assert_called_once_with(
            video_path="synthetic_clip.mp4",
            interval_seconds=0.5,
            max_frames=3,
        )
        spy_analyze.assert_called_once()
        assert spy_analyze.call_args.kwargs["extraction_result"] is sample_extraction_result
        assert result.success is True
        assert result.status == "completed"
        assert result.extraction_result is sample_extraction_result
        assert result.analysis_result is not None


@pytest.mark.unit
class TestVideoInterpretabilityEndToEndAndMethods:
    """Tests for end-to-end execution, frame ordering, Grad-CAM, Attention Rollout, and no-model honesty."""

    def test_successful_integration_without_models_honest_status(
        self, multi_second_video_path: str
    ):
        result = explain_video(multi_second_video_path, interval_seconds=0.5)

        assert isinstance(result, VideoInterpretabilityResult)
        assert result.success is True
        assert result.status == "completed"
        assert result.error is None
        assert result.errors == []
        assert result.has_errors is False

        assert result.video_path == multi_second_video_path
        assert result.fps == pytest.approx(24.0)
        assert result.total_video_frames == 48
        assert result.duration_seconds == pytest.approx(2.0)
        assert result.interval_seconds == 0.5
        assert result.resolution == (160, 120)

        assert result.extracted_count == 4
        assert result.total_frames == 4
        assert result.analyzed_count == 4
        assert result.failed_count == 0
        assert result.frame_numbers == [0, 12, 24, 36]
        assert result.timestamps == [0.0, 0.5, 1.0, 1.5]
        assert result.frame_numbers == sorted(result.frame_numbers)
        assert result.timestamps == sorted(result.timestamps)

        assert result.gradcam_available is False
        assert result.attention_available is False
        assert "unavailable" in result.gradcam_status.lower()
        assert "unavailable" in result.attention_status.lower()

        for frame in result.frames:
            assert isinstance(frame, AnalyzedFrame)
            assert frame.is_analyzed is True
            assert frame.explanation is not None
            assert frame.explanation.gradcam_heatmap is None
            assert frame.explanation.attention_heatmap is None
            assert frame.explanation.attention_rollout is None

    def test_uninitialized_engines_are_reported_unavailable(self, multi_second_video_path: str):
        gradcam = GradCAMEngine(model=None, target_layer=None)
        attention = AttentionRolloutEngine(model=None, target_layers=None)

        result = explain_video(
            multi_second_video_path,
            interval_seconds=1.0,
            gradcam_engine=gradcam,
            attention_rollout_engine=attention,
        )

        assert result.success is True
        assert result.status == "completed"
        assert result.gradcam_available is False
        assert result.attention_available is False
        assert "unavailable" in result.gradcam_status.lower()
        assert "unavailable" in result.attention_status.lower()
        assert result.summary["gradcam_engine_available"] is False
        assert result.summary["attention_engine_available"] is False

    def test_gradcam_integration_with_mock_engine_preserves_order_and_alignment(
        self, multi_second_video_path: str
    ):
        mock_gradcam = MagicMock(spec=GradCAMEngine)
        mock_gradcam.is_available.return_value = True

        call_counter = {"n": 0}

        def generate_distinct_heatmap(input_tensor, target_class=None, target_size=None):
            call_counter["n"] += 1
            h, w = target_size if target_size is not None else (224, 224)
            return np.full((h, w), fill_value=0.1 * call_counter["n"], dtype=np.float32)

        mock_gradcam.generate_heatmap.side_effect = generate_distinct_heatmap

        result = explain_video(
            Path(multi_second_video_path),
            interval_seconds=0.5,
            max_frames=3,
            gradcam_engine=mock_gradcam,
            target_class=1,
            align_to_original_resolution=True,
        )

        assert result.success is True
        assert result.status == "completed"
        assert result.frame_numbers == [0, 12, 24]
        assert result.timestamps == [0.0, 0.5, 1.0]
        assert result.gradcam_available is True
        assert result.gradcam_status == "generated"
        assert result.attention_available is False
        assert result.summary["gradcam_generated_count"] == 3
        assert result.summary["gradcam_engine_available"] is True
        assert mock_gradcam.generate_heatmap.call_count == 3

        for idx, frame in enumerate(result.frames, start=1):
            assert frame.gradcam_available is True
            assert frame.explanation is not None
            assert frame.explanation.gradcam_status == "generated"
            assert frame.explanation.gradcam_heatmap.shape == (120, 160)
            assert np.allclose(frame.explanation.gradcam_heatmap, 0.1 * idx, atol=1e-5)
            assert frame.explanation.prediction == {"target_class": 1}

    def test_gradcam_integration_with_real_pytorch_cnn(self, multi_second_video_path: str):
        torch = pytest.importorskip("torch")
        nn = torch.nn

        class TinyCNN(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(4, 2)

            def forward(self, x):
                feat = torch.relu(self.conv(x))
                pooled = self.pool(feat).flatten(1)
                return self.fc(pooled)

        model = TinyCNN()
        gradcam_engine = GradCAMEngine(model=model, target_layer=model.conv)

        result = explain_video(
            multi_second_video_path,
            interval_seconds=1.0,
            gradcam_engine=gradcam_engine,
            align_to_original_resolution=True,
        )

        assert result.success is True
        assert result.status == "completed"
        assert result.frame_numbers == [0, 24]
        assert result.timestamps == [0.0, 1.0]
        assert result.gradcam_available is True
        assert result.gradcam_status == "generated"
        for frame in result.frames:
            assert frame.explanation is not None
            heatmap = frame.explanation.gradcam_heatmap
            assert heatmap is not None
            assert heatmap.shape == (120, 160)
            assert np.all(np.isfinite(heatmap))
            assert float(np.min(heatmap)) >= 0.0
            assert float(np.max(heatmap)) <= 1.0 + 1e-6

    def test_attention_rollout_integration_matrices_and_engine(
        self,
        multi_second_video_path: str,
        synthetic_attention_layers: List[np.ndarray],
    ):
        # 1. Per-frame explicit attention matrices (frame 0 provided, frame 1 omitted)
        res_matrices = explain_video(
            multi_second_video_path,
            interval_seconds=1.0,
            frame_attention_matrices=[synthetic_attention_layers],
            grid_size=(4, 4),
            align_to_original_resolution=True,
        )

        assert res_matrices.success is True
        assert res_matrices.status == "completed"
        assert res_matrices.frame_numbers == [0, 24]
        assert res_matrices.attention_available is True
        assert res_matrices.attention_status == "partial"
        assert res_matrices.summary["attention_generated_count"] == 1
        assert res_matrices.frames[0].attention_available is True
        assert res_matrices.frames[0].explanation.attention_rollout.shape == (17, 17)
        assert res_matrices.frames[0].explanation.attention_heatmap.shape == (120, 160)
        assert res_matrices.frames[1].attention_available is False

        # 2. Mock AttentionRolloutEngine + mock GradCAMEngine simultaneously
        mock_gradcam = MagicMock(spec=GradCAMEngine)
        mock_gradcam.is_available.return_value = True
        mock_gradcam.generate_heatmap.return_value = np.full((224, 224), 0.4, dtype=np.float32)

        mock_attn = MagicMock(spec=AttentionRolloutEngine)
        mock_attn.is_available.return_value = True
        mock_attn.generate_rollout.return_value = np.eye(17, dtype=np.float32)
        mock_attn.generate_heatmap.return_value = np.full((224, 224), 0.8, dtype=np.float32)

        res_both = explain_video(
            multi_second_video_path,
            interval_seconds=1.0,
            gradcam_engine=mock_gradcam,
            attention_rollout_engine=mock_attn,
        )

        assert res_both.success is True
        assert res_both.status == "completed"
        assert res_both.gradcam_available is True
        assert res_both.attention_available is True
        assert res_both.gradcam_status == "generated"
        assert res_both.attention_status == "generated"
        assert res_both.summary["gradcam_generated_count"] == 2
        assert res_both.summary["attention_generated_count"] == 2


@pytest.mark.unit
class TestVideoInterpretabilityErrorHandling:
    """Tests for invalid videos, empty extracted frames, per-frame errors, and output schema."""

    def test_invalid_video_inputs_return_structured_error_result(self, tmp_path: Path):
        integration = VideoInterpretabilityIntegration()

        # None input
        res_none = integration.process_video(None)  # type: ignore[arg-type]
        assert res_none.success is False
        assert res_none.status == "error"
        assert res_none.has_errors is True
        assert res_none.error is not None
        assert res_none.frames == []
        assert res_none.errors[0]["stage"] == "extraction"
        assert res_none.errors[0]["error_type"] == "ValueError"

        # Wrong type
        res_type = integration.process_video(12345)  # type: ignore[arg-type]
        assert res_type.success is False
        assert res_type.status == "error"
        assert res_type.errors[0]["error_type"] == "TypeError"

        # Missing file
        res_missing = integration.process_video(tmp_path / "does_not_exist.mp4")
        assert res_missing.success is False
        assert res_missing.status == "error"
        assert res_missing.errors[0]["error_type"] == "FileNotFoundError"

        # Unsupported extension
        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("not a video", encoding="utf-8")
        res_ext = integration.process_video(bad_ext)
        assert res_ext.success is False
        assert res_ext.status == "error"
        assert res_ext.errors[0]["error_type"] == "UnsupportedVideoFormatError"

        # Empty 0-byte MP4
        empty_mp4 = tmp_path / "empty.mp4"
        empty_mp4.write_bytes(b"")
        res_empty = integration.process_video(empty_mp4)
        assert res_empty.success is False
        assert res_empty.status == "error"
        assert res_empty.errors[0]["error_type"] == "InvalidVideoError"

        # Corrupt MP4 payload
        corrupt_mp4 = tmp_path / "corrupt.mp4"
        corrupt_mp4.write_bytes(b"CORRUPT_VIDEO_STREAM_DATA")
        res_corrupt = integration.process_video(corrupt_mp4)
        assert res_corrupt.success is False
        assert res_corrupt.status == "error"
        assert res_corrupt.errors[0]["error_type"] == "InvalidVideoError"

        # Invalid extraction parameter
        res_param = integration.process_video(corrupt_mp4, interval_seconds=-1.0)
        assert res_param.success is False
        assert res_param.status == "error"
        assert res_param.errors[0]["error_type"] == "ValueError"

    def test_invalid_video_raises_when_raise_on_error_is_true(self, tmp_path: Path):
        corrupt_mp4 = tmp_path / "corrupt.mp4"
        corrupt_mp4.write_bytes(b"NOT_A_VIDEO")

        with pytest.raises(InvalidVideoError):
            explain_video(corrupt_mp4, raise_on_error=True)

        bad_ext = tmp_path / "doc.txt"
        bad_ext.write_text("text", encoding="utf-8")
        with pytest.raises(UnsupportedVideoFormatError):
            explain_video(bad_ext, raise_on_error=True)

    def test_empty_extracted_frames_handled_cleanly(self):
        empty_extraction = VideoExtractionResult(
            video_path="empty_stream.mp4",
            fps=24.0,
            total_frames=0,
            duration_seconds=0.0,
            interval_seconds=1.0,
            resolution=(160, 120),
            frames=[],
        )
        mock_extractor = MagicMock(spec=VideoFrameExtractor)
        mock_extractor.extract.return_value = empty_extraction

        integration = VideoInterpretabilityIntegration(frame_extractor=mock_extractor)
        result = integration.process_video("empty_stream.mp4")

        assert result.success is False
        assert result.status == "empty"
        assert result.extracted_count == 0
        assert result.total_frames == 0
        assert result.analyzed_count == 0
        assert result.frames == []
        assert result.video_path == "empty_stream.mp4"
        assert result.fps == pytest.approx(24.0)
        assert result.resolution == (160, 120)
        assert result.has_errors is True
        assert result.error is not None
        assert "no frames" in result.error.lower()
        assert result.errors[0]["stage"] == "extraction"
        assert result.errors[0]["status"] == "empty"

    def test_single_frame_analysis_error_continues_other_frames(
        self, sample_extraction_result: VideoExtractionResult
    ):
        mock_extractor = MagicMock(spec=VideoFrameExtractor)
        mock_extractor.extract.return_value = sample_extraction_result

        mock_gradcam = MagicMock(spec=GradCAMEngine)
        mock_gradcam.is_available.return_value = True
        mock_gradcam.generate_heatmap.side_effect = [
            np.ones((224, 224), dtype=np.float32),
            RuntimeError("Grad-CAM failure on middle frame"),
            np.ones((224, 224), dtype=np.float32),
        ]

        integration = VideoInterpretabilityIntegration(
            frame_extractor=mock_extractor,
            gradcam_engine=mock_gradcam,
        )
        result = integration.process_video("synthetic_clip.mp4")

        assert result.success is True
        assert result.status == "partial"
        assert result.has_errors is True
        assert result.error is None
        assert result.total_frames == 3
        assert result.analyzed_count == 3
        assert result.frame_numbers == [0, 12, 24]
        assert result.timestamps == [0.0, 0.5, 1.0]
        assert result.gradcam_available is True
        assert result.gradcam_status == "partial"
        assert result.frames[0].gradcam_available is True
        assert result.frames[1].gradcam_available is False
        assert result.frames[2].gradcam_available is True
        assert len(result.errors) == 1
        assert result.errors[0]["stage"] == "gradcam"
        assert result.errors[0]["frame_number"] == 12
        assert result.errors[0]["timestamp_seconds"] == 0.5

    def test_corrupt_frame_in_sequence_and_all_frames_failing(
        self, sample_extraction_result: VideoExtractionResult
    ):
        # Replace middle frame with an invalid frame image
        bad_frame = ExtractedFrame(
            frame_number=12,
            timestamp_seconds=0.5,
            image=np.zeros((120, 160), dtype=np.uint8),  # missing channel dimension
            width=160,
            height=120,
        )
        mixed_extraction = VideoExtractionResult(
            video_path="mixed.mp4",
            fps=24.0,
            total_frames=36,
            duration_seconds=1.5,
            interval_seconds=0.5,
            resolution=(160, 120),
            frames=[
                sample_extraction_result.frames[0],
                bad_frame,
                sample_extraction_result.frames[2],
            ],
        )
        mock_extractor = MagicMock(spec=VideoFrameExtractor)
        mock_extractor.extract.return_value = mixed_extraction

        integration = VideoInterpretabilityIntegration(frame_extractor=mock_extractor)
        mixed_result = integration.process_video("mixed.mp4")

        assert mixed_result.success is True
        assert mixed_result.status == "partial"
        assert mixed_result.analyzed_count == 2
        assert mixed_result.failed_count == 1
        assert mixed_result.frame_numbers == [0, 12, 24]
        assert mixed_result.timestamps == [0.0, 0.5, 1.0]
        assert mixed_result.frames[0].is_analyzed is True
        assert mixed_result.frames[1].status == "invalid"
        assert mixed_result.frames[2].is_analyzed is True
        assert len(mixed_result.errors) == 1
        assert mixed_result.errors[0]["stage"] == "frame_analysis"
        assert mixed_result.errors[0]["frame_number"] == 12

        # All frames fail -> status == "failed", success == False
        mock_pipeline = MagicMock(spec=ImageInterpretabilityPipeline)
        mock_pipeline.gradcam_engine = None
        mock_pipeline.attention_rollout_engine = None
        mock_pipeline.process_image.side_effect = RuntimeError("Pipeline failure")

        mock_extractor_all_fail = MagicMock(spec=VideoFrameExtractor)
        mock_extractor_all_fail.extract.return_value = sample_extraction_result

        all_fail_integration = VideoInterpretabilityIntegration(
            frame_extractor=mock_extractor_all_fail,
            image_pipeline=mock_pipeline,
        )
        all_fail_result = all_fail_integration.process_video("synthetic_clip.mp4")

        assert all_fail_result.success is False
        assert all_fail_result.status == "failed"
        assert all_fail_result.analyzed_count == 0
        assert all_fail_result.failed_count == 3
        assert all_fail_result.error is not None
        assert len(all_fail_result.errors) == 3

    def test_invalid_attention_sequence_and_analyzer_exception_handling(
        self, sample_extraction_result: VideoExtractionResult
    ):
        integration = VideoInterpretabilityIntegration()
        bad_attn_result = integration.process_video(
            "any_video.mp4",
            frame_attention_matrices="invalid_sequence",  # type: ignore[arg-type]
        )
        assert bad_attn_result.success is False
        assert bad_attn_result.status == "error"
        assert bad_attn_result.errors[0]["stage"] == "validation"
        assert bad_attn_result.errors[0]["error_type"] == "TypeError"

        # Analyzer raising unexpectedly after extraction succeeds
        mock_extractor = MagicMock(spec=VideoFrameExtractor)
        mock_extractor.extract.return_value = sample_extraction_result

        mock_analyzer = MagicMock(spec=VideoFrameAnalyzer)
        mock_analyzer.analyze_extraction_result.side_effect = RuntimeError("Analyzer crashed")

        broken_integration = VideoInterpretabilityIntegration(
            frame_extractor=mock_extractor,
            frame_analyzer=mock_analyzer,
        )
        res = broken_integration.process_video("synthetic_clip.mp4")
        assert res.success is False
        assert res.status == "error"
        assert res.extraction_result is sample_extraction_result
        assert res.errors[0]["stage"] == "analysis"
        assert "Analyzer crashed" in res.error

    def test_unexpected_extractor_return_type_handled_cleanly(self):
        mock_extractor = MagicMock(spec=VideoFrameExtractor)
        mock_extractor.extract.return_value = "not_a_video_extraction_result"

        integration = VideoInterpretabilityIntegration(frame_extractor=mock_extractor)
        result = integration.process_video("video.mp4")

        assert result.success is False
        assert result.status == "error"
        assert result.errors[0]["stage"] == "extraction"
        assert result.errors[0]["error_type"] == "TypeError"

    def test_output_structure_and_to_dict_json_serializable(
        self, multi_second_video_path: str
    ):
        result = explain_video(multi_second_video_path, interval_seconds=1.0)
        payload = result.to_dict()

        serialized = json.dumps(payload)
        decoded = json.loads(serialized)

        expected_keys = {
            "video_path",
            "success",
            "status",
            "fps",
            "total_video_frames",
            "duration_seconds",
            "interval_seconds",
            "resolution",
            "extracted_count",
            "total_frames",
            "analyzed_count",
            "failed_count",
            "gradcam_available",
            "attention_available",
            "gradcam_status",
            "attention_status",
            "has_errors",
            "error",
            "errors",
            "status_message",
            "summary",
            "frames",
        }
        assert expected_keys.issubset(decoded.keys())
        assert decoded["success"] is True
        assert decoded["status"] == "completed"
        assert decoded["extracted_count"] == 2
        assert decoded["analyzed_count"] == 2
        assert decoded["resolution"] == [160, 120]
        assert decoded["frames"][0]["frame_number"] == 0
        assert decoded["frames"][0]["timestamp_seconds"] == 0.0
        assert decoded["frames"][1]["frame_number"] == 24
        assert decoded["frames"][1]["timestamp_seconds"] == 1.0
