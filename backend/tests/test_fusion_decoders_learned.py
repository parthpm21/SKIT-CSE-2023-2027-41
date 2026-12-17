"""
TruthLens — Tests for the learned pixel / frame / confidence decoders (requires PyTorch)
Author: Parth Maheshwari
"""
import pytest

torch = pytest.importorskip("torch")

from backend.fusion.model.batching import collate_inputs
from backend.fusion.model.config import FusionModelConfig
from backend.fusion.model.decoders import ConfidenceDecoder, FrameDecoder, PixelDecoder
from backend.fusion.model.tokenizer import FusionTokenizer
from backend.fusion.training.synthetic import make_synthetic_samples

CFG = FusionModelConfig(d_model=32, num_heads=4, clip_dim=16, video_dim=8, max_frames=12)


def setup_batch(n=6):
    samples = make_synthetic_samples(n, seed=0, clip_dim=CFG.clip_dim, video_dim=CFG.video_dim)
    b = collate_inputs([s.fusion_input for s in samples], CFG)
    tokens, valid, _ = FusionTokenizer(CFG)(b)
    return b, tokens, valid


@pytest.mark.unit
class TestDecoders:
    def test_pixel_decoder_shape(self):
        b, tokens, valid = setup_batch()
        out = PixelDecoder(CFG)(tokens, valid, b["dire_map"], b["dire_present"])
        assert out.shape == (6, 1, CFG.map_size, CFG.map_size)
        assert torch.isfinite(out).all()

    def test_frame_decoder_shape(self):
        b, tokens, valid = setup_batch()
        out = FrameDecoder(CFG)(tokens, valid, b["vid_scores"], b["noise_energy"])
        assert out.shape == (6, CFG.max_frames) and torch.isfinite(out).all()

    def test_confidence_decoder_shape(self):
        _, tokens, valid = setup_batch()
        out = ConfidenceDecoder(CFG)(tokens, valid)
        assert out.shape == (6,) and torch.isfinite(out).all()

    def test_pixel_decoder_uses_dire_skip(self):
        b, tokens, valid = setup_batch()
        dec = PixelDecoder(CFG).eval()
        a = dec(tokens, valid, b["dire_map"], b["dire_present"])
        c = dec(tokens, valid, b["dire_map"] * 0, b["dire_present"])
        present = b["dire_present"]
        if present.any():
            assert not torch.allclose(a[present], c[present])
