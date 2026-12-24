"""
TruthLens — Tests for the cross-modal fusion encoder (requires PyTorch)
Author: Parth Maheshwari
"""
import pytest

torch = pytest.importorskip("torch")

from backend.fusion.model.batching import collate_inputs
from backend.fusion.model.config import MOD_VIDEO, FusionModelConfig
from backend.fusion.model.encoder import CrossModalFusionEncoder, build_attention_mask
from backend.fusion.model.tokenizer import FusionTokenizer
from backend.fusion.training.synthetic import make_synthetic_samples

CFG = FusionModelConfig(d_model=32, num_heads=4, num_layers=2, clip_dim=16, video_dim=8, max_frames=12)


def encoded(n=6):
    samples = make_synthetic_samples(n, seed=0, clip_dim=CFG.clip_dim, video_dim=CFG.video_dim)
    b = collate_inputs([s.fusion_input for s in samples], CFG)
    tok = FusionTokenizer(CFG)
    tokens, valid, modality = tok(b)
    return CrossModalFusionEncoder(CFG).eval(), tokens, valid, modality


@pytest.mark.unit
class TestMasks:
    def test_shape_and_no_fully_blocked_row(self):
        _, _, valid, modality = encoded()
        for cross in (True, False):
            m = build_attention_mask(modality, valid, CFG.num_heads, cross_only=cross)
            assert m.shape == (valid.size(0) * CFG.num_heads, valid.size(1), valid.size(1))
            assert (~m).any(dim=-1).all()          # every query can attend to something

    def test_cross_only_blocks_same_modality_but_not_self(self):
        _, _, valid, modality = encoded()
        m = build_attention_mask(modality, valid, 1, cross_only=True)
        v = int((modality == MOD_VIDEO).nonzero()[0])
        assert m[:, v, v].eq(False).all()          # self allowed
        assert m[:, v, v + 1].all()                # same-modality neighbour blocked

    def test_invalid_keys_are_blocked(self):
        _, _, valid, modality = encoded()
        m = build_attention_mask(modality, valid, 1, cross_only=False)
        for b in range(valid.size(0)):
            for k in (~valid[b]).nonzero().flatten().tolist()[:5]:
                q = (k + 1) % valid.size(1)
                if q != k:
                    assert m[b, q, k]


@pytest.mark.unit
class TestEncoder:
    def test_output_shape_and_finite(self):
        enc, tokens, valid, modality = encoded()
        out = enc(tokens, valid, modality)
        assert out.shape == tokens.shape
        assert torch.isfinite(out).all()

    def test_masked_tokens_do_not_change_valid_outputs(self):
        enc, tokens, valid, modality = encoded()
        out = enc(tokens, valid, modality)
        noisy = tokens.clone()
        noisy[~valid] = torch.randn_like(noisy[~valid])      # garbage in masked slots
        out2 = enc(noisy, valid, modality)
        assert torch.allclose(out[valid], out2[valid], atol=1e-4)
