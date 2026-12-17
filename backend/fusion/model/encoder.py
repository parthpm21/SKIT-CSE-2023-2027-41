"""
TruthLens — Cross-Modal Fusion Encoder
Author: Parth Maheshwari
Sprint: Development of Cross-Modal Fusion Transformer with dual Decoders.

Each block runs two attentions on the shared token sequence:
  1. cross-modal attention - a token may only attend to tokens of OTHER
     modalities (plus itself), so e.g. video frames query the noise fingerprint
     and the CLIP/DIRE evidence instead of just their own modality;
  2. joint self-attention over all valid tokens,
followed by a feed-forward layer. Masked (absent) tokens are never attended to;
every token may always attend to itself, so no attention row is fully masked
(which would produce NaNs).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from backend.fusion.model.config import FusionModelConfig


def build_attention_mask(modality: torch.Tensor, valid: torch.Tensor, num_heads: int,
                         cross_only: bool) -> torch.Tensor:
    """
    Returns a bool mask of shape (B * num_heads, N, N) where True = NOT allowed to attend
    (the convention of nn.MultiheadAttention).
    """
    B, N = valid.shape
    eye = torch.eye(N, dtype=torch.bool, device=valid.device)
    blocked = ~valid[:, None, :]                              # (B, 1, N): masked keys
    if cross_only:
        same = modality[:, None] == modality[None, :]         # (N, N): same-modality pairs
        blocked = blocked | same[None]
    blocked = blocked & ~eye[None]                            # always allow attending to self
    return blocked.repeat_interleave(num_heads, dim=0)


class FusionBlock(nn.Module):
    def __init__(self, cfg: FusionModelConfig):
        super().__init__()
        d = cfg.d_model
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, cfg.num_heads, dropout=cfg.dropout, batch_first=True)
        self.self_attn = nn.MultiheadAttention(d, cfg.num_heads, dropout=cfg.dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * cfg.ffn_mult), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(d * cfg.ffn_mult, d), nn.Dropout(cfg.dropout),
        )
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cross_mask, self_mask):
        h = self.norm1(x)
        a, _ = self.cross_attn(h, h, h, attn_mask=cross_mask, need_weights=False)
        x = x + self.drop(a)
        h = self.norm2(x)
        a, _ = self.self_attn(h, h, h, attn_mask=self_mask, need_weights=False)
        x = x + self.drop(a)
        return x + self.ffn(self.norm3(x))


class CrossModalFusionEncoder(nn.Module):
    def __init__(self, cfg: FusionModelConfig):
        super().__init__()
        self.cfg = cfg
        self.blocks = nn.ModuleList(FusionBlock(cfg) for _ in range(cfg.num_layers))
        self.final_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, tokens, valid, modality):
        cross_mask = build_attention_mask(modality, valid, self.cfg.num_heads, cross_only=True)
        self_mask = build_attention_mask(modality, valid, self.cfg.num_heads, cross_only=False)
        x = tokens
        for block in self.blocks:
            x = block(x, cross_mask, self_mask)
        return self.final_norm(x)
