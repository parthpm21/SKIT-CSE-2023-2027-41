"""
TruthLens — Dual Decoders (Anomaly + Confidence)
Author: Parth Maheshwari
Sprint: Development of Cross-Modal Fusion Transformer with dual Decoders.

Anomaly decoder (two heads)
  * PixelDecoder - image: learned grid queries cross-attend to the fused tokens,
    then a conv up-sampler produces a (1, S, S) manipulation-logit map. The raw
    DIRE residual map is concatenated before the last conv as a skip connection.
  * FrameDecoder - video: one learned query per frame position attends to the
    fused tokens; a temporal conv smooths neighbouring frames; the head outputs
    one manipulation logit per frame.
Confidence decoder
  * ConfidenceDecoder - [FUS] token + masked mean of all tokens -> verdict logit.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.fusion.model.config import FusionModelConfig


class PixelDecoder(nn.Module):
    def __init__(self, cfg: FusionModelConfig):
        super().__init__()
        d, g = cfg.d_model, cfg.grid
        self.g = g
        self.queries = nn.Parameter(torch.randn(1, g * g, d) * 0.02)
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.num_heads, dropout=cfg.dropout, batch_first=True)

        layers, ch = [], d
        for _ in range(int(math.log2(cfg.patch))):
            nxt = max(ch // 2, 16)
            layers += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                       nn.Conv2d(ch, nxt, kernel_size=3, padding=1), nn.GELU()]
            ch = nxt
        self.up = nn.Sequential(*layers)
        self.head = nn.Conv2d(ch + 1, 1, kernel_size=3, padding=1)  # +1 = DIRE residual skip

    def forward(self, tokens, valid, dire_map, dire_present):
        B, d = tokens.size(0), tokens.size(-1)
        q = self.norm_q(self.queries).expand(B, -1, -1)
        kv = self.norm_kv(tokens)
        out, _ = self.attn(q, kv, kv, key_padding_mask=~valid, need_weights=False)
        x = (out + q).transpose(1, 2).reshape(B, d, self.g, self.g)
        x = self.up(x)
        skip = dire_map * dire_present.view(B, 1, 1, 1).to(dire_map.dtype)
        return self.head(torch.cat([x, skip], dim=1))                    # (B, 1, S, S)


class FrameDecoder(nn.Module):
    def __init__(self, cfg: FusionModelConfig):
        super().__init__()
        d, T = cfg.d_model, cfg.max_frames
        self.queries = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.norm_q, self.norm_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.num_heads, dropout=cfg.dropout, batch_first=True)
        self.temporal = nn.Conv1d(d, d, kernel_size=3, padding=1)
        self.head = nn.Linear(d + 2, 1)  # +2 = raw frame score and noise energy skips

    def forward(self, tokens, valid, vid_scores, noise_energy):
        B = tokens.size(0)
        q = self.norm_q(self.queries).expand(B, -1, -1)
        kv = self.norm_kv(tokens)
        out, _ = self.attn(q, kv, kv, key_padding_mask=~valid, need_weights=False)
        x = out + q
        x = x + F.gelu(self.temporal(x.transpose(1, 2))).transpose(1, 2)
        feat = torch.cat([x, vid_scores.unsqueeze(-1), noise_energy.unsqueeze(-1)], dim=-1)
        return self.head(feat).squeeze(-1)                               # (B, T)


class ConfidenceDecoder(nn.Module):
    def __init__(self, cfg: FusionModelConfig):
        super().__init__()
        d = cfg.d_model
        self.mlp = nn.Sequential(
            nn.LayerNorm(2 * d), nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 1),
        )

    def forward(self, tokens, valid):
        w = valid.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        return self.mlp(torch.cat([tokens[:, 0], pooled], dim=-1)).squeeze(-1)  # (B,)
