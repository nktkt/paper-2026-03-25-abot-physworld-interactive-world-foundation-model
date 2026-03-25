"""Diffusion Transformer (DiT) blocks for video generation.

Implements the core DiT architecture with:
- AdaLN-Zero conditioning (timestep + text)
- Self-attention over spatial-temporal tokens
- Cross-attention for text conditioning
- Modulated feed-forward layers
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import DiTConfig


class SinusoidalTimestepEmbed(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        emb = t.unsqueeze(-1).float() * freq.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class AdaLNZero(nn.Module):
    """Adaptive Layer Norm Zero - conditions DiT blocks on timestep."""

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.proj = nn.Linear(cond_dim, 6 * hidden_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        """Returns (normed_x, scale1, shift1, gate1, scale2, shift2, gate2)."""
        params = self.proj(cond).unsqueeze(1)  # [B, 1, 6*D]
        s1, sh1, g1, s2, sh2, g2 = params.chunk(6, dim=-1)
        normed = self.norm(x)
        return normed, s1, sh1, g1, s2, sh2, g2


class DiTBlock(nn.Module):
    """Single Diffusion Transformer block with AdaLN-Zero."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 text_dim: int = 256, dropout: float = 0.0):
        super().__init__()
        self.adaln = AdaLNZero(hidden_dim, hidden_dim)

        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim) if text_dim != hidden_dim else nn.Identity()

        mlp_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor,
        text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Token sequence [B, N, D].
            cond: Conditioning vector [B, D] (timestep + pooled text).
            text_emb: Text token embeddings [B, L, text_dim] for cross-attn.
        """
        normed, s1, sh1, g1, s2, sh2, g2 = self.adaln(x, cond)

        # Self-attention with scale + shift + gate
        h = normed * (1 + s1) + sh1
        h = self.self_attn(h, h, h, need_weights=False)[0]
        x = x + g1 * h

        # Cross-attention with text
        if text_emb is not None:
            h = self.cross_norm(x)
            text_k = self.text_proj(text_emb)
            h = self.cross_attn(h, text_k, text_k, need_weights=False)[0]
            x = x + h

        # MLP with scale + shift + gate
        normed2 = self.adaln.norm(x)
        h = normed2 * (1 + s2) + sh2
        h = self.mlp(h)
        x = x + g2 * h

        return x


class DiTBackbone(nn.Module):
    """Full DiT backbone for video diffusion."""

    def __init__(self, config: DiTConfig):
        super().__init__()
        self.config = config
        flat = config.latent_channels * config.latent_size * config.latent_size

        # Patch embedding (flatten spatial, project)
        self.patch_proj = nn.Linear(flat, config.hidden_dim)
        self.time_embed = nn.Sequential(
            SinusoidalTimestepEmbed(config.time_embed_dim),
            nn.Linear(config.time_embed_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.pos_embed = nn.Parameter(
            torch.randn(1, config.num_frames, config.hidden_dim) * 0.02
        )

        self.blocks = nn.ModuleList([
            DiTBlock(config.hidden_dim, config.num_heads, config.mlp_ratio,
                     config.text_dim, config.dropout)
            for _ in range(config.num_layers)
        ])

        self.final_norm = nn.LayerNorm(config.hidden_dim)
        self.output_proj = nn.Linear(config.hidden_dim, flat)

    def forward(
        self, x: torch.Tensor, t: torch.Tensor,
        text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict noise / velocity from noisy latent.

        Args:
            x: Noisy latent [B, T, C, H, W].
            t: Timestep [B].
            text_emb: Text embeddings [B, L, text_dim].

        Returns:
            Predicted noise [B, T, C, H, W].
        """
        B, T, C, H, W = x.shape
        # Flatten spatial: [B, T, C*H*W]
        x_flat = x.reshape(B, T, -1)
        h = self.patch_proj(x_flat) + self.pos_embed[:, :T, :]

        cond = self.time_embed(t)

        for block in self.blocks:
            h = block(h, cond, text_emb)

        h = self.final_norm(h)
        out = self.output_proj(h)
        return out.reshape(B, T, C, H, W)
