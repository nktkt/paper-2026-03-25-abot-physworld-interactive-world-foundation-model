"""Parallel Context Block for action-conditioned video generation.

Clones a subset of DiT blocks and uses them to process action-conditioned
features in parallel. The output is residually added back to the main
DiT stream, enabling precise spatial action injection while preserving
physical priors from pretraining.

Main DiT: h_l = DiTBlock(h_{l-1}, t, text)
Context:  c_l = ContextBlock(h_{l-1}, t, action_map)
Output:   h_l = h_l + α · c_l   (α = scale_factor)
"""

import torch
import torch.nn as nn
from typing import Optional, List

from .config import DiTConfig, ParallelContextConfig
from .dit import DiTBlock


class ParallelContextBlock(nn.Module):
    """A cloned DiT block that processes action-conditioned features."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float,
                 action_dim: int, dropout: float = 0.0):
        super().__init__()
        # Core transformer block (cloned from DiT)
        self.block = DiTBlock(hidden_dim, num_heads, mlp_ratio,
                              text_dim=action_dim, dropout=dropout)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor,
        action_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass with action conditioning.

        Args:
            x: Input features from main DiT [B, N, D].
            cond: Timestep conditioning [B, D].
            action_tokens: Action features [B, T, action_dim].

        Returns:
            Context features [B, N, D].
        """
        return self.block(x, cond, text_emb=action_tokens)


class ParallelContextModule(nn.Module):
    """Collection of Parallel Context Blocks for action injection.

    Attaches to specified DiT layers and provides residual action conditioning.
    """

    def __init__(
        self,
        dit_config: DiTConfig,
        ctx_config: ParallelContextConfig,
        action_dim: int = 256,
    ):
        super().__init__()
        self.scale = ctx_config.scale_factor
        self.use_residual = ctx_config.use_residual
        self.num_context_layers = ctx_config.num_context_layers

        self.context_blocks = nn.ModuleList([
            ParallelContextBlock(
                dit_config.hidden_dim, dit_config.num_heads,
                dit_config.mlp_ratio, action_dim, dit_config.dropout,
            )
            for _ in range(ctx_config.num_context_layers)
        ])

        # Which DiT layers get context (last N layers)
        self.target_layers = list(range(
            dit_config.num_layers - ctx_config.num_context_layers,
            dit_config.num_layers,
        ))

    def should_apply(self, layer_idx: int) -> bool:
        """Check if this DiT layer has an associated context block."""
        return layer_idx in self.target_layers

    def get_context_idx(self, layer_idx: int) -> int:
        """Map DiT layer index to context block index."""
        return self.target_layers.index(layer_idx)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        cond: torch.Tensor,
        action_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Apply context block and return residual-scaled output.

        Args:
            x: DiT hidden state [B, N, D].
            layer_idx: Current DiT layer index.
            cond: Timestep conditioning [B, D].
            action_tokens: Action features [B, T, action_dim].

        Returns:
            Context residual to add to DiT output [B, N, D].
        """
        if not self.should_apply(layer_idx):
            return torch.zeros_like(x)

        ctx_idx = self.get_context_idx(layer_idx)
        ctx_out = self.context_blocks[ctx_idx](x, cond, action_tokens)

        if self.use_residual:
            return self.scale * ctx_out
        return ctx_out
