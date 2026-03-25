"""Full ABot-PhysWorld model combining DiT + Parallel Context + Action Encoder."""

import torch
import torch.nn as nn
from typing import Optional

from .config import FullConfig, TINY_CONFIG
from .dit import DiTBackbone
from .action_encoder import ActionEncoder
from .parallel_context import ParallelContextModule


class ABotPhysWorld(nn.Module):
    """ABot-PhysWorld: Physics-aligned world model for robotic manipulation.

    Combines:
    - DiT backbone for video diffusion
    - ActionEncoder for spatial action maps
    - ParallelContextModule for action injection
    """

    def __init__(self, config: Optional[FullConfig] = None):
        super().__init__()
        self.config = config or TINY_CONFIG

        self.dit = DiTBackbone(self.config.dit)
        self.action_encoder = ActionEncoder(self.config.action)
        self.context_module = ParallelContextModule(
            self.config.dit, self.config.context,
            action_dim=self.config.action.hidden_dim,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict noise from noisy video latent with action conditioning.

        Args:
            x: Noisy latent [B, T, C, H, W].
            t: Timestep [B].
            actions: Robot actions [B, T, 7].
            text_emb: Text embeddings [B, L, text_dim].

        Returns:
            Predicted noise [B, T, C, H, W].
        """
        B, T_frames, C, H, W = x.shape

        # Encode actions to tokens
        action_tokens = None
        if actions is not None:
            action_tokens = self.action_encoder.encode_to_tokens(actions)

        # Flatten spatial for DiT
        x_flat = x.reshape(B, T_frames, -1)
        h = self.dit.patch_proj(x_flat) + self.dit.pos_embed[:, :T_frames, :]
        cond = self.dit.time_embed(t)

        # DiT blocks with parallel context
        for i, block in enumerate(self.dit.blocks):
            h_main = block(h, cond, text_emb)
            if action_tokens is not None and self.context_module.should_apply(i):
                ctx_residual = self.context_module(h, i, cond, action_tokens)
                h = h_main + ctx_residual
            else:
                h = h_main

        h = self.dit.final_norm(h)
        out = self.dit.output_proj(h)
        return out.reshape(B, T_frames, C, H, W)

    def compute_loss(
        self,
        x_0: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        text_emb: Optional[torch.Tensor] = None,
    ) -> dict:
        """Compute diffusion training loss.

        Args:
            x_0: Clean video latent [B, T, C, H, W].
            actions: Robot actions [B, T, 7].
            text_emb: Text embeddings [B, L, text_dim].

        Returns:
            Dict with 'loss' and metadata.
        """
        B = x_0.shape[0]
        t = torch.rand(B, device=x_0.device)
        noise = torch.randn_like(x_0)

        t_expand = t.view(B, *([1] * (x_0.dim() - 1)))
        x_t = (1 - t_expand) * x_0 + t_expand * noise

        pred = self.forward(x_t, t, actions, text_emb)
        loss = ((pred - noise) ** 2).mean()

        return {"loss": loss, "timestep_mean": t.mean().item()}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
