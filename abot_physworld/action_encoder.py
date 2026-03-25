"""Action encoding via spatial Gaussian splatting.

Converts robot end-effector poses (6-DOF + gripper) into spatial action
maps that can be injected into DiT blocks via the Parallel Context Block.

Action map: A(x,y) = Σ_j G(x-x_j, y-y_j; σ) · a_j
where G is a Gaussian kernel and a_j are action features at point j.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import ActionConfig


class GaussianSplatter(nn.Module):
    """Splat action features onto a spatial grid using Gaussian kernels."""

    def __init__(self, sigma: float = 2.0):
        super().__init__()
        self.sigma = sigma

    def forward(
        self,
        positions: torch.Tensor,
        features: torch.Tensor,
        grid_size: int,
    ) -> torch.Tensor:
        """Splat features at positions onto a grid.

        Args:
            positions: Normalized [0,1] positions [B, T, N, 2] (x, y).
            features: Action features [B, T, N, D].
            grid_size: Spatial grid size H=W.

        Returns:
            Spatial action map [B, T, D, H, W].
        """
        B, T, N, D = features.shape
        device = features.device

        # Create coordinate grid
        coords = torch.linspace(0, 1, grid_size, device=device)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1)  # [H, W, 2]

        # Compute Gaussian weights: [B, T, N, H, W]
        pos = positions.unsqueeze(-2).unsqueeze(-2)  # [B, T, N, 1, 1, 2]
        grid_exp = grid.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [1, 1, 1, H, W, 2]
        dist_sq = ((pos - grid_exp) ** 2).sum(dim=-1)  # [B, T, N, H, W]
        weights = torch.exp(-dist_sq / (2 * self.sigma ** 2 / grid_size ** 2))

        # Weighted sum of features: [B, T, D, H, W]
        feat_exp = features.unsqueeze(-1).unsqueeze(-1)  # [B, T, N, D, 1, 1]
        weights_exp = weights.unsqueeze(3)  # [B, T, N, 1, H, W]
        action_map = (feat_exp * weights_exp).sum(dim=2)  # [B, T, D, H, W]

        return action_map


class ActionEncoder(nn.Module):
    """Encode robot actions into spatial feature maps.

    Pipeline: raw action (7D) -> MLP -> feature (D) -> Gaussian splat -> spatial map
    """

    def __init__(self, config: ActionConfig):
        super().__init__()
        self.config = config

        # Action MLP: 7D (6-DOF + gripper) -> hidden_dim
        self.action_mlp = nn.Sequential(
            nn.Linear(config.action_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )

        # Position predictor from action (for splatting)
        self.pos_predictor = nn.Sequential(
            nn.Linear(config.action_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
            nn.Sigmoid(),  # Normalized to [0, 1]
        )

        self.splatter = GaussianSplatter(sigma=config.gaussian_sigma)

        # Project to match DiT hidden dim
        self.output_proj = nn.Linear(config.hidden_dim, config.hidden_dim)

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """Encode actions into spatial maps.

        Args:
            actions: Robot actions [B, T, 7] (6-DOF pose + gripper state).

        Returns:
            Spatial action maps [B, T, D, H, W].
        """
        B, T, A = actions.shape

        # Encode action features
        features = self.action_mlp(actions)  # [B, T, D]
        features = features.unsqueeze(2)  # [B, T, 1, D] (single point per frame)

        # Predict spatial position
        positions = self.pos_predictor(actions)  # [B, T, 2]
        positions = positions.unsqueeze(2)  # [B, T, 1, 2]

        # Splat onto grid
        action_map = self.splatter(positions, features, self.config.spatial_size)

        return action_map  # [B, T, D, H, W]

    def encode_to_tokens(self, actions: torch.Tensor) -> torch.Tensor:
        """Encode actions and flatten to token sequence.

        Args:
            actions: [B, T, 7].

        Returns:
            Action tokens [B, T, D] (spatially pooled).
        """
        maps = self.forward(actions)  # [B, T, D, H, W]
        return maps.flatten(-2).mean(dim=-1)  # [B, T, D] via spatial mean pool
