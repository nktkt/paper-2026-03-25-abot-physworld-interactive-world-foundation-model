"""Configuration for ABot-PhysWorld."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DiTConfig:
    """Diffusion Transformer configuration."""
    hidden_dim: int = 512
    num_layers: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    latent_channels: int = 4
    latent_size: int = 16     # Spatial size of latent
    num_frames: int = 16      # Temporal frames
    text_dim: int = 256       # Text encoder output dim
    time_embed_dim: int = 256


@dataclass
class ActionConfig:
    """Action encoding configuration."""
    action_dim: int = 7        # 6-DOF pose + gripper
    spatial_size: int = 16     # Same as latent spatial size
    num_frames: int = 16
    gaussian_sigma: float = 2.0
    hidden_dim: int = 256


@dataclass
class ParallelContextConfig:
    """Parallel Context Block configuration."""
    num_context_layers: int = 4  # Subset of DiT layers that get context blocks
    use_residual: bool = True
    scale_factor: float = 0.1    # Residual scaling for stability


@dataclass
class DPOConfig:
    """Physics-aware DPO training configuration."""
    beta: float = 0.1            # DPO temperature
    learning_rate: float = 1e-5
    lora_rank: int = 16          # LoRA rank for efficient fine-tuning
    lora_alpha: float = 32.0
    max_grad_norm: float = 1.0
    batch_size: int = 2
    num_epochs: int = 1


@dataclass
class EZSBenchConfig:
    """EZS-Bench evaluation configuration."""
    physical_realism_weight: float = 0.5
    action_alignment_weight: float = 0.5
    num_eval_samples: int = 196


@dataclass
class FullConfig:
    """Complete ABot-PhysWorld configuration."""
    dit: DiTConfig = field(default_factory=DiTConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    context: ParallelContextConfig = field(default_factory=ParallelContextConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    ezsbench: EZSBenchConfig = field(default_factory=EZSBenchConfig)


TINY_CONFIG = FullConfig(
    dit=DiTConfig(hidden_dim=128, num_layers=2, num_heads=4, latent_size=8,
                  num_frames=4, text_dim=64, time_embed_dim=64),
    action=ActionConfig(spatial_size=8, num_frames=4, hidden_dim=64),
    context=ParallelContextConfig(num_context_layers=1),
)
