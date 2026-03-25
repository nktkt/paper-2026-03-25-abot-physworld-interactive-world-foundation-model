"""Video generation inference pipeline."""

import torch
import torch.nn as nn
from typing import Optional
from .model import ABotPhysWorld


@torch.no_grad()
def generate_video(
    model: ABotPhysWorld,
    num_frames: int = 16,
    actions: Optional[torch.Tensor] = None,
    text_emb: Optional[torch.Tensor] = None,
    num_steps: int = 50,
    cfg_scale: float = 5.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Generate video via iterative denoising.

    Args:
        model: ABot-PhysWorld model.
        num_frames: Frames to generate.
        actions: Robot actions [1, T, 7].
        text_emb: Text embeddings [1, L, D].
        num_steps: Denoising steps.
        cfg_scale: Classifier-free guidance scale.
        device: Device.

    Returns:
        Generated video latent [1, T, C, H, W].
    """
    model.eval()
    cfg = model.config.dit
    shape = (1, num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
    x = torch.randn(*shape, device=device)

    for i in range(num_steps):
        t_val = 1.0 - i / num_steps
        t = torch.tensor([t_val], device=device)
        dt = -1.0 / num_steps

        if cfg_scale > 1.0 and text_emb is not None:
            pred_cond = model(x, t, actions, text_emb)
            pred_uncond = model(x, t, actions, None)
            pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)
        else:
            pred = model(x, t, actions, text_emb)

        x = x + pred * dt

    return x
