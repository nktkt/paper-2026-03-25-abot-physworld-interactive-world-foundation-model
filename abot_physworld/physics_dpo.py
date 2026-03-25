"""Physics-aware DPO (Direct Preference Optimization) training.

Implements the post-training framework:
1. Generate video pairs from the model
2. Score with decoupled physics discriminators
3. Form preference pairs (physical > unphysical)
4. Optimize via DPO loss with LoRA

DPO loss: L = -E[log σ(β(log p_θ(w)/p_ref(w) - log p_θ(l)/p_ref(l)))]
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from .config import DPOConfig


def compute_dpo_loss(
    policy_logprobs_w: torch.Tensor,
    policy_logprobs_l: torch.Tensor,
    ref_logprobs_w: torch.Tensor,
    ref_logprobs_l: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Compute DPO loss for preference pairs.

    L = -log σ(β · ((log p_θ(w) - log p_ref(w)) - (log p_θ(l) - log p_ref(l))))

    Args:
        policy_logprobs_w: Log-probs of preferred (winner) under policy [B].
        policy_logprobs_l: Log-probs of dispreferred (loser) under policy [B].
        ref_logprobs_w: Log-probs of preferred under reference [B].
        ref_logprobs_l: Log-probs of dispreferred under reference [B].
        beta: DPO temperature.

    Returns:
        Scalar DPO loss.
    """
    log_ratio_w = policy_logprobs_w - ref_logprobs_w
    log_ratio_l = policy_logprobs_l - ref_logprobs_l
    logits = beta * (log_ratio_w - log_ratio_l)
    loss = -F.logsigmoid(logits).mean()
    return loss


def compute_diffusion_logprob(
    model: nn.Module,
    x_noisy: torch.Tensor,
    x_target: torch.Tensor,
    t: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    """Approximate log-probability via diffusion denoising score.

    Uses negative MSE between predicted and target noise as a proxy
    for the ELBO log-probability.

    Args:
        model: DiT model.
        x_noisy: Noisy latent [B, ...].
        x_target: Target (noise or clean) [B, ...].
        t: Timestep [B].

    Returns:
        Approximate log-probs [B].
    """
    pred = model(x_noisy, t, **kwargs)
    mse = ((pred - x_target) ** 2).flatten(1).mean(1)
    return -mse  # Higher = better fit = higher log-prob


class PhysicsPreferencePair:
    """A preference pair with physics annotations."""

    def __init__(
        self,
        preferred_latent: torch.Tensor,
        dispreferred_latent: torch.Tensor,
        physics_scores: Tuple[float, float],
        prompt: str = "",
    ):
        self.preferred = preferred_latent      # Physically plausible
        self.dispreferred = dispreferred_latent  # Physically implausible
        self.physics_score_w = physics_scores[0]
        self.physics_score_l = physics_scores[1]
        self.prompt = prompt


class PhysicsDPOTrainer:
    """DPO trainer with physics-aware preference pairs."""

    def __init__(
        self,
        model: nn.Module,
        ref_model: nn.Module,
        config: DPOConfig,
    ):
        self.model = model
        self.ref_model = ref_model
        self.config = config

        # Freeze reference
        for p in self.ref_model.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.learning_rate,
        )

    def train_step(
        self,
        pairs: List[PhysicsPreferencePair],
        noise: torch.Tensor,
        timesteps: torch.Tensor,
        **model_kwargs,
    ) -> dict:
        """Execute one DPO training step.

        Args:
            pairs: Physics preference pairs.
            noise: Noise for diffusion [B, ...].
            timesteps: Timesteps [B].

        Returns:
            Training metrics.
        """
        self.model.train()

        # Stack preferred/dispreferred
        preferred = torch.stack([p.preferred for p in pairs])
        dispreferred = torch.stack([p.dispreferred for p in pairs])

        # Compute log-probs under policy
        policy_lp_w = compute_diffusion_logprob(
            self.model, preferred + noise, noise, timesteps, **model_kwargs,
        )
        policy_lp_l = compute_diffusion_logprob(
            self.model, dispreferred + noise, noise, timesteps, **model_kwargs,
        )

        # Compute log-probs under reference
        with torch.no_grad():
            ref_lp_w = compute_diffusion_logprob(
                self.ref_model, preferred + noise, noise, timesteps, **model_kwargs,
            )
            ref_lp_l = compute_diffusion_logprob(
                self.ref_model, dispreferred + noise, noise, timesteps, **model_kwargs,
            )

        # DPO loss
        loss = compute_dpo_loss(policy_lp_w, policy_lp_l, ref_lp_w, ref_lp_l, self.config.beta)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        # Metrics
        with torch.no_grad():
            reward_w = (policy_lp_w - ref_lp_w).mean().item()
            reward_l = (policy_lp_l - ref_lp_l).mean().item()
            accuracy = ((policy_lp_w - policy_lp_l) > 0).float().mean().item()

        return {
            "loss": loss.item(),
            "reward_preferred": reward_w,
            "reward_dispreferred": reward_l,
            "accuracy": accuracy,
        }
