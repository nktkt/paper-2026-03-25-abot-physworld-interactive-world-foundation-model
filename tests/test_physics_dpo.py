"""Tests for physics-aware DPO."""
import pytest
import torch
from abot_physworld.physics_dpo import compute_dpo_loss, PhysicsDPOTrainer, PhysicsPreferencePair
from abot_physworld.model import ABotPhysWorld
from abot_physworld.config import TINY_CONFIG, DPOConfig
import copy


class TestDPOLoss:
    def test_scalar(self):
        loss = compute_dpo_loss(
            torch.tensor([-1.0]), torch.tensor([-2.0]),
            torch.tensor([-1.0]), torch.tensor([-2.0]),
        )
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_preferred_higher(self):
        # When policy agrees with preference, loss should be lower
        loss_good = compute_dpo_loss(
            torch.tensor([-0.5]), torch.tensor([-2.0]),
            torch.tensor([-1.0]), torch.tensor([-1.0]),
        )
        loss_bad = compute_dpo_loss(
            torch.tensor([-2.0]), torch.tensor([-0.5]),
            torch.tensor([-1.0]), torch.tensor([-1.0]),
        )
        assert loss_good < loss_bad

    def test_gradient(self):
        lp = torch.tensor([-1.0], requires_grad=True)
        loss = compute_dpo_loss(lp, torch.tensor([-2.0]),
                                torch.tensor([-1.0]), torch.tensor([-2.0]))
        loss.backward()
        assert lp.grad is not None


class TestPhysicsDPOTrainer:
    def test_train_step(self):
        cfg = TINY_CONFIG
        model = ABotPhysWorld(cfg)
        ref_model = copy.deepcopy(model)
        dpo_cfg = DPOConfig(learning_rate=1e-4)
        trainer = PhysicsDPOTrainer(model, ref_model, dpo_cfg)

        shape = (cfg.dit.num_frames, cfg.dit.latent_channels,
                 cfg.dit.latent_size, cfg.dit.latent_size)
        pairs = [PhysicsPreferencePair(
            torch.randn(*shape), torch.randn(*shape), (0.9, 0.3),
        )]
        noise = torch.randn(1, *shape)
        t = torch.rand(1)

        metrics = trainer.train_step(pairs, noise, t)
        assert "loss" in metrics
        assert torch.isfinite(torch.tensor(metrics["loss"]))
