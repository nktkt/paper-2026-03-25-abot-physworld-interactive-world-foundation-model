"""Tests for Parallel Context Block."""
import pytest
import torch
from abot_physworld.parallel_context import ParallelContextModule
from abot_physworld.config import DiTConfig, ParallelContextConfig


class TestParallelContextModule:
    def test_should_apply(self):
        dit_cfg = DiTConfig(num_layers=4, hidden_dim=64, num_heads=2)
        ctx_cfg = ParallelContextConfig(num_context_layers=2)
        module = ParallelContextModule(dit_cfg, ctx_cfg, action_dim=32)
        assert not module.should_apply(0)
        assert not module.should_apply(1)
        assert module.should_apply(2)
        assert module.should_apply(3)

    def test_forward_shape(self):
        dit_cfg = DiTConfig(num_layers=4, hidden_dim=64, num_heads=2, text_dim=32)
        ctx_cfg = ParallelContextConfig(num_context_layers=2, scale_factor=0.1)
        module = ParallelContextModule(dit_cfg, ctx_cfg, action_dim=32)

        x = torch.randn(2, 8, 64)
        cond = torch.randn(2, 64)
        action_tokens = torch.randn(2, 4, 32)
        out = module(x, 2, cond, action_tokens)
        assert out.shape == x.shape

    def test_zero_for_non_target(self):
        dit_cfg = DiTConfig(num_layers=4, hidden_dim=64, num_heads=2)
        ctx_cfg = ParallelContextConfig(num_context_layers=1)
        module = ParallelContextModule(dit_cfg, ctx_cfg, action_dim=32)

        x = torch.randn(1, 4, 64)
        cond = torch.randn(1, 64)
        action = torch.randn(1, 4, 32)
        out = module(x, 0, cond, action)  # Layer 0 is not target
        assert (out == 0).all()

    def test_scaled_residual(self):
        dit_cfg = DiTConfig(num_layers=2, hidden_dim=64, num_heads=2, text_dim=32)
        ctx_cfg = ParallelContextConfig(num_context_layers=1, scale_factor=0.01)
        module = ParallelContextModule(dit_cfg, ctx_cfg, action_dim=32)

        x = torch.randn(1, 4, 64)
        cond = torch.randn(1, 64)
        action = torch.randn(1, 4, 32)
        out = module(x, 1, cond, action)
        # Should be small due to scale_factor
        assert out.abs().mean() < x.abs().mean()
