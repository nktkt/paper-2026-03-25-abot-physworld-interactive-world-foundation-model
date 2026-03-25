"""Tests for action encoder."""
import pytest
import torch
from abot_physworld.action_encoder import ActionEncoder, GaussianSplatter
from abot_physworld.config import ActionConfig


class TestGaussianSplatter:
    def test_output_shape(self):
        s = GaussianSplatter(sigma=2.0)
        pos = torch.rand(2, 4, 1, 2)
        feat = torch.randn(2, 4, 1, 32)
        out = s(pos, feat, grid_size=8)
        assert out.shape == (2, 4, 32, 8, 8)

    def test_multiple_points(self):
        s = GaussianSplatter()
        pos = torch.rand(1, 2, 3, 2)
        feat = torch.randn(1, 2, 3, 16)
        out = s(pos, feat, grid_size=4)
        assert out.shape == (1, 2, 16, 4, 4)


class TestActionEncoder:
    def test_output_shape(self):
        cfg = ActionConfig(spatial_size=8, num_frames=4, hidden_dim=64)
        enc = ActionEncoder(cfg)
        actions = torch.randn(2, 4, 7)
        out = enc(actions)
        assert out.shape == (2, 4, 64, 8, 8)

    def test_encode_to_tokens(self):
        cfg = ActionConfig(spatial_size=8, num_frames=4, hidden_dim=64)
        enc = ActionEncoder(cfg)
        actions = torch.randn(2, 4, 7)
        tokens = enc.encode_to_tokens(actions)
        assert tokens.shape == (2, 4, 64)

    def test_gradient(self):
        cfg = ActionConfig(spatial_size=4, num_frames=2, hidden_dim=32)
        enc = ActionEncoder(cfg)
        actions = torch.randn(1, 2, 7, requires_grad=True)
        out = enc(actions)
        out.sum().backward()
        assert actions.grad is not None
