"""Tests for the full ABotPhysWorld model."""
import pytest
import torch
from abot_physworld.model import ABotPhysWorld
from abot_physworld.config import TINY_CONFIG


@pytest.fixture
def model():
    return ABotPhysWorld(TINY_CONFIG)


class TestABotPhysWorld:
    def test_forward_shape(self, model):
        cfg = TINY_CONFIG.dit
        x = torch.randn(1, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        t = torch.rand(1)
        out = model(x, t)
        assert out.shape == x.shape

    def test_with_actions(self, model):
        cfg = TINY_CONFIG
        x = torch.randn(1, cfg.dit.num_frames, cfg.dit.latent_channels,
                         cfg.dit.latent_size, cfg.dit.latent_size)
        t = torch.rand(1)
        actions = torch.randn(1, cfg.action.num_frames, 7)
        out = model(x, t, actions=actions)
        assert out.shape == x.shape

    def test_with_text(self, model):
        cfg = TINY_CONFIG.dit
        x = torch.randn(1, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        t = torch.rand(1)
        text = torch.randn(1, 3, cfg.text_dim)
        out = model(x, t, text_emb=text)
        assert out.shape == x.shape

    def test_compute_loss(self, model):
        cfg = TINY_CONFIG.dit
        x_0 = torch.randn(2, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        result = model.compute_loss(x_0)
        assert result["loss"].ndim == 0
        assert result["loss"].item() > 0

    def test_loss_gradient(self, model):
        cfg = TINY_CONFIG.dit
        x_0 = torch.randn(1, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        result = model.compute_loss(x_0)
        result["loss"].backward()
        grad_found = False
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                grad_found = True
                break
        assert grad_found

    def test_parameter_count(self, model):
        assert model.count_parameters() > 0
