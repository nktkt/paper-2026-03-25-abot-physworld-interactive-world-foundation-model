"""Tests for DiT backbone."""
import pytest
import torch
from abot_physworld.dit import DiTBackbone, DiTBlock
from abot_physworld.config import DiTConfig, TINY_CONFIG


class TestDiTBlock:
    def test_output_shape(self):
        block = DiTBlock(128, 4, 4.0, text_dim=64)
        x = torch.randn(2, 8, 128)
        cond = torch.randn(2, 128)
        text = torch.randn(2, 4, 64)
        out = block(x, cond, text)
        assert out.shape == (2, 8, 128)

    def test_without_text(self):
        block = DiTBlock(128, 4, 4.0, text_dim=64)
        x = torch.randn(2, 8, 128)
        cond = torch.randn(2, 128)
        out = block(x, cond, None)
        assert out.shape == (2, 8, 128)


class TestDiTBackbone:
    def test_forward_shape(self):
        cfg = TINY_CONFIG.dit
        model = DiTBackbone(cfg)
        x = torch.randn(2, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        t = torch.rand(2)
        out = model(x, t)
        assert out.shape == x.shape

    def test_with_text(self):
        cfg = TINY_CONFIG.dit
        model = DiTBackbone(cfg)
        x = torch.randn(1, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        t = torch.rand(1)
        text = torch.randn(1, 5, cfg.text_dim)
        out = model(x, t, text)
        assert out.shape == x.shape

    def test_gradient(self):
        cfg = TINY_CONFIG.dit
        model = DiTBackbone(cfg)
        x = torch.randn(1, cfg.num_frames, cfg.latent_channels, cfg.latent_size, cfg.latent_size)
        t = torch.rand(1)
        out = model(x, t)
        out.sum().backward()
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None
                break
