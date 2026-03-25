# ABot-PhysWorld: Interactive World Foundation Model for Robotic Manipulation

**Unofficial** implementation of [ABot-PhysWorld](https://arxiv.org/abs/2603.23376) (arXiv:2603.23376) by Chen et al. (2026).

> **Disclaimer**: Independent reimplementation. Not affiliated with original authors. See [Official repo](https://github.com/amap-cvlab/ABot-PhysWorld).

## What This Implements

ABot-PhysWorld is a 14B Diffusion Transformer that generates physically plausible, action-controllable robot manipulation videos. This implementation provides the core architectural components:

| Component | Description | Status |
|-----------|-------------|--------|
| DiT backbone | AdaLN-Zero Diffusion Transformer | Implemented |
| Parallel Context Block | Cloned DiT blocks for action injection | Implemented |
| Action Encoder | Gaussian splatting of end-effector poses | Implemented |
| Physics DPO | DPO training with physics preference pairs | Implemented |
| Decoupled Discriminator | Checklist + CoT physics scoring | Implemented |
| EZS-Bench | Zero-shot evaluation benchmark | Implemented |
| Video generation | ODE denoising with CFG | Implemented |

## Intentionally Omitted

- Pretrained 14B model weights, 3M manipulation dataset
- Qwen3-VL / Gemini 3 Pro VLM judges, VAE encode/decode
- Real video generation at 480x832

## Project Structure

```
abot_physworld/
├── config.py            # DiT, Action, Context, DPO, EZSBench configs
├── dit.py               # DiT blocks with AdaLN-Zero + cross-attention
├── action_encoder.py    # Gaussian splatting action maps
├── parallel_context.py  # Parallel Context Block (residual action injection)
├── physics_dpo.py       # DPO loss + physics preference training
├── discriminator.py     # Checklist + CoT decoupled physics discriminators
├── ezsbench.py          # EZS-Bench evaluation (physical realism + action alignment)
├── model.py             # Full ABotPhysWorld (DiT + Context + Action)
└── inference.py         # Video generation via ODE denoising
```

## Installation

```bash
pip install -e ".[dev]"
```

## Testing

```bash
pytest tests/ -v  # 31 tests
```

## Citation

```bibtex
@article{chen2026abotphysworld,
    title={ABot-PhysWorld: Interactive World Foundation Model for Robotic Manipulation with Physics Alignment},
    author={Yuzhi Chen and Ronghan Chen and others},
    year={2026},
    eprint={2603.23376},
    archivePrefix={arXiv},
}
```

## License

MIT - Unofficial implementation.
