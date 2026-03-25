# Implementation Plan: ABot-PhysWorld

## Summary
ABot-PhysWorld is a 14B Diffusion Transformer for generating physically plausible,
action-controllable robot manipulation videos. Based on Wan2.1-I2V-14B, it adds:
(1) Parallel Context Blocks for spatial action injection,
(2) Physics-aware DPO post-training with decoupled VLM discriminators,
(3) EZS-Bench zero-shot evaluation benchmark.

## MVP Scope

### Included
1. **DiT architecture** - Diffusion Transformer blocks with timestep/text conditioning
2. **Parallel Context Block** - Cloned DiT blocks for action injection via residual addition
3. **Spatial action maps** - Encode robot end-effector poses into spatial feature maps
4. **Physics-aware DPO** - Preference optimization with physics violation penalties
5. **Decoupled discriminators** - Separate physics checklist + CoT scoring interfaces
6. **Action conditioning pipeline** - End-effector pose -> spatial map -> DiT injection
7. **EZS-Bench evaluation** - Physical realism + action alignment metrics
8. **Inference pipeline** - Image + action -> video frames
9. **Data pipeline** - Dataset loading + physics-aware filtering

### Non-goals
- Full 14B model weights (requires massive compute)
- 3M manipulation clip dataset
- Qwen3-VL / Gemini 3 Pro API for real discriminators
- Real video generation at 480x832
- VAE encoder/decoder (use latent space directly)

## Architecture
```
Input Image + Text Prompt + Action Sequence
    |              |              |
    v              v              v
  VAE Encode   Text Encode   Action Encoder
    |              |              |
    v              v              v
    +---> DiT Blocks (main) <----+
    |         |                  |
    |    Parallel Context   Action Map
    |    Blocks (cloned)    (spatial)
    |         |                  |
    |         +--- Residual ---->+
    |                            |
    v                            v
  DiT output (denoised latent)
    |
    v
  VAE Decode -> Video Frames
```

## Key Equations
- **DPO loss**: L_DPO = -E[log σ(β(r_w - r_l))] where r = log(p_θ/p_ref)
- **Physics discriminator**: D(v) = Σ_i w_i · check_i(v) (weighted checklist)
- **Action map**: A(x,y) = Σ_j G(x-x_j, y-y_j; σ) · a_j (Gaussian splat of actions)

## File Plan
| File | Purpose |
|------|---------|
| `config.py` | Model + training configs |
| `dit.py` | Diffusion Transformer blocks |
| `parallel_context.py` | Parallel Context Block for action injection |
| `action_encoder.py` | Robot action -> spatial action maps |
| `physics_dpo.py` | Physics-aware DPO training |
| `discriminator.py` | Decoupled physics discriminators |
| `inference.py` | Video generation pipeline |
| `ezsbench.py` | EZS-Bench evaluation |
| `data.py` | Dataset loading |

## Test Plan
1. DiT: forward pass, shapes, gradient flow
2. Parallel context: residual injection, shape matching
3. Action encoder: pose -> spatial map, Gaussian splatting
4. DPO: loss computation, preference pairs
5. Discriminator: scoring interface
6. EZS-Bench: metric computation
7. Integration: end-to-end forward
