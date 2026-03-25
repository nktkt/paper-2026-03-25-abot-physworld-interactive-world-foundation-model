# Assumptions and Limitations

## Assumptions
1. Base DiT follows standard architecture (AdaLN-Zero, cross-attention for text)
2. Parallel Context Block = cloned DiT block with separate action cross-attention
3. Action maps use Gaussian splatting of end-effector poses onto spatial grid
4. DPO uses standard formulation with physics-annotated preference pairs
5. Discriminators output per-frame physics scores via checklist
6. EZS-Bench scores: physical_realism (0-1) + action_alignment (0-1)

## Limitations
1. No pretrained 14B weights - uses small models for testing
2. No real video generation capability
3. Physics discriminators are mocked (real ones use Qwen3-VL + Gemini 3 Pro)
4. No VAE encode/decode - works in latent space directly
5. Cannot reproduce paper's PBench/EZSbench scores
6. Action encoding is simplified (real system uses full 6-DOF + gripper)
