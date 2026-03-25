"""Demo: ABot-PhysWorld components end-to-end."""
import torch
from abot_physworld import (
    ABotPhysWorld, TINY_CONFIG, generate_video,
    ActionEncoder, GaussianSplatter,
    DecoupledDiscriminator, EZSBenchEvaluator, EZSBenchSample,
    compute_dpo_loss, PHYSICS_CHECKLIST,
)


def main():
    print("=" * 60)
    print("ABot-PhysWorld Demo: Physics-Aligned Robot Video Generation")
    print("=" * 60)

    cfg = TINY_CONFIG
    model = ABotPhysWorld(cfg)
    print(f"\nModel params: {model.count_parameters():,}")

    # 1. DiT forward pass
    print("\n--- DiT Forward ---")
    x = torch.randn(1, cfg.dit.num_frames, cfg.dit.latent_channels,
                     cfg.dit.latent_size, cfg.dit.latent_size)
    t = torch.rand(1)
    out = model(x, t)
    print(f"  Input: {x.shape}, Output: {out.shape}")

    # 2. Action encoding
    print("\n--- Action Encoder (Gaussian Splatting) ---")
    actions = torch.randn(1, cfg.action.num_frames, 7)
    enc = ActionEncoder(cfg.action)
    action_map = enc(actions)
    print(f"  Actions: {actions.shape} -> Map: {action_map.shape}")
    tokens = enc.encode_to_tokens(actions)
    print(f"  Tokens: {tokens.shape}")

    # 3. Action-conditioned generation
    print("\n--- Action-Conditioned Forward ---")
    out = model(x, t, actions=actions)
    print(f"  Output with actions: {out.shape}")

    # 4. Training loss
    print("\n--- Diffusion Training ---")
    result = model.compute_loss(x)
    print(f"  Loss: {result['loss']:.4f}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(5):
        r = model.compute_loss(x)
        optimizer.zero_grad()
        r["loss"].backward()
        optimizer.step()
        print(f"  Step {step}: loss={r['loss']:.4f}")

    # 5. DPO loss
    print("\n--- Physics DPO Loss ---")
    loss = compute_dpo_loss(
        torch.tensor([-0.5]), torch.tensor([-2.0]),
        torch.tensor([-1.0]), torch.tensor([-1.0]),
        beta=0.1,
    )
    print(f"  DPO loss: {loss:.4f}")

    # 6. Physics discriminator
    print("\n--- Decoupled Physics Discriminator ---")
    disc = DecoupledDiscriminator()
    score = disc.score([None] * 16, "robot picks up red cube")
    print(f"  Physics score: {score.overall_score:.2f}")
    print(f"  Checklist items: {len(PHYSICS_CHECKLIST)}")

    # 7. EZS-Bench evaluation
    print("\n--- EZS-Bench Evaluation ---")
    evaluator = EZSBenchEvaluator()
    samples = [EZSBenchSample(f"s{i}", prompt=f"task {i}") for i in range(3)]
    frames = [[None] * 4 for _ in range(3)]
    metrics = evaluator.evaluate_batch(samples, frames)
    print(f"  Domain score: {metrics['domain_score']:.3f}")
    print(f"  Physical realism: {metrics['physical_realism']:.3f}")
    print(f"  Action alignment: {metrics['action_alignment']:.3f}")

    # 8. Video generation
    print("\n--- Video Generation (tiny model) ---")
    video = generate_video(model, num_frames=cfg.dit.num_frames, num_steps=5)
    print(f"  Generated: {video.shape}")

    print("\n" + "=" * 60)
    print("Demo complete!")


if __name__ == "__main__":
    main()
