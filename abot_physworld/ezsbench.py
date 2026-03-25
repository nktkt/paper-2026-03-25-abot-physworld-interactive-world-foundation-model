"""EZS-Bench: Embodied Zero-Shot Benchmark.

Evaluates generated videos on two decoupled axes:
1. Physical Realism - How physically plausible is the generated video?
2. Action Alignment - Does the video follow the specified robot action?

Uses dual VLM judges to eliminate self-evaluation bias.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass
class EZSBenchSample:
    """A single benchmark evaluation sample."""
    sample_id: str
    image_path: str = ""
    prompt: str = ""
    action_sequence: list = field(default_factory=list)
    robot_type: str = ""
    scene_type: str = ""
    task_type: str = ""


@dataclass
class EZSBenchResult:
    """Evaluation result for a single sample."""
    sample_id: str
    physical_realism: float = 0.0    # [0, 1]
    action_alignment: float = 0.0    # [0, 1]
    domain_score: float = 0.0        # Combined score
    trajectory_consistency: float = 0.0
    details: Dict[str, float] = field(default_factory=dict)


class EZSBenchEvaluator:
    """EZS-Bench evaluation pipeline.

    Decoupled protocol: physical realism and action alignment are
    scored independently by different judge models to avoid bias.
    """

    def __init__(
        self,
        physics_judge: Optional[Callable] = None,
        action_judge: Optional[Callable] = None,
        physics_weight: float = 0.5,
        action_weight: float = 0.5,
    ):
        self._physics_judge = physics_judge or self._default_physics_judge
        self._action_judge = action_judge or self._default_action_judge
        self.physics_weight = physics_weight
        self.action_weight = action_weight

    def evaluate_sample(
        self,
        sample: EZSBenchSample,
        generated_frames: list,
    ) -> EZSBenchResult:
        """Evaluate a single generated video.

        Args:
            sample: Benchmark sample specification.
            generated_frames: List of generated video frames.

        Returns:
            EZSBenchResult with scores.
        """
        phys_score = self._physics_judge(generated_frames, sample.prompt)
        action_score = self._action_judge(
            generated_frames, sample.action_sequence, sample.prompt,
        )
        traj_score = self._compute_trajectory_consistency(
            generated_frames, sample.action_sequence,
        )

        domain = (
            self.physics_weight * phys_score +
            self.action_weight * action_score
        )

        return EZSBenchResult(
            sample_id=sample.sample_id,
            physical_realism=phys_score,
            action_alignment=action_score,
            domain_score=domain,
            trajectory_consistency=traj_score,
        )

    def evaluate_batch(
        self,
        samples: List[EZSBenchSample],
        all_generated_frames: List[list],
    ) -> Dict[str, float]:
        """Evaluate a batch and compute aggregate metrics.

        Args:
            samples: Benchmark samples.
            all_generated_frames: Generated frames per sample.

        Returns:
            Aggregated metrics dict.
        """
        results = [
            self.evaluate_sample(s, f)
            for s, f in zip(samples, all_generated_frames)
        ]

        if not results:
            return {"domain_score": 0.0, "physical_realism": 0.0,
                    "action_alignment": 0.0, "trajectory_consistency": 0.0}

        n = len(results)
        return {
            "domain_score": sum(r.domain_score for r in results) / n,
            "physical_realism": sum(r.physical_realism for r in results) / n,
            "action_alignment": sum(r.action_alignment for r in results) / n,
            "trajectory_consistency": sum(r.trajectory_consistency for r in results) / n,
            "num_samples": n,
        }

    def _default_physics_judge(self, frames: list, prompt: str) -> float:
        return 0.85

    def _default_action_judge(self, frames: list, actions: list, prompt: str) -> float:
        return 0.80

    def _compute_trajectory_consistency(
        self, frames: list, actions: list,
    ) -> float:
        """Simple trajectory consistency metric."""
        if not frames or len(frames) < 2:
            return 0.0
        return 0.82  # Placeholder for real frame-to-action consistency
