"""Decoupled physics discriminators for preference labeling.

The paper uses two VLM-based discriminators:
1. Qwen3-VL: Task-specific physics checklists (penetration, gravity, contact)
2. Gemini 3 Pro: Chain-of-thought physics scoring

This module provides the interface and mock implementations.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple
from enum import Enum


class PhysicsViolation(Enum):
    OBJECT_PENETRATION = "object_penetration"
    ANTI_GRAVITY = "anti_gravity"
    CONTACT_INCONSISTENCY = "contact_inconsistency"
    DEFORMATION_ERROR = "deformation_error"
    TRAJECTORY_DISCONTINUITY = "trajectory_discontinuity"
    NONE = "none"


@dataclass
class PhysicsScore:
    """Physics scoring result for a single video."""
    overall_score: float = 0.0          # [0, 1]
    violations: List[PhysicsViolation] = None
    checklist_scores: Dict[str, float] = None  # Per-checklist item scores
    reasoning: str = ""

    def __post_init__(self):
        if self.violations is None:
            self.violations = []
        if self.checklist_scores is None:
            self.checklist_scores = {}


PHYSICS_CHECKLIST = [
    "No object penetration or clipping",
    "Objects obey gravity when unsupported",
    "Grasped objects move with the gripper",
    "Contact forces produce realistic deformation",
    "Object trajectories are temporally smooth",
    "No objects spontaneously appearing or disappearing",
    "Fluid/particle dynamics are physically consistent",
    "Articulated objects respect joint constraints",
]


class PhysicsDiscriminator:
    """Base interface for physics discriminators."""

    def score(self, video_frames: list, prompt: str = "") -> PhysicsScore:
        raise NotImplementedError


class ChecklistDiscriminator(PhysicsDiscriminator):
    """Checklist-based physics discriminator (like Qwen3-VL role).

    Evaluates each physics checklist item and produces a weighted score.
    """

    def __init__(self, checklist: Optional[List[str]] = None,
                 scorer: Optional[Callable] = None):
        self.checklist = checklist or PHYSICS_CHECKLIST
        self._scorer = scorer

    def score(self, video_frames: list, prompt: str = "") -> PhysicsScore:
        if self._scorer:
            return self._scorer(video_frames, prompt, self.checklist)
        return self._default_score(video_frames, prompt)

    def _default_score(self, video_frames: list, prompt: str) -> PhysicsScore:
        """Default scoring: all checks pass (for testing)."""
        scores = {item: 1.0 for item in self.checklist}
        return PhysicsScore(
            overall_score=sum(scores.values()) / len(scores),
            violations=[],
            checklist_scores=scores,
            reasoning="All physics checks passed (default scorer).",
        )


class CoTDiscriminator(PhysicsDiscriminator):
    """Chain-of-thought physics scorer (like Gemini 3 Pro role).

    Produces a detailed reasoning trace before scoring.
    """

    def __init__(self, scorer: Optional[Callable] = None):
        self._scorer = scorer

    def score(self, video_frames: list, prompt: str = "") -> PhysicsScore:
        if self._scorer:
            return self._scorer(video_frames, prompt)
        return PhysicsScore(
            overall_score=0.85,
            violations=[],
            reasoning="CoT: The video shows a robot performing manipulation. "
                      "Objects respond to contact realistically. No penetration observed.",
        )


class DecoupledDiscriminator:
    """Combines checklist and CoT discriminators for robust scoring."""

    def __init__(
        self,
        checklist: Optional[ChecklistDiscriminator] = None,
        cot: Optional[CoTDiscriminator] = None,
        checklist_weight: float = 0.5,
    ):
        self.checklist = checklist or ChecklistDiscriminator()
        self.cot = cot or CoTDiscriminator()
        self.checklist_weight = checklist_weight

    def score(self, video_frames: list, prompt: str = "") -> PhysicsScore:
        """Score using both discriminators and combine."""
        score_cl = self.checklist.score(video_frames, prompt)
        score_cot = self.cot.score(video_frames, prompt)

        combined = (
            self.checklist_weight * score_cl.overall_score +
            (1 - self.checklist_weight) * score_cot.overall_score
        )
        all_violations = score_cl.violations + score_cot.violations

        return PhysicsScore(
            overall_score=combined,
            violations=all_violations,
            checklist_scores=score_cl.checklist_scores,
            reasoning=f"Checklist: {score_cl.reasoning}\nCoT: {score_cot.reasoning}",
        )

    def create_preference_pair(
        self,
        video_a_frames: list,
        video_b_frames: list,
        prompt: str = "",
    ) -> Tuple[int, PhysicsScore, PhysicsScore]:
        """Compare two videos and return preference.

        Returns:
            (preferred_idx, score_a, score_b) where preferred_idx is 0 or 1.
        """
        score_a = self.score(video_a_frames, prompt)
        score_b = self.score(video_b_frames, prompt)
        preferred = 0 if score_a.overall_score >= score_b.overall_score else 1
        return preferred, score_a, score_b
