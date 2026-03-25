"""ABot-PhysWorld: Interactive World Foundation Model for Robotic Manipulation.

Unofficial implementation of ABot-PhysWorld (arXiv:2603.23376).
"""

from .config import FullConfig, DiTConfig, ActionConfig, ParallelContextConfig, DPOConfig, TINY_CONFIG
from .dit import DiTBackbone, DiTBlock
from .action_encoder import ActionEncoder, GaussianSplatter
from .parallel_context import ParallelContextModule, ParallelContextBlock
from .physics_dpo import PhysicsDPOTrainer, compute_dpo_loss, PhysicsPreferencePair
from .discriminator import (
    DecoupledDiscriminator, ChecklistDiscriminator, CoTDiscriminator,
    PhysicsScore, PhysicsViolation, PHYSICS_CHECKLIST,
)
from .ezsbench import EZSBenchEvaluator, EZSBenchSample, EZSBenchResult
from .model import ABotPhysWorld
from .inference import generate_video

__version__ = "0.1.0"
