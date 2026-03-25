"""Tests for physics discriminators."""
import pytest
from abot_physworld.discriminator import (
    ChecklistDiscriminator, CoTDiscriminator, DecoupledDiscriminator,
    PhysicsScore, PHYSICS_CHECKLIST,
)


class TestChecklistDiscriminator:
    def test_default_score(self):
        d = ChecklistDiscriminator()
        score = d.score([None] * 4, "pick up object")
        assert 0 <= score.overall_score <= 1
        assert len(score.checklist_scores) == len(PHYSICS_CHECKLIST)

    def test_custom_checklist(self):
        d = ChecklistDiscriminator(checklist=["No penetration", "Obeys gravity"])
        score = d.score([None])
        assert len(score.checklist_scores) == 2


class TestDecoupledDiscriminator:
    def test_combined_score(self):
        d = DecoupledDiscriminator()
        score = d.score([None] * 4)
        assert 0 <= score.overall_score <= 1

    def test_preference_pair(self):
        d = DecoupledDiscriminator()
        preferred, sa, sb = d.create_preference_pair([None], [None])
        assert preferred in (0, 1)
        assert isinstance(sa, PhysicsScore)
