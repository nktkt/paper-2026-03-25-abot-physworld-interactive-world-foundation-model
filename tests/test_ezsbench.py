"""Tests for EZS-Bench evaluation."""
import pytest
from abot_physworld.ezsbench import EZSBenchEvaluator, EZSBenchSample


class TestEZSBenchEvaluator:
    def test_evaluate_sample(self):
        evaluator = EZSBenchEvaluator()
        sample = EZSBenchSample(sample_id="s1", prompt="pick up cube")
        result = evaluator.evaluate_sample(sample, [None] * 16)
        assert 0 <= result.physical_realism <= 1
        assert 0 <= result.action_alignment <= 1
        assert 0 <= result.domain_score <= 1

    def test_evaluate_batch(self):
        evaluator = EZSBenchEvaluator()
        samples = [EZSBenchSample(f"s{i}", prompt="task") for i in range(5)]
        frames = [[None] * 4 for _ in range(5)]
        metrics = evaluator.evaluate_batch(samples, frames)
        assert "domain_score" in metrics
        assert metrics["num_samples"] == 5

    def test_empty_batch(self):
        evaluator = EZSBenchEvaluator()
        metrics = evaluator.evaluate_batch([], [])
        assert metrics["domain_score"] == 0.0
