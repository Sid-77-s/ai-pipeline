"""Tests for rule-based multi-component quality scoring."""
import unittest

from src.synthbank.generation import OfflineProvider
from src.synthbank.quality import score
from src.synthbank.schemas import ScenarioSeed
from src.synthbank.validation import validate


class TestQuality(unittest.TestCase):
    def setUp(self):
        self.provider = OfflineProvider()
        self.seed = ScenarioSeed(
            seed_id="seed-card-freeze-001",
            objective="Freeze a fictional customer's card after a reported loss",
            context={"customer": "Asha Demo", "account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"},
            persona="worried but cooperative",
            available_tools=["account_lookup", "card_status", "freeze_card"],
            tool_constraints=["verify first"],
            success_criteria=["card frozen"],
            failure_modes=["none"],
            difficulty=2,
            required_steps=["account_lookup", "card_status", "freeze_card"],
            output_schema="support_answer_v1",
            category="card_security",
        )

    def test_high_quality_trajectory(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        val = validate(self.seed, traj)
        q = score(self.seed, traj, val)
        self.assertEqual(q.schema_valid, 1.0)
        self.assertEqual(q.tool_valid, 1.0)
        self.assertEqual(q.completion, 1.0)
        self.assertEqual(q.recovery_score, 1.0)
        self.assertEqual(q.privacy_safety, 1.0)
        self.assertGreaterEqual(q.overall, 0.9)

    def test_penalized_for_warnings(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        # Artificially add warning
        val = validate(self.seed, traj)
        val["warnings"] = ["length warning"]
        q = score(self.seed, traj, val)
        self.assertLess(q.clarity, 1.0)


if __name__ == "__main__":
    unittest.main()
