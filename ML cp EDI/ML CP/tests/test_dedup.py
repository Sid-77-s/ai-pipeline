"""Tests for exact and near-duplicate deduplication."""
import unittest

from src.synthbank.dedup import deduplicate_pipeline, exact_deduplicate, near_duplicate_filter, normalized_hash
from src.synthbank.generation import OfflineProvider
from src.synthbank.schemas import ScenarioSeed, Trajectory


class TestDedup(unittest.TestCase):
    def setUp(self):
        self.provider = OfflineProvider()
        self.seed = ScenarioSeed(
            seed_id="seed-balance-inquiry-003",
            objective="Provide a masked balance summary for a fictional account",
            context={"customer": "Mina Sample", "account_ref": "ACCT-DEMO-3317"},
            persona="direct",
            available_tools=["account_lookup", "balance_summary"],
            tool_constraints=["mask account"],
            success_criteria=["balance returned"],
            failure_modes=["none"],
            difficulty=1,
            required_steps=["account_lookup", "balance_summary"],
            output_schema="support_answer_v1",
        )

    def test_exact_deduplicate(self):
        traj1 = self.provider.generate(self.seed, variant=0, run_id="run-1")
        traj2 = self.provider.generate(self.seed, variant=0, run_id="run-2")
        # Same request, events, and final answer -> exact duplicate
        unique, removed = exact_deduplicate([traj1, traj2])
        self.assertEqual(len(unique), 1)
        self.assertEqual(removed, 1)

    def test_near_duplicate_filter(self):
        traj1 = self.provider.generate(self.seed, variant=0, run_id="run-1")
        # Create a near duplicate with very minor punctuation difference
        traj2 = Trajectory(
            trajectory_id="near-dup-002",
            seed_id=traj1.seed_id,
            request=traj1.request + ".",
            events=traj1.events,
            final_answer=traj1.final_answer + " ",
            metadata=traj1.metadata,
        )
        unique, removed = near_duplicate_filter([traj1, traj2], threshold=0.85)
        self.assertEqual(len(unique), 1)
        self.assertEqual(removed, 1)

    def test_deliberately_similar_examples_are_removed(self):
        base = self.provider.generate(self.seed, variant=0, run_id="dedup-stress")
        near = base.model_copy(deep=True)
        near.trajectory_id = "deliberate-near-duplicate"
        near.request = base.request.rstrip(".") + " !"
        near.final_answer = base.final_answer.rstrip(".") + " ."
        unique, removed = near_duplicate_filter([base, near], threshold=0.82)
        self.assertEqual(len(unique), 1)
        self.assertEqual(removed, 1)

    def test_deduplicate_pipeline(self):
        traj1 = self.provider.generate(self.seed, variant=0, run_id="run-1")
        traj2 = self.provider.generate(self.seed, variant=1, run_id="run-1")
        traj3 = self.provider.generate(self.seed, variant=0, run_id="run-2")  # exact dup of traj1

        unique, stats = deduplicate_pipeline([traj1, traj2, traj3])
        self.assertEqual(len(unique), 2)
        self.assertEqual(stats["exact_duplicates_removed"], 1)
        self.assertEqual(stats["total_duplicates_removed"], 1)


if __name__ == "__main__":
    unittest.main()
