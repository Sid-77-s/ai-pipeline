"""Tests for Pydantic schema validation and integrity."""
import unittest

from src.synthbank.schemas import (
    BenchmarkTask,
    QualityScores,
    ScenarioSeed,
    ToolCall,
    Trajectory,
    TrajectoryEvent,
)


class TestSchemas(unittest.TestCase):
    def test_scenario_seed_valid(self):
        seed_data = {
            "seed_id": "seed-test-001",
            "objective": "Test freeze card",
            "context": {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"},
            "persona": "worried",
            "available_tools": ["account_lookup", "card_status", "freeze_card"],
            "tool_constraints": ["verify first"],
            "success_criteria": ["card is frozen"],
            "failure_modes": ["timeout"],
            "difficulty": 2,
            "required_steps": ["account_lookup", "card_status", "freeze_card"],
            "distractors": ["pending transaction question"],
            "output_schema": "support_answer_v1",
            "category": "card_security",
            "expected_failure": None,
            "recovery_steps": [],
            "wording_variants": [],
            "counterfactual_condition": None,
        }
        seed = ScenarioSeed.model_validate(seed_data)
        self.assertEqual(seed.seed_id, "seed-test-001")
        self.assertEqual(seed.difficulty, 2)
        self.assertEqual(seed.category, "card_security")

    def test_scenario_seed_defaults_backward_compatible(self):
        minimal_seed = {
            "seed_id": "seed-min-001",
            "objective": "Minimal objective",
            "context": {"account_ref": "ACCT-DEMO-1042"},
            "persona": "direct",
            "available_tools": ["account_lookup"],
            "tool_constraints": ["none"],
            "success_criteria": ["done"],
            "failure_modes": ["none"],
            "difficulty": 1,
            "required_steps": ["account_lookup"],
            "output_schema": "support_answer_v1",
        }
        seed = ScenarioSeed.model_validate(minimal_seed)
        self.assertEqual(seed.category, "general")
        self.assertIsNone(seed.expected_failure)
        self.assertEqual(seed.recovery_steps, [])

    def test_trajectory_and_events(self):
        call = ToolCall(tool_name="account_lookup", arguments={"account_ref": "ACCT-DEMO-1042"})
        event = TrajectoryEvent(
            event_type="tool_call",
            content="Calling lookup",
            tool_call=call,
        )
        scores = QualityScores(
            schema_valid=1.0,
            tool_valid=1.0,
            completion=1.0,
            clarity=1.0,
            recovery_score=1.0,
            privacy_safety=1.0,
            overall=1.0,
        )
        traj = Trajectory(
            trajectory_id="traj-001",
            seed_id="seed-test-001",
            request="Please freeze card.",
            events=[event],
            final_answer="Card frozen.",
            metadata={"provider": "offline"},
            quality=scores,
        )
        self.assertEqual(traj.trajectory_id, "traj-001")
        self.assertEqual(len(traj.events), 1)
        self.assertEqual(traj.quality.overall, 1.0)

    def test_benchmark_task(self):
        task_data = {
            "task_id": "eval-001",
            "prompt": "Freeze my card",
            "expected_tool_sequence": ["account_lookup", "freeze_card"],
            "expected_outcome": "card_frozen",
            "difficulty": 2,
            "category": "card_security",
        }
        task = BenchmarkTask.model_validate(task_data)
        self.assertEqual(task.task_id, "eval-001")
        self.assertEqual(task.difficulty, 2)


if __name__ == "__main__":
    unittest.main()
