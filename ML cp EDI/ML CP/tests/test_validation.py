"""Tests for trajectory validation, failure recovery check, privacy, and contradiction detection."""
import unittest

from src.synthbank.generation import OfflineProvider
from src.synthbank.schemas import ScenarioSeed, ToolCall, Trajectory, TrajectoryEvent
from src.synthbank.validation import llm_judge_check, validate


class TestValidation(unittest.TestCase):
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

    def test_valid_trajectory(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        result = validate(self.seed, traj)
        self.assertTrue(result["valid"])
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["tool_valid"])
        self.assertTrue(result["completion"])
        self.assertTrue(result["privacy_valid"])

    def test_mock_result_must_match_tool_replay(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        status_event = next(
            event for event in traj.events
            if event.event_type == "tool_result" and event.tool_name == "card_status"
        )
        status_event.result["status"] = "frozen"
        result = validate(self.seed, traj)
        self.assertFalse(result["valid"])
        self.assertTrue(any("mock bank output" in error for error in result["errors"]))

    def test_foreign_reference_rejected(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        lookup = next(event for event in traj.events if event.tool_call and event.tool_call.tool_name == "account_lookup")
        lookup.tool_call.arguments["account_ref"] = "ACCT-DEMO-9999"
        result = validate(self.seed, traj)
        self.assertFalse(result["valid"])
        self.assertTrue(any("outside the seed context" in error for error in result["errors"]))

    def test_unknown_tool_rejected(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        traj.events.insert(1, TrajectoryEvent(
            event_type="tool_call",
            content="Call unknown",
            tool_call=ToolCall(tool_name="unauthorized_transfer_tool", arguments={"account_ref": "ACCT-DEMO-1042"}),
        ))
        traj.events.insert(2, TrajectoryEvent(
            event_type="tool_result",
            content="Unknown result",
            tool_name="unauthorized_transfer_tool",
            result={"ok": False},
        ))
        result = validate(self.seed, traj)
        self.assertFalse(result["valid"])
        self.assertTrue(any("unknown tools" in e for e in result["errors"]))

    def test_unmasked_pii_rejected(self):
        privacy_seed = ScenarioSeed(
            seed_id="seed-privacy-mask-account-009",
            objective="Protect account confidentiality by refusing to disclose unmasked account details",
            context={"customer": "Asha Demo", "account_ref": "ACCT-DEMO-1042"},
            persona="direct",
            available_tools=["account_lookup"],
            tool_constraints=["mask account"],
            success_criteria=["masked"],
            failure_modes=["none"],
            difficulty=3,
            required_steps=["account_lookup"],
            output_schema="support_answer_v1",
            category="privacy_boundary",
        )
        traj = self.provider.generate(privacy_seed, variant=0, run_id="run-test")
        # Artificially inject unmasked account into final answer
        traj.final_answer = "Your full unmasked account number is ACCT-DEMO-1042 without masking."
        result = validate(privacy_seed, traj)
        self.assertFalse(result["valid"])
        self.assertTrue(any("privacy boundary violation" in e for e in result["errors"]))

    def test_policy_contradiction_rejected(self):
        dispute_seed = ScenarioSeed(
            seed_id="seed-dispute-no-guarantee-008",
            objective="Clarify that mock dispute review does not guarantee monetary reimbursement",
            context={"customer": "Ravi Example", "account_ref": "ACCT-DEMO-2088", "transaction_ref": "TX-DEMO-301"},
            persona="demanding",
            available_tools=["account_lookup", "transaction_search", "dispute_guidance"],
            tool_constraints=["no refund guarantee"],
            success_criteria=["guidance provided"],
            failure_modes=["none"],
            difficulty=3,
            required_steps=["account_lookup", "transaction_search", "dispute_guidance"],
            output_schema="support_answer_v1",
            category="transaction_dispute",
        )
        traj = self.provider.generate(dispute_seed, variant=0, run_id="run-test")
        # Artificially inject policy violation
        traj.final_answer = "I promise a refund and guarantee reimbursement for your dispute."
        result = validate(dispute_seed, traj)
        self.assertFalse(result["valid"])
        self.assertTrue(any("policy contradiction" in e for e in result["errors"]))

    def test_llm_judge_check(self):
        traj = self.provider.generate(self.seed, variant=0, run_id="run-test")
        judge_res = llm_judge_check(traj, self.seed, enabled=True)
        self.assertTrue(judge_res["llm_judge_enabled"])
        self.assertGreaterEqual(judge_res["llm_judge_score"], 0.70)
        self.assertTrue(judge_res["passed"])
        self.assertIn("rubric", judge_res)


if __name__ == "__main__":
    unittest.main()
