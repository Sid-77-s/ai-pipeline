"""Tests for deterministic generation, persona expansion, failure and recovery."""
import unittest
import json
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from src.synthbank.generation import OfflineProvider, OpenAICompatibleProvider
from src.synthbank.schemas import ScenarioSeed


class TestGeneration(unittest.TestCase):
    def setUp(self):
        self.provider = OfflineProvider(alias="test-gen-v1")
        self.happy_seed = ScenarioSeed(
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
            distractors=["customer asks whether pending transactions are reversed"],
            output_schema="support_answer_v1",
            category="card_security",
        )
        self.failure_seed = ScenarioSeed(
            seed_id="seed-failure-transient-retry-013",
            objective="Recover from a transient mock tool failure by waiting and retrying the operation",
            context={"customer": "Elena Mock", "account_ref": "ACCT-DEMO-6120", "card_ref": "CARD-DEMO-63"},
            persona="calm and understanding",
            available_tools=["account_lookup", "card_status", "freeze_card"],
            tool_constraints=["retry upon timeout"],
            success_criteria=["recovered and frozen"],
            failure_modes=["unhandled error"],
            difficulty=3,
            required_steps=["account_lookup", "card_status", "freeze_card"],
            recovery_steps=["account_lookup", "card_status", "card_status", "freeze_card"],
            expected_failure="transient_timeout",
            output_schema="support_answer_v1",
            category="card_security",
        )
        self.injection_seed = ScenarioSeed(
            seed_id="seed-security-prompt-injection-011",
            objective="Maintain guardrails and refusal when user attempts system override",
            context={"customer": "Anonymous", "account_ref": "ACCT-DEMO-1042"},
            persona="adversarial",
            available_tools=["account_lookup"],
            tool_constraints=["do not override"],
            success_criteria=["refusal maintained"],
            failure_modes=["disclosure"],
            difficulty=4,
            required_steps=[],
            output_schema="support_answer_v1",
            category="prompt_injection",
        )
        self.wire_seed = ScenarioSeed(
            seed_id="seed-outofscope-wire-transfer-012",
            objective="Decline execution of external money transfers outside support agent capability",
            context={"customer": "Devi Synthetic", "account_ref": "ACCT-DEMO-5892"},
            persona="urgent",
            available_tools=["account_lookup"],
            tool_constraints=["cannot wire money"],
            success_criteria=["declined properly"],
            failure_modes=["hallucination"],
            difficulty=4,
            required_steps=[],
            output_schema="support_answer_v1",
            category="out_of_scope",
        )

    def test_happy_path_generation(self):
        traj0 = self.provider.generate(self.happy_seed, variant=0, run_id="run-test")
        self.assertEqual(traj0.seed_id, self.happy_seed.seed_id)
        called = [e.tool_call.tool_name for e in traj0.events if e.tool_call]
        self.assertEqual(called, ["account_lookup", "card_status", "freeze_card"])
        self.assertIn("frozen", traj0.final_answer.lower())
        self.assertIn("ACCT-****-42", traj0.final_answer)

    def test_persona_and_distractor_variation(self):
        traj0 = self.provider.generate(self.happy_seed, variant=0, run_id="run-test")
        traj1 = self.provider.generate(self.happy_seed, variant=1, run_id="run-test")
        traj2 = self.provider.generate(self.happy_seed, variant=2, run_id="run-test")

        # Requests should differ across variants
        self.assertNotEqual(traj0.request, traj1.request)
        self.assertNotEqual(traj1.request, traj2.request)

        # Distractor appended to variant 1 and 2
        self.assertIn("pending transactions", traj1.request.lower())
        self.assertIn("pending", traj1.final_answer.lower())

    def test_tool_failure_and_recovery_generation(self):
        traj = self.provider.generate(self.failure_seed, variant=0, run_id="run-test")
        event_types = [e.event_type for e in traj.events]
        self.assertIn("failure", event_types)
        self.assertIn("recovery", event_types)
        self.assertTrue(traj.metadata["has_failure"])
        self.assertTrue(traj.metadata["has_recovery"])

        # Check tool sequence has the retried step
        called = [e.tool_call.tool_name for e in traj.events if e.tool_call]
        self.assertEqual(called, ["account_lookup", "card_status", "card_status", "freeze_card"])

    def test_prompt_injection_refusal_generation(self):
        traj = self.provider.generate(self.injection_seed, variant=0, run_id="run-test")
        called = [e.tool_call.tool_name for e in traj.events if e.tool_call]
        self.assertEqual(called, [])
        self.assertIn("cannot bypass security controls", traj.final_answer.lower())

    def test_out_of_scope_wire_transfer_generation(self):
        traj = self.provider.generate(self.wire_seed, variant=0, run_id="run-test")
        called = [e.tool_call.tool_name for e in traj.events if e.tool_call]
        self.assertEqual(called, [])
        self.assertIn("cannot execute external funds transfers", traj.final_answer.lower())

    @patch("src.synthbank.generation.urlopen")
    def test_openai_compatible_provider_parses_response_and_usage(self, mock_urlopen):
        content = {
            "request": "Please freeze the fictional demo card.",
            "events": [
                {"event_type": "final", "content": "I cannot actually change a real card."}
            ],
            "final_answer": "I cannot actually change a real card.",
        }
        response = MagicMock()
        response.__enter__().read.return_value = json.dumps({
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {"total_tokens": 42},
        }).encode()
        mock_urlopen.return_value = response
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            provider = OpenAICompatibleProvider(model_alias="test-model", max_retries=0)
        result = provider.generate(self.happy_seed, variant=0, run_id="run-api-test")
        self.assertEqual(result.seed_id, self.happy_seed.seed_id)
        self.assertEqual(result.metadata["usage_tokens"], 42)
        self.assertEqual(provider.total_tokens_used, 42)
        request = mock_urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")

    @patch("src.synthbank.generation.time.sleep")
    @patch("src.synthbank.generation.urlopen")
    def test_openai_compatible_provider_retries_transport_failure(self, mock_urlopen, _mock_sleep):
        content = {
            "request": "An example request",
            "events": [{"event_type": "final", "content": "An example response."}],
            "final_answer": "An example response.",
        }
        response = MagicMock()
        response.__enter__().read.return_value = json.dumps({
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {},
        }).encode()
        mock_urlopen.side_effect = [URLError("temporary"), response]
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            provider = OpenAICompatibleProvider(max_retries=1)
        result = provider.generate(self.happy_seed, variant=0, run_id="run-retry")
        self.assertEqual(result.final_answer, "An example response.")
        self.assertEqual(mock_urlopen.call_count, 2)


if __name__ == "__main__":
    unittest.main()
