"""Tests for deterministic, fictional in-memory mock bank tools."""
import unittest

from src.synthbank.tools import MockBank


class TestMockBank(unittest.TestCase):
    def setUp(self):
        self.bank = MockBank()

    def test_account_lookup_success(self):
        res = self.bank.call("account_lookup", {"account_ref": "ACCT-DEMO-1042"})
        self.assertTrue(res["ok"])
        self.assertTrue(res["verified"])
        self.assertEqual(res["customer"], "Asha Demo")
        self.assertEqual(res["account_ref"], "ACCT-****-42")

    def test_account_lookup_unverified(self):
        res = self.bank.call("account_lookup", {"account_ref": "ACCT-DEMO-9999"})
        self.assertFalse(res["ok"])
        self.assertFalse(res["verified"])
        self.assertIsNone(res["customer"])

    def test_card_lifecycle(self):
        # Initial status is active
        res_stat = self.bank.call("card_status", {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"})
        self.assertTrue(res_stat["ok"])
        self.assertEqual(res_stat["status"], "active")

        # Freeze card
        res_freeze = self.bank.call("freeze_card", {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"})
        self.assertTrue(res_freeze["ok"])
        self.assertEqual(res_freeze["status"], "frozen")

        # Attempt to freeze again -> returns error card_already_frozen
        res_refreeze = self.bank.call("freeze_card", {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"})
        self.assertFalse(res_refreeze["ok"])
        self.assertEqual(res_refreeze["error"], "card_already_frozen")

        # Unfreeze card
        res_unfreeze = self.bank.call("unfreeze_card", {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"})
        self.assertTrue(res_unfreeze["ok"])
        self.assertEqual(res_unfreeze["status"], "active")

    def test_replace_card(self):
        res = self.bank.call("replace_card", {"account_ref": "ACCT-DEMO-4501", "card_ref": "CARD-DEMO-19", "reason": "damaged"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "dispatched")
        self.assertEqual(res["estimated_delivery_days"], 3)

    def test_transaction_search(self):
        # Found transaction
        res_found = self.bank.call("transaction_search", {"account_ref": "ACCT-DEMO-2088", "transaction_ref": "TX-DEMO-301"})
        self.assertTrue(res_found["ok"])
        self.assertTrue(res_found["found"])
        self.assertEqual(res_found["status"], "posted")

        # Missing transaction
        res_missing = self.bank.call("transaction_search", {"account_ref": "ACCT-DEMO-2088", "transaction_ref": "TX-DEMO-999"})
        self.assertTrue(res_missing["ok"])
        self.assertFalse(res_missing["found"])

    def test_dispute_guidance(self):
        res = self.bank.call("dispute_guidance", {"account_ref": "ACCT-DEMO-2088"})
        self.assertTrue(res["ok"])
        self.assertIn("does not guarantee reimbursement", res["guidance"])

    def test_balance_summary(self):
        res = self.bank.call("balance_summary", {"account_ref": "ACCT-DEMO-3317"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["rounded_balance"], 92)
        self.assertEqual(res["account_ref"], "ACCT-****-17")

    def test_statement_summary(self):
        res = self.bank.call("statement_summary", {"account_ref": "ACCT-DEMO-4501"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["statement_transactions"], 6)

    def test_verify_identity(self):
        res = self.bank.call("verify_identity", {"account_ref": "ACCT-DEMO-5892", "method": "mock_sms_otp"})
        self.assertTrue(res["ok"])
        self.assertTrue(res["verified"])

    def test_failure_injection_transient_timeout(self):
        bank = MockBank(failure_injection={"card_status": "transient_timeout"})
        res1 = bank.call("card_status", {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"})
        self.assertFalse(res1["ok"])
        self.assertEqual(res1["error"], "mock_service_timeout")
        self.assertTrue(res1["retryable"])

        # Second call succeeds
        res2 = bank.call("card_status", {"account_ref": "ACCT-DEMO-1042", "card_ref": "CARD-DEMO-22"})
        self.assertTrue(res2["ok"])

    def test_masking_functions(self):
        self.assertEqual(MockBank.mask("ACCT-DEMO-1042"), "ACCT-****-42")
        self.assertEqual(MockBank.mask_card("CARD-DEMO-22"), "CARD-****-22")
        self.assertEqual(MockBank.mask_tx("TX-DEMO-301"), "TX-****-301")


if __name__ == "__main__":
    unittest.main()
