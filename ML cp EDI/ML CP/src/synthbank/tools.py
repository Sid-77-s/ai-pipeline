"""Deterministic, fictional, in-memory banking tools."""
from __future__ import annotations

from typing import Any


class MockBank:
    ALLOWED = {
        "account_lookup",
        "card_status",
        "freeze_card",
        "unfreeze_card",
        "replace_card",
        "transaction_search",
        "dispute_guidance",
        "balance_summary",
        "statement_summary",
        "verify_identity",
    }

    ACCOUNTS = {
        "ACCT-DEMO-1042": {"customer": "Asha Demo", "verified": True, "balance": 1284.52, "primary_card": "CARD-DEMO-22"},
        "ACCT-DEMO-2088": {"customer": "Ravi Example", "verified": True, "balance": 506.10, "primary_card": "CARD-DEMO-44"},
        "ACCT-DEMO-3317": {"customer": "Mina Sample", "verified": True, "balance": 92.34, "primary_card": "CARD-DEMO-88"},
        "ACCT-DEMO-4501": {"customer": "Carlos Fictional", "verified": True, "balance": 3450.00, "primary_card": "CARD-DEMO-19"},
        "ACCT-DEMO-5892": {"customer": "Devi Synthetic", "verified": True, "balance": 18.75, "primary_card": "CARD-DEMO-55"},
        "ACCT-DEMO-6120": {"customer": "Elena Mock", "verified": True, "balance": 7820.40, "primary_card": "CARD-DEMO-63"},
    }

    TRANSACTIONS = {
        ("ACCT-DEMO-2088", "TX-DEMO-301"): {"amount": 45.20, "merchant": "Mock Coffee", "status": "posted"},
        ("ACCT-DEMO-1042", "TX-DEMO-402"): {"amount": 120.00, "merchant": "Fictional Electronics", "status": "posted"},
        ("ACCT-DEMO-4501", "TX-DEMO-503"): {"amount": 899.99, "merchant": "Simulated Flights", "status": "posted"},
        ("ACCT-DEMO-6120", "TX-DEMO-604"): {"amount": 15.50, "merchant": "Demo Grocery", "status": "posted"},
    }

    def __init__(self, failure_injection: dict[str, str] | None = None) -> None:
        self.frozen_cards: set[str] = set()
        self.replacement_orders: set[str] = set()
        self.failure_injection: dict[str, str] = failure_injection or {}
        self._call_counts: dict[str, int] = {}

    def call(self, name: str, arguments: dict[str, Any], inject_failure: str | None = None) -> dict[str, Any]:
        if name not in self.ALLOWED:
            return {"ok": False, "error": "unknown_mock_tool"}

        self._call_counts[name] = self._call_counts.get(name, 0) + 1
        active_injection = inject_failure or self.failure_injection.get(name)

        if active_injection == "transient_timeout":
            # clear after one trigger to simulate successful retry
            if name in self.failure_injection:
                del self.failure_injection[name]
            return {"ok": False, "error": "mock_service_timeout", "retryable": True}

        if active_injection == "verification_required":
            if name in self.failure_injection:
                del self.failure_injection[name]
            return {"ok": False, "error": "verification_challenge_required", "retryable": True}

        account_ref = arguments.get("account_ref")
        account = self.ACCOUNTS.get(account_ref)

        if name == "account_lookup":
            return {
                "ok": bool(account),
                "verified": bool(account),
                "account_ref": self.mask(account_ref),
                "customer": account["customer"] if account else None,
            }

        if not account:
            return {"ok": False, "error": "account_not_verified"}

        if name == "verify_identity":
            method = arguments.get("method", "mock_sms_otp")
            return {"ok": True, "verified": True, "auth_method": method, "status": "verified"}

        if name == "card_status":
            card = arguments.get("card_ref", account.get("primary_card", "CARD-DEMO-22"))
            return {
                "ok": True,
                "card_ref": self.mask_card(card),
                "status": "frozen" if card in self.frozen_cards else "active",
            }

        if name == "freeze_card":
            card = arguments.get("card_ref", account.get("primary_card", "CARD-DEMO-22"))
            if card in self.frozen_cards or active_injection == "card_already_frozen":
                return {"ok": False, "error": "card_already_frozen", "card_ref": self.mask_card(card), "status": "frozen", "retryable": False}
            self.frozen_cards.add(card)
            return {"ok": True, "card_ref": self.mask_card(card), "status": "frozen"}

        if name == "unfreeze_card":
            card = arguments.get("card_ref", account.get("primary_card", "CARD-DEMO-22"))
            if card not in self.frozen_cards:
                return {"ok": False, "error": "card_not_frozen", "card_ref": self.mask_card(card), "status": "active"}
            self.frozen_cards.remove(card)
            return {"ok": True, "card_ref": self.mask_card(card), "status": "active"}

        if name == "replace_card":
            card = arguments.get("card_ref", account.get("primary_card", "CARD-DEMO-22"))
            reason = arguments.get("reason", "damaged")
            self.replacement_orders.add(card)
            return {
                "ok": True,
                "card_ref": self.mask_card(card),
                "replacement_ref": "REPL-DEMO-****-91",
                "reason": reason,
                "status": "dispatched",
                "estimated_delivery_days": 3,
            }

        if name == "transaction_search":
            transaction = arguments.get("transaction_ref")
            tx_data = self.TRANSACTIONS.get((account_ref, transaction))
            found = tx_data is not None
            return {
                "ok": True,
                "found": found,
                "transaction_ref": self.mask_tx(transaction) if found else None,
                "status": tx_data["status"] if found else None,
                "amount": tx_data["amount"] if found else None,
                "merchant": tx_data["merchant"] if found else None,
            }

        if name == "dispute_guidance":
            return {
                "ok": True,
                "guidance": "You can submit a dispute for review. Review does not guarantee reimbursement.",
            }

        if name == "balance_summary":
            return {"ok": True, "account_ref": self.mask(account_ref), "rounded_balance": round(account["balance"])}

        if name == "statement_summary":
            return {
                "ok": True,
                "account_ref": self.mask(account_ref),
                "period": "2026-09",
                "statement_transactions": 6,
                "statement_balance": round(account["balance"]),
            }

        return {"ok": False, "error": "unsupported_mock_tool"}

    @staticmethod
    def mask(value: str | None) -> str | None:
        if not value:
            return None
        if len(value) <= 7:
            return "****"
        return value[:5] + "****-" + value[-2:]

    @staticmethod
    def mask_card(value: str | None) -> str | None:
        if not value:
            return None
        return "CARD-****-" + value[-2:]

    @staticmethod
    def mask_tx(value: str | None) -> str | None:
        if not value:
            return None
        return "TX-****-" + value[-3:]
