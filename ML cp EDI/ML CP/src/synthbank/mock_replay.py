"""Replay AI-generated tool calls using deterministic mock banking tools."""

from .tools import MockBank


def replay_mock_results(events, seed):
    bank = MockBank()

    card_ref = seed.context.get("card_ref")

    if (
        seed.expected_failure == "card_already_frozen"
        or "unfreeze" in seed.objective.lower()
    ) and card_ref:
        bank.frozen_cards.add(card_ref)

    pending_call = None
    card_status_calls = 0
    account_lookup_calls = 0

    for event in events:

        if event.get("event_type") == "tool_call":
            pending_call = event.get("tool_call")

        elif event.get("event_type") == "tool_result":

            if pending_call is None:
                continue

            tool_name = pending_call["tool_name"]
            arguments = pending_call["arguments"]

            if tool_name not in MockBank.ALLOWED:
                pending_call = None
                continue

            injection = None

            if (
                seed.expected_failure == "transient_timeout"
                and tool_name == "card_status"
            ):
                card_status_calls += 1
                if card_status_calls == 1:
                    injection = "transient_timeout"

            if (
                seed.expected_failure == "verification_required"
                and tool_name == "account_lookup"
            ):
                account_lookup_calls += 1
                if account_lookup_calls == 1:
                    injection = "verification_required"

            event["result"] = bank.call(
                tool_name,
                arguments,
                inject_failure=injection,
            )

            pending_call = None

    return events