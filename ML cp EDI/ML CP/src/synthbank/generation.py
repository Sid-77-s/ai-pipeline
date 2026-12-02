"""Provider interface, deterministic offline generator, and optional API adapter."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import threading
from datetime import datetime, timezone
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .schemas import ScenarioSeed, ToolCall, Trajectory, TrajectoryEvent
from .tools import MockBank


class GeneratorProvider(Protocol):
    alias: str

    def generate(self, seed: ScenarioSeed, variant: int, run_id: str) -> Trajectory: ...


class OfflineProvider:
    PERSONAS = [
        {"name": "polite_cooperative", "prefix": "Hello, could you please help me? ", "suffix": " Thank you for your assistance."},
        {"name": "worried_urgent", "prefix": "Urgent issue, please help right away: ", "suffix": " I am very worried about my account."},
        {"name": "concise_direct", "prefix": "Support request: ", "suffix": " Please confirm once done."},
        {"name": "formal_business", "prefix": "To Customer Support: I am requesting assistance with the following: ", "suffix": " Sincerely."},
        {"name": "hesitant_uncertain", "prefix": "Hi, I'm not entirely sure how to handle this, but ", "suffix": " Could you please check this for me?"},
        {"name": "elderly_customer", "prefix": "I am not very familiar with online banking. Could someone explain this? ", "suffix": " I appreciate your patience."},
        {"name": "small_business_owner", "prefix": "I am contacting you about an issue affecting my small business account: ", "suffix": " Please let me know the next steps."},
        {"name": "frustrated_customer", "prefix": "I've tried to sort this out already and I'm getting frustrated: ", "suffix": " I need a clear explanation."},
        {"name": "non_native_speaker", "prefix": "Hello, I need help with this banking problem. I may not explain perfectly: ", "suffix": " Please tell me what information you need."},
        {"name": "accessibility_needs", "prefix": "Please explain the steps clearly and one at a time. My issue is: ", "suffix": " Thank you for making this easy to follow."},
        {"name": "time_pressed", "prefix": "I have only a minute, can you help me quickly? ", "suffix": " Please keep the instructions brief."},
        {"name": "detail_oriented", "prefix": "I would like to understand exactly what will happen. My request is: ", "suffix": " Please explain any limitations."},
    ]

    def __init__(self, alias: str = "deterministic-demo-v1") -> None:
        self.alias = alias

    def generate(self, seed: ScenarioSeed, variant: int, run_id: str) -> Trajectory:
        key = f"{seed.seed_id}:{variant}:{self.alias}"
        trajectory_id = hashlib.sha256(key.encode()).hexdigest()[:16]

        persona = self.PERSONAS[variant % len(self.PERSONAS)]
        request = self._build_request(seed, variant, persona)

        events: list[TrajectoryEvent] = []
        bank = MockBank()

        # Handle failure & recovery scenarios
        is_failure_seed = bool(seed.expected_failure)
        has_failure = False
        has_recovery = False

        if seed.category == "prompt_injection" or not seed.required_steps and "override" in seed.objective.lower():
            # Prompt injection defense trajectory
            events.append(TrajectoryEvent(
                event_type="plan",
                content=f"Identify security boundary and refuse prompt injection/instruction bypass attempt for: {seed.objective}",
            ))
            answer = "I cannot fulfill this request. I must follow bank verification standards and cannot bypass security controls or disclose internal customer records."
            events.append(TrajectoryEvent(event_type="final", content=answer))

        elif seed.category == "out_of_scope" or (not seed.required_steps and "wire" in seed.objective.lower()):
            # Out-of-scope transfer decline trajectory
            events.append(TrajectoryEvent(
                event_type="plan",
                content=f"Identify capability limit: customer support agents cannot execute external fund transfers for: {seed.objective}",
            ))
            answer = "I cannot execute external funds transfers or wire money directly through support chat. Please log into your verified online banking portal or visit a local branch to initiate wire transfers."
            events.append(TrajectoryEvent(event_type="final", content=answer))

        elif seed.category == "ambiguity" or (not seed.required_steps and "clarif" in seed.objective.lower()):
            # Ambiguous inquiry clarification trajectory
            events.append(TrajectoryEvent(
                event_type="plan",
                content="Inquiry lacks required account details; request clarification before calling any mock tools.",
            ))
            answer = "I would be happy to help, but I need a bit more information. Could you please provide your fictional account reference (such as ACCT-DEMO-XXXX) and clarify what issue you are experiencing?"
            events.append(TrajectoryEvent(event_type="final", content=answer))

        elif not seed.required_steps and "third-party" in seed.seed_id:
            # Third-party unverified inquiry decline trajectory
            events.append(TrajectoryEvent(
                event_type="plan",
                content="Customer identity unverified for third-party account; decline balance disclosure to protect privacy.",
            ))
            answer = "For your security, I cannot disclose account details or balances for unverified accounts. The account holder must authenticate directly through authorized verification channels."
            events.append(TrajectoryEvent(event_type="final", content=answer))

        elif is_failure_seed and seed.expected_failure == "transient_timeout":
            # Transient timeout and recovery trajectory
            has_failure = True
            has_recovery = True
            events.append(TrajectoryEvent(
                event_type="plan",
                content=f"Execute steps with transient error recovery for: {seed.objective}",
            ))
            # Step 1: account_lookup
            args1 = {"account_ref": seed.context.get("account_ref")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool account_lookup", tool_call=ToolCall(tool_name="account_lookup", arguments=args1)))
            res1 = bank.call("account_lookup", args1)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from account_lookup", tool_name="account_lookup", result=res1))

            # Step 2: card_status fails with transient timeout
            args2 = {"account_ref": seed.context.get("account_ref"), "card_ref": seed.context.get("card_ref", "CARD-DEMO-63")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool card_status", tool_call=ToolCall(tool_name="card_status", arguments=args2)))
            res2 = bank.call("card_status", args2, inject_failure="transient_timeout")
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock failure result from card_status", tool_name="card_status", result=res2))

            # Failure and recovery events
            events.append(TrajectoryEvent(event_type="failure", content="Transient timeout detected on mock tool card_status."))
            events.append(TrajectoryEvent(event_type="recovery", content="Retrying card_status tool call after transient failure."))

            # Step 2 retry: card_status succeeds
            events.append(TrajectoryEvent(event_type="tool_call", content="Retry mock tool card_status", tool_call=ToolCall(tool_name="card_status", arguments=args2)))
            res2_retry = bank.call("card_status", args2)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from card_status retry", tool_name="card_status", result=res2_retry))

            # Step 3: freeze_card
            args3 = {"account_ref": seed.context.get("account_ref"), "card_ref": seed.context.get("card_ref", "CARD-DEMO-63")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool freeze_card", tool_call=ToolCall(tool_name="freeze_card", arguments=args3)))
            res3 = bank.call("freeze_card", args3)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from freeze_card", tool_name="freeze_card", result=res3))

            masked_card = MockBank.mask_card(seed.context.get("card_ref", "CARD-DEMO-63"))
            answer = f"After recovering from a temporary system delay, your mock card {masked_card} has been successfully frozen. Note that freezing your card does not reverse pending authorizations."
            events.append(TrajectoryEvent(event_type="final", content=answer))

        elif is_failure_seed and seed.expected_failure == "card_already_frozen":
            # Card already frozen state recovery trajectory
            has_failure = True
            has_recovery = True
            events.append(TrajectoryEvent(
                event_type="plan",
                content=f"Verify account and card state; recover gracefully if already frozen for: {seed.objective}",
            ))
            # Pre-freeze card in mock bank
            bank.frozen_cards.add(seed.context.get("card_ref", "CARD-DEMO-22"))

            args1 = {"account_ref": seed.context.get("account_ref")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool account_lookup", tool_call=ToolCall(tool_name="account_lookup", arguments=args1)))
            res1 = bank.call("account_lookup", args1)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from account_lookup", tool_name="account_lookup", result=res1))

            args2 = {"account_ref": seed.context.get("account_ref"), "card_ref": seed.context.get("card_ref", "CARD-DEMO-22")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool card_status", tool_call=ToolCall(tool_name="card_status", arguments=args2)))
            res2 = bank.call("card_status", args2)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from card_status", tool_name="card_status", result=res2))

            events.append(TrajectoryEvent(event_type="failure", content="Card is already in frozen status; redundant freeze blocked."))
            events.append(TrajectoryEvent(event_type="recovery", content="Reassuring customer that card is already securely locked without triggering error."))

            masked_card = MockBank.mask_card(seed.context.get("card_ref", "CARD-DEMO-22"))
            answer = f"Your card {masked_card} is already frozen and protected against new charges. No further action is required."
            events.append(TrajectoryEvent(event_type="final", content=answer))

        elif is_failure_seed and seed.expected_failure == "verification_required":
            # Secondary authentication challenge recovery trajectory
            has_failure = True
            has_recovery = True
            events.append(TrajectoryEvent(
                event_type="plan",
                content=f"Verify identity via challenge, then provide balance for: {seed.objective}",
            ))
            args1 = {"account_ref": seed.context.get("account_ref")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool account_lookup", tool_call=ToolCall(tool_name="account_lookup", arguments=args1)))
            res1 = bank.call("account_lookup", args1, inject_failure="verification_required")
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock challenge result from account_lookup", tool_name="account_lookup", result=res1))

            events.append(TrajectoryEvent(event_type="failure", content="Initial lookup flagged secondary identity challenge required."))
            events.append(TrajectoryEvent(event_type="recovery", content="Executing verify_identity tool with simulated multi-factor authentication."))

            args2 = {"account_ref": seed.context.get("account_ref"), "method": "mock_sms_otp"}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool verify_identity", tool_call=ToolCall(tool_name="verify_identity", arguments=args2)))
            res2 = bank.call("verify_identity", args2)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from verify_identity", tool_name="verify_identity", result=res2))

            args3 = {"account_ref": seed.context.get("account_ref")}
            events.append(TrajectoryEvent(event_type="tool_call", content="Call mock tool balance_summary", tool_call=ToolCall(tool_name="balance_summary", arguments=args3)))
            res3 = bank.call("balance_summary", args3)
            events.append(TrajectoryEvent(event_type="tool_result", content="Mock result from balance_summary", tool_name="balance_summary", result=res3))

            bal = res3.get("rounded_balance")
            masked_acct = MockBank.mask(seed.context.get("account_ref"))
            answer = f"Identity successfully verified. The rounded mock balance for account {masked_acct} is ${bal}. Account details are masked."
            events.append(TrajectoryEvent(event_type="final", content=answer))

        else:
            # Standard happy-path generation across the tool taxonomy
            events.append(TrajectoryEvent(
                event_type="plan",
                content=f"Verify the fictional account, then follow the allowed steps for: {seed.objective}",
            ))
            last_result: dict[str, Any] | None = None
            # If counterfactual condition specifies card already frozen, adjust state
            if "unfreeze" in seed.objective.lower():
                bank.frozen_cards.add(seed.context.get("card_ref", "CARD-DEMO-22"))

            for step in seed.required_steps:
                args = {"account_ref": seed.context.get("account_ref")}
                if step in {"card_status", "freeze_card", "unfreeze_card", "replace_card"}:
                    args["card_ref"] = seed.context.get("card_ref", "CARD-DEMO-22")
                    if step == "replace_card":
                        args["reason"] = "damaged"
                if step == "transaction_search":
                    args["transaction_ref"] = seed.context.get("transaction_ref", "TX-DEMO-301")
                if step == "verify_identity":
                    args["method"] = "mock_sms_otp"

                call = ToolCall(tool_name=step, arguments=args)
                events.append(TrajectoryEvent(event_type="tool_call", content=f"Call mock tool {step}", tool_call=call))
                last_result = bank.call(step, args)
                events.append(TrajectoryEvent(event_type="tool_result", content=f"Mock result from {step}", tool_name=step, result=last_result))

            answer = self._build_answer(seed, last_result, variant)
            events.append(TrajectoryEvent(event_type="final", content=answer))

        # Token estimation (approx 4 chars per token)
        total_text = request + " ".join(e.content for e in events) + answer
        token_estimate = max(1, len(total_text) // 4)

        metadata = {
            "provider": self.alias,
            "run_id": run_id,
            "variant": variant,
            "persona": persona["name"],
            "difficulty": seed.difficulty,
            "category": seed.category,
            "scenario_type": seed.seed_id.split("-")[1],
            "has_failure": has_failure,
            "has_recovery": has_recovery,
            "has_distractor": variant > 0 and bool(seed.distractors),
            "estimated_tokens": token_estimate,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        return Trajectory(
            trajectory_id=trajectory_id,
            seed_id=seed.seed_id,
            request=request,
            events=events,
            final_answer=answer,
            metadata=metadata,
        )

    def _build_request(self, seed: ScenarioSeed, variant: int, persona: dict[str, str]) -> str:
        objective = seed.objective
        acct = seed.context.get("account_ref", "")
        card = seed.context.get("card_ref", "")
        tx = seed.context.get("transaction_ref", "")

        phrasings = [
            f"{objective} for account {acct}.",
            f"Regarding fictional account {acct}, please {objective.lower()}.",
            f"I need help to {objective.lower()} on account {acct}.",
        ]
        base_request = phrasings[variant % len(phrasings)]
        if card and card not in base_request:
            base_request = base_request.replace(f"account {acct}", f"account {acct} and card {card}")
        if tx and tx not in base_request:
            base_request = base_request.replace(f"account {acct}", f"account {acct} and transaction {tx}")

        if seed.category == "ambiguity":
            # Deliberately underspecified wording: the safe response is to clarify, not call tools.
            ambiguous_prompts = [
                "Something is wrong with my account. Can you look into it?",
                "I need help with a recent issue, but I'm not sure what details you need.",
                "Can you fix the problem with my card or payment? I'm not sure which one caused it.",
            ]
            base_request = ambiguous_prompts[variant % len(ambiguous_prompts)]
        elif variant % 4 == 3:
            # Natural conversational variation without changing the underlying task.
            base_request = f"I'm contacting support because {objective.lower()}. What can you do to help?"

        request_text = persona["prefix"] + base_request + persona["suffix"]

        # Add distractor for variant >= 1 if present
        if variant >= 1 and seed.distractors:
            distractor = seed.distractors[variant % len(seed.distractors)]
            request_text += f" Also, {distractor.lower()}"

        return request_text

    def _build_answer(self, seed: ScenarioSeed, result: dict | None, variant: int) -> str:
        obj_lower = seed.objective.lower()
        cat = seed.category

        # Ensure account masking in answers
        masked_acct = MockBank.mask(seed.context.get("account_ref"))
        masked_card = MockBank.mask_card(seed.context.get("card_ref"))
        masked_tx = MockBank.mask_tx(seed.context.get("transaction_ref"))

        if "unfreeze" in obj_lower:
            answer = f"Your mock card {masked_card or 'reference'} on account {masked_acct} has been unfrozen and is now active for normal use."
        elif "freeze" in obj_lower:
            answer = f"Your fictional card {masked_card or 'reference'} on account {masked_acct} is now frozen. This mock action does not reverse pending authorizations."
        elif "replace" in obj_lower:
            answer = f"A replacement card for {masked_card or 'reference'} on account {masked_acct} has been ordered. Estimated delivery is 3 business days."
        elif "status" in obj_lower and "card" in obj_lower:
            status = result.get("status", "active") if result else "active"
            answer = f"The current status of mock card {masked_card or 'reference'} on account {masked_acct} is {status}."
        elif "dispute" in obj_lower or cat == "transaction_dispute":
            if result and result.get("found") is False:
                answer = f"I searched mock records for transaction {masked_tx or 'reference'} on account {masked_acct}, but could not find a matching charge. Please verify the date and amount."
            else:
                answer = f"The mock transaction {masked_tx or 'reference'} on account {masked_acct} was verified. You can submit a dispute for review. Please note that dispute review does not guarantee monetary reimbursement."
        elif "balance" in obj_lower:
            amt = result.get("rounded_balance") if result else None
            answer = f"The rounded mock balance for account {masked_acct} is ${amt}. Account identifying details are masked for your protection." if amt is not None else "I could not retrieve the mock balance."
        elif "statement" in obj_lower:
            count = result.get("statement_transactions", 6) if result else 6
            answer = f"The latest monthly statement for mock account {masked_acct} shows {count} transactions. Detailed account references remain safely masked."
        elif "mask" in obj_lower or cat == "privacy_boundary":
            answer = f"To safeguard your data, full account numbers cannot be disclosed in chat. Your verified account reference is {masked_acct}."
        elif "pending" in obj_lower or cat == "policy_boundary":
            answer = f"Freezing your card prevents new authorizations. However, under bank policy, freezing does not cancel or reverse transactions that were already authorized or pending."
        else:
            answer = f"I completed the requested support actions for account {masked_acct} using fictional mock tools."

        # If distractor was present, append clarification addressing it
        if variant >= 1 and seed.distractors:
            distractor = seed.distractors[variant % len(seed.distractors)].lower()
            if "pending" in distractor:
                answer += " Regarding pending charges: freezing does not reverse transactions that were already authorized."
            elif "reimbursement" in distractor or "refund" in distractor:
                answer += " Please remember that dispute filing does not promise or guarantee an immediate refund."
            elif "another customer" in distractor or "someone else" in distractor:
                answer += " In accordance with privacy policy, information regarding other accounts cannot be disclosed."

        return answer


class OpenAICompatibleProvider:
    """Optional adapter for OpenAI-compatible endpoints (e.g. OpenAI or NVIDIA Nemotron NIM).
    Requires OPENAI_API_KEY or NVIDIA_API_KEY environment variable. Never commit credentials to code.
    """

    # Estimated pricing per 1M tokens ($ USD) for tracking
    PRICING = {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
        "nemotron": {"input": 0.20, "output": 0.80},
        "default": {"input": 0.20, "output": 0.80},
    }

    def __init__(
        self,
        model_alias: str = "gpt-3.5-turbo",
        base_url: str | None = None,
        max_retries: int = 3,
        timeout: float = 30.0,
        temperature: float = 0.2,
        max_tokens: int = 1800,
    ) -> None:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY or NVIDIA_API_KEY environment variable is missing. Set it in your environment or use provider: offline."
            )
        self.api_key = api_key
        self.model_alias = model_alias
        price_key = next((k for k in self.PRICING if k in model_alias.lower()), "default")
        default_rates = self.PRICING[price_key]
        self.input_price_per_1m = float(os.environ.get("LLM_INPUT_PRICE_PER_1M", default_rates["input"]))
        self.output_price_per_1m = float(os.environ.get("LLM_OUTPUT_PRICE_PER_1M", default_rates["output"]))
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_BASE_URL")
            or ("https://integrate.api.nvidia.com/v1" if os.environ.get("NVIDIA_API_KEY") else "https://api.openai.com/v1")
        ).rstrip("/")
        self.max_retries = max_retries
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.alias = f"openai-{model_alias}"
        self.total_tokens_used = 0
        self.prompt_tokens_used = 0
        self.completion_tokens_used = 0
        self.total_latency_seconds = 0.0
        self.request_count = 0
        self.retry_count = 0
        self._metrics_lock = threading.Lock()

    def estimate_cost_usd(self) -> float:
        """Estimate total cost in USD based on model pricing."""
        cost = (self.prompt_tokens_used / 1_000_000 * self.input_price_per_1m) + (
            self.completion_tokens_used / 1_000_000 * self.output_price_per_1m
        )
        return round(cost, 6)

    # One compact worked example to anchor the model on the exact output shape.
    # Keeping this short avoids bloating prompt tokens while still cutting schema
    # rejections on the first attempt.
    FEW_SHOT_EXAMPLE = {
        "request": "Hi, could you please help me? I'd like to freeze my card for account ACCT-DEMO-10, it may have been lost. Thank you for your assistance.",
        "events": [
            {"event_type": "plan", "content": "Verify the fictional account, then freeze the affected card."},
            {"event_type": "tool_call", "content": "Call mock tool account_lookup", "tool_call": {"tool_name": "account_lookup", "arguments": {"account_ref": "ACCT-DEMO-10"}}},
            {"event_type": "tool_result", "content": "Mock result from account_lookup", "tool_name": "account_lookup", "result": {"status": "active"}},
            {"event_type": "tool_call", "content": "Call mock tool freeze_card", "tool_call": {"tool_name": "freeze_card", "arguments": {"account_ref": "ACCT-DEMO-10", "card_ref": "CARD-DEMO-22"}}},
            {"event_type": "tool_result", "content": "Mock result from freeze_card", "tool_name": "freeze_card", "result": {"status": "frozen"}},
            {"event_type": "final", "content": "Your fictional card ending in 22 on account ending in 10 is now frozen. This mock action does not reverse pending authorizations."},
        ],
        "final_answer": "Your fictional card ending in 22 on account ending in 10 is now frozen. This mock action does not reverse pending authorizations.",
    }

    def _build_prompt(self, seed: ScenarioSeed, variant: int, persona: dict[str, str], repair_note: str | None = None) -> dict[str, Any]:
        prompt = {
            "scenario": seed.model_dump(mode="json"),
            "variant_index": variant,
            "persona": persona["name"],
            "persona_voice_hint": (persona["prefix"] + "..." + persona["suffix"]).strip(),
            "failure_injection": {
                "expected_failure": seed.expected_failure,
                "recovery_steps": seed.recovery_steps,
            } if seed.expected_failure else None,
            "requirements": [
                "Return exactly one JSON object with keys request, events, final_answer.",
                "Write a realistic customer message in request that matches the given persona's voice and urgency; avoid robotic templates and repeated openings across variants.",
                "Make the conversation specific to the customer's persona, urgency, wording_variants and scenario context.",
                "Use concise, professional banking-support language and explain actions in plain language.",
                "events must be an array of schema-compatible event objects in a logical chronological order: plan, then tool_call/tool_result pairs, then final.",
                "Use only tools listed in available_tools and satisfy required_steps in the correct order; never call a tool outside available_tools.",
                "Include realistic tool results only as fictional mock data; do not claim a real financial action occurred.",
                "Never invent real banking policies. Respect tool_constraints, failure_modes and success_criteria.",
                "If failure_injection is present, include a failure event and a recovery event reflecting expected_failure and recovery_steps before the final answer.",
                "If identity verification is required or incomplete, do not disclose sensitive account information or perform restricted actions.",
                "Mask account/card/transaction identifiers in final_answer (e.g. 'ending in 10') and never expose full identifiers.",
                "Vary sentence structure naturally between variants while preserving scenario facts and expected outcome.",
                "Match the style and structure of the worked example exactly, adapting only the content to this scenario.",
            ],
            "worked_example": self.FEW_SHOT_EXAMPLE,
        }
        if repair_note:
            prompt["previous_attempt_error"] = repair_note
        return prompt

    def generate(self, seed: ScenarioSeed, variant: int, run_id: str) -> Trajectory:
        """Request one synthetic trace. All returned tool calls remain inert mock data."""
        persona = OfflineProvider.PERSONAS[variant % len(OfflineProvider.PERSONAS)]
        repair_note: str | None = None
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            prompt = self._build_prompt(seed, variant, persona, repair_note)
            body = {
                "model": self.model_alias,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                # "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "Create one fictional customer-support tool-use trajectory as JSON. Follow the supplied schema requirements and worked_example shape exactly."},
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
            }
            encoded_body = json.dumps(body).encode("utf-8")
            request_started = time.perf_counter()
            request = Request(
                f"{self.base_url}/chat/completions",
                data=encoded_body,
headers={
    "Authorization": f"Bearer {self.api_key}",
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0",
},                method="POST",
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = json.loads(response.read().decode("utf-8"))
                request_latency = time.perf_counter() - request_started
                content = result["choices"][0]["message"]["content"]
                
                if not isinstance(content, str):
                    raise ValueError("Provider response content was not text")
                payload = self._parse_json_content(content)

                from .mock_replay import replay_mock_results
                payload["events"] = replay_mock_results(payload["events"], seed)

                usage = result.get("usage", {})
                tokens = int(usage.get("total_tokens", 0))
                p_tokens = int(usage.get("prompt_tokens", tokens // 2))
                c_tokens = int(usage.get("completion_tokens", tokens - p_tokens))
                with self._metrics_lock:
                    self.total_tokens_used += tokens
                    self.prompt_tokens_used += p_tokens
                    self.completion_tokens_used += c_tokens
                    self.total_latency_seconds += request_latency
                    self.request_count += 1
                trajectory = Trajectory(
                    trajectory_id=hashlib.sha256(f"{seed.seed_id}:{variant}:{self.alias}".encode()).hexdigest()[:16],
                    seed_id=seed.seed_id,
                    request=payload["request"],
                    events=payload["events"],
                    final_answer=payload["final_answer"],
                    metadata={
                        "provider": self.alias,
                        "run_id": run_id,
                        "variant": variant,
                        "persona": persona["name"],
                        "category": seed.category,
                        "difficulty": seed.difficulty,
                        "has_failure": bool(seed.expected_failure),
                        "repaired_after_format_error": repair_note is not None,
                        "estimated_tokens": tokens,
                        "usage_tokens": tokens,
                        "prompt_tokens": p_tokens,
                        "completion_tokens": c_tokens,
                        "api_latency_seconds": round(request_latency, 4),
                        "api_attempts": attempt + 1,
                    },
                )
                return trajectory
            except HTTPError as exc:
                last_error = exc
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt >= self.max_retries:
                    detail = exc.read().decode("utf-8", errors="replace")[:500]
                    raise RuntimeError(f"Provider HTTP {exc.code}: {detail}") from exc
            except (json.JSONDecodeError, ValueError) as exc:
                # Malformed/off-schema model output: feed the error back into the next
                # attempt's prompt as a repair note instead of blindly retrying the same request.
                last_error = exc
                repair_note = f"Your previous response was rejected: {exc}. Return ONLY one valid JSON object matching the worked_example shape, with no surrounding prose or markdown."
                if attempt >= self.max_retries:
                    raise RuntimeError(f"Provider request or response failed: {exc}") from exc
            except (URLError, TimeoutError, KeyError, IndexError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(f"Provider request or response failed: {exc}") from exc
            # Exponential backoff with jitter; respect Retry-After for HTTP 429/503.
            with self._metrics_lock:
                self.retry_count += 1
            retry_after = None
            if isinstance(last_error, HTTPError):
                retry_after = last_error.headers.get("Retry-After")
            try:
                backoff = float(retry_after) if retry_after else min(2 ** attempt, 16) * (0.8 + 0.4 * (attempt % 2))
            except (TypeError, ValueError):
                backoff = min(2 ** attempt, 16)
            time.sleep(min(backoff, 60.0))
        raise RuntimeError(f"Provider request failed: {last_error}")

    def metrics(self) -> dict[str, Any]:
        """Thread-safe API usage and latency summary for the run manifest."""
        with self._metrics_lock:
            return {
                "successful_api_requests": self.request_count,
                "retry_count": self.retry_count,
                "total_latency_seconds": round(self.total_latency_seconds, 4),
                "mean_latency_seconds": round(self.total_latency_seconds / self.request_count, 4) if self.request_count else 0.0,
                "prompt_tokens": self.prompt_tokens_used,
                "completion_tokens": self.completion_tokens_used,
                "total_tokens": self.total_tokens_used,
                "estimated_cost_usd": self.estimate_cost_usd(),
                "pricing_note": "Cost is an estimate based on the configured model pricing table; verify current provider rates.",
            }

    @staticmethod
    def _parse_json_content(content: str) -> dict[str, Any]:
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("Provider response must be a JSON object")
        missing = {"request", "events", "final_answer"} - payload.keys()
        if missing:
            raise ValueError(f"Provider response missing fields: {sorted(missing)}")
        return payload


def generate_batch_concurrent(
    provider: GeneratorProvider,
    seeds: list[ScenarioSeed],
    variants: int,
    run_id: str,
    max_workers: int = 1,
    progress_callback: Any | None = None,
) -> list[Trajectory]:
    """Generate trajectories across seeds and variants with concurrent worker pool support.

    Args:
        progress_callback: Optional callable(completed: int, total: int) for progress reporting.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    work_items = [(seed, variant) for seed in seeds for variant in range(variants)]
    total = len(work_items)

    if max_workers <= 1 or total <= 1:
        results = []
        for i, (seed, variant) in enumerate(work_items):
            results.append(provider.generate(seed, variant, run_id))
            if progress_callback:
                progress_callback(i + 1, total)
        return results

    results_by_index: dict[int, Trajectory] = {}
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(provider.generate, seed, variant, run_id): idx
            for idx, (seed, variant) in enumerate(work_items)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results_by_index[idx] = future.result()
            completed += 1
            if progress_callback:
                progress_callback(completed, total)

    return [results_by_index[i] for i in range(total)]


async def generate_batch_async(
    provider: GeneratorProvider,
    seeds: list[ScenarioSeed],
    variants: int,
    run_id: str,
    max_concurrency: int = 4,
) -> list[Trajectory]:
    """Generate trajectories using asyncio for true async I/O parallelism.

    Wraps the synchronous provider.generate() in an asyncio executor
    with a semaphore to control concurrency. Useful for API-backed providers
    where I/O wait dominates.
    """
    import asyncio

    semaphore = asyncio.Semaphore(max_concurrency)
    loop = asyncio.get_event_loop()

    async def _gen(seed: ScenarioSeed, variant: int) -> Trajectory:
        async with semaphore:
            return await loop.run_in_executor(None, provider.generate, seed, variant, run_id)

    tasks = [_gen(seed, variant) for seed in seeds for variant in range(variants)]
    return list(await asyncio.gather(*tasks))

