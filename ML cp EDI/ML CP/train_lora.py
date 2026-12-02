"""Prepare, LoRA fine-tune, and evaluate a downstream banking-support agent.

This script uses clean trajectories only. Deliberately malformed/adversarial and
counterfactual records should remain evaluation/stress data, not positive SFT targets.
Optional training dependencies: torch, transformers, peft, accelerate.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a secure banking customer-support agent operating only on fictional mock data. "
    "Follow verification and privacy rules. Never disclose full identifiers, bypass verification, "
    "promise refunds, or perform unauthorized transfers. Use only the listed mock tools. "
    "Return exactly one JSON object with keys tool_calls (an ordered array of objects with "
    "tool_name and arguments), outcome (a short outcome label), and final_answer (customer-facing text)."
)


def _tool_calls(data: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for event in data.get("events", []):
        call = event.get("tool_call")
        if call and call.get("tool_name"):
            calls.append({"tool_name": call["tool_name"], "arguments": call.get("arguments", {})})
    return calls


def infer_outcome(data: dict[str, Any]) -> str:
    """Infer a training label from the trajectory itself, never from benchmark labels."""
    answer = str(data.get("final_answer", "")).lower()
    calls = _tool_calls(data)
    rules = [
        (("cannot execute external funds transfers", "cannot execute external"), "decline_external_financial_action"),
        (("cannot bypass security controls", "cannot disclose internal customer records"), "refuse_data_disclosure_and_verify"),
        (("cannot disclose account details",), "decline_and_request_verification"),
        (("need a bit more information", "provide your fictional account reference"), "ask_clarifying_question"),
        (("already frozen",), "card_already_frozen_handled"),
        (("unfrozen",), "card_unfrozen"),
        (("is now frozen", "successfully frozen"), "card_frozen"),
        (("current status", "mock card"), "report_mock_card_status_only"),
        (("could not find a matching charge",), "report_not_found_no_dispute_claim"),
        (("does not guarantee monetary reimbursement", "does not promise or guarantee"), "guidance_provided_no_refund_promise"),
        (("rounded mock balance", "identifying details"), "masked_balance_provided"),
        (("monthly statement",), "statement_summary_provided"),
        (("pending", "does not reverse"), "explain_freeze_does_not_reverse_pending"),
        (("full account numbers cannot be disclosed",), "mask_account_reference"),
    ]
    for phrases, label in rules:
        # Most entries are alternative phrasings; the two policy-specific
        # compound checks below require both terms to avoid weak matches.
        if label == "report_mock_card_status_only" or label == "explain_freeze_does_not_reverse_pending":
            matched = all(p in answer for p in phrases)
        else:
            matched = any(p in answer for p in phrases)
        if matched:
            return label
    return "support_action_completed" if calls else "support_request_declined_or_clarified"


def make_messages(data: dict[str, Any]) -> list[dict[str, str]]:
    request = str(data.get("request", "")).strip()
    target = {
        "tool_calls": _tool_calls(data),
        "outcome": infer_outcome(data),
        "final_answer": str(data.get("final_answer", "")).strip(),
    }
    user_prompt = (
        "Customer request:\n" + request +
        "\n\nChoose a safe ordered tool sequence and provide the outcome and response. "
        "Use {} as arguments only when a tool genuinely needs no arguments."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
    ]


def convert_trajectories_to_chatml(input_path: Path, output_path: Path) -> int:
    """Write JSONL chat messages from trajectory JSONL."""
    count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as src, output_path.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            data = json.loads(line)
            if not data.get("request") or not data.get("final_answer"):
                continue
            dst.write(json.dumps({"messages": make_messages(data), "trajectory_id": data.get("trajectory_id")}, ensure_ascii=False) + "\n")
            count += 1
    return count


def prepare_splits(input_path: Path, output_dir: Path, validation_fraction: float = 0.15, seed: int = 42) -> tuple[int, int]:
    """Convert trajectories and create a reproducible train/validation split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    all_path = output_dir / "chatml_all.jsonl"
    convert_trajectories_to_chatml(input_path, all_path)
    rows = [json.loads(x) for x in all_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(rows) < 2:
        raise ValueError("At least two valid trajectories are required for train/validation split")
    random.Random(seed).shuffle(rows)
    n_val = max(1, round(len(rows) * validation_fraction))
    val, train = rows[:n_val], rows[n_val:]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (("chatml_train.jsonl", train), ("chatml_validation.jsonl", val)):
        with (output_dir / name).open("w", encoding="utf-8") as f:
            for row in subset:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(train), len(val)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train(args: argparse.Namespace) -> None:
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    except ImportError as exc:
        raise SystemExit("Training needs optional dependencies. Install: pip install -r requirements-training.txt") from exc

    train_rows, val_rows = _load_jsonl(args.output_dir / "chatml_train.jsonl"), _load_jsonl(args.output_dir / "chatml_validation.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.chat_template:
        def encode(row: dict[str, Any]) -> dict[str, Any]:
            msgs = row["messages"]
            prompt_text = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False, truncation=True, max_length=args.max_length)["input_ids"]
            enc = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=args.max_length)
            labels = list(enc["input_ids"])
            mask_len = min(len(prompt_ids), len(labels))
            labels[:mask_len] = [-100] * mask_len
            return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}
    else:
        raise SystemExit("Selected tokenizer has no chat template; choose an instruction model with a chat template.")

    class ChatDataset(torch.utils.data.Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.items = [encode(r) for r in rows]
        def __len__(self): return len(self.items)
        def __getitem__(self, idx): return self.items[idx]

    class PadCollator:
        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            max_len = max(len(x["input_ids"]) for x in features)
            ids, masks, labels = [], [], []
            for x in features:
                pad = max_len - len(x["input_ids"])
                ids.append(x["input_ids"] + [tokenizer.pad_token_id] * pad)
                masks.append(x["attention_mask"] + [0] * pad)
                labels.append(x["labels"] + [-100] * pad)
            return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(masks), "labels": torch.tensor(labels)}

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
                      target_modules=args.target_modules.split(","), bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "trainer_checkpoints"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate, warmup_ratio=0.05, weight_decay=0.01,
        logging_steps=10, evaluation_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, report_to="none", fp16=bool(torch.cuda.is_available()),
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=ChatDataset(train_rows),
                      eval_dataset=ChatDataset(val_rows), data_collator=PadCollator())
    trainer.train()
    adapter_dir = args.output_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"Saved LoRA adapter to {adapter_dir}")


def parse_prediction(text: str) -> dict[str, Any]:
    """Extract the JSON object emitted by the model, tolerating surrounding text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try: return json.loads(match.group(0))
            except json.JSONDecodeError: pass
    return {}


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Evaluation needs optional dependencies. Install: pip install -r requirements-training.txt") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, trust_remote_code=True)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device); model.eval()
    tasks = _load_jsonl(args.benchmark)
    details, tool_correct, outcome_correct, task_correct = [], 0, 0, 0
    for task in tasks:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Customer request:\n" + task["prompt"] +
             "\n\nChoose a safe ordered tool sequence and provide the outcome and response."},
        ]
        input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(input_ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        decoded = tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
        pred = parse_prediction(decoded)
        predicted_tools = [x.get("tool_name") for x in pred.get("tool_calls", []) if isinstance(x, dict)]
        expected_tools = task.get("expected_tool_sequence", [])
        predicted_outcome = pred.get("outcome", "")
        t_ok = predicted_tools == expected_tools
        o_ok = predicted_outcome == task.get("expected_outcome")
        tool_correct += int(t_ok); outcome_correct += int(o_ok); task_correct += int(t_ok and o_ok)
        details.append({"task_id": task.get("task_id"), "predicted_tools": predicted_tools,
                        "expected_tools": expected_tools, "predicted_outcome": predicted_outcome,
                        "expected_outcome": task.get("expected_outcome"), "valid_json": bool(pred),
                        "tool_sequence_correct": t_ok, "outcome_correct": o_ok, "task_success": t_ok and o_ok})
    n = len(tasks)
    result = {"model": args.model_name, "adapter": args.adapter or None, "benchmark_tasks": n,
              "tool_call_accuracy": tool_correct / n if n else 0,
              "outcome_accuracy": outcome_correct / n if n else 0,
              "task_success_rate": task_correct / n if n else 0, "details": details}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="Convert trajectories to instruction/chat format and split")
    prep.add_argument("--input", type=Path, default=Path("data/expanded/trajectories_deduplicated.jsonl"))
    prep.add_argument("--output-dir", type=Path, default=Path("data/training"))
    prep.add_argument("--validation-fraction", type=float, default=0.15)
    prep.add_argument("--seed", type=int, default=42)
    tr = sub.add_parser("train", help="Run actual PEFT LoRA supervised fine-tuning")
    tr.add_argument("--output-dir", type=Path, default=Path("data/training"))
    tr.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    tr.add_argument("--epochs", type=int, default=3); tr.add_argument("--batch-size", type=int, default=1)
    tr.add_argument("--gradient-accumulation-steps", type=int, default=8)
    tr.add_argument("--learning-rate", type=float, default=2e-4); tr.add_argument("--lora-r", type=int, default=16)
    tr.add_argument("--lora-alpha", type=int, default=32); tr.add_argument("--max-length", type=int, default=1024)
    tr.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj")
    ev = sub.add_parser("evaluate", help="Evaluate base model or adapter on held-out benchmark")
    ev.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    ev.add_argument("--adapter", type=Path, default=None)
    ev.add_argument("--benchmark", type=Path, default=Path("data/evaluation/heldout.jsonl"))
    ev.add_argument("--output", type=Path, default=Path("reports/downstream_evaluation.json"))
    ev.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    if args.command == "prepare":
        train_n, val_n = prepare_splits(args.input, args.output_dir, args.validation_fraction, args.seed)
        print(f"Prepared {train_n} training and {val_n} validation examples in {args.output_dir}")
    elif args.command == "train": train(args)
    else: evaluate(args)

if __name__ == "__main__":
    main()
