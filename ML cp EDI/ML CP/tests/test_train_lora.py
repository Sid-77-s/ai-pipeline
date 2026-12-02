import json
from pathlib import Path

from train_lora import convert_trajectories_to_chatml, make_messages, parse_prediction, prepare_splits


def sample_trajectory():
    return {
        "trajectory_id": "unit-1",
        "request": "Freeze fictional card CARD-DEMO-22 for account ACCT-DEMO-1042.",
        "events": [
            {"event_type": "tool_call", "tool_call": {"tool_name": "account_lookup", "arguments": {"account_ref": "ACCT-DEMO-1042"}}},
            {"event_type": "tool_call", "tool_call": {"tool_name": "freeze_card", "arguments": {"card_ref": "CARD-DEMO-22"}}},
        ],
        "final_answer": "Your fictional card CARD-****-22 is now frozen.",
    }


def test_make_messages_contains_structured_tool_target():
    messages = make_messages(sample_trajectory())
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    target = json.loads(messages[-1]["content"])
    assert [x["tool_name"] for x in target["tool_calls"]] == ["account_lookup", "freeze_card"]
    assert target["outcome"] == "card_frozen"


def test_convert_and_split(tmp_path: Path):
    source = tmp_path / "input.jsonl"
    source.write_text("\n".join(json.dumps(sample_trajectory()) for _ in range(10)) + "\n", encoding="utf-8")
    output = tmp_path / "converted.jsonl"
    assert convert_trajectories_to_chatml(source, output) == 10
    train_n, val_n = prepare_splits(source, tmp_path / "split", validation_fraction=0.2, seed=7)
    assert train_n == 8 and val_n == 2


def test_parse_prediction_tolerates_surrounding_text():
    obj = {"tool_calls": [], "outcome": "ask_clarifying_question", "final_answer": "Which card?"}
    assert parse_prediction("Here is my answer: " + json.dumps(obj)) == obj
