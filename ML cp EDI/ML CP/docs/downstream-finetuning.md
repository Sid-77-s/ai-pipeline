# Downstream agent fine-tuning and evaluation

This project now includes an executable supervised fine-tuning (SFT) workflow using
LoRA/PEFT. The previous nearest-example retrieval baseline remains available and is
not described as fine-tuning.

## Data policy

Use `data/expanded/trajectories_deduplicated.jsonl` as the default positive training
corpus. It contains clean, successful trajectories. Keep
`data/adversarial/tool_call_stress.jsonl` and
`data/expanded/counterfactuals.jsonl` out of positive SFT training: malformed or
counterfactual actions are useful as negative/robustness tests, but training them as
correct assistant behavior would teach unsafe or incorrect actions.

The script converts each trajectory into chat messages. The assistant target is a
structured JSON object containing ordered tool calls (including arguments), an
outcome label inferred from the trajectory's own final answer, and the final
customer-facing response. A reproducible 85/15 train/validation split is created.
The held-out benchmark in `data/evaluation/heldout.jsonl` is not used for training.

## 1. Prepare instruction-tuning data

From the project root:

```bash
python train_lora.py prepare \
  --input data/expanded/trajectories_deduplicated.jsonl \
  --output-dir data/training \
  --validation-fraction 0.15 \
  --seed 42
```

Expected outputs:

- `data/training/chatml_all.jsonl`
- `data/training/chatml_train.jsonl`
- `data/training/chatml_validation.jsonl`

Inspect several records before training. Confirm tool names/arguments are correct and
that fictional identifiers only are present.

## 2. Install optional training dependencies

Create/activate a virtual environment. Install a PyTorch build suitable for your
machine (CPU or CUDA) from the official PyTorch installation selector, then:

```bash
pip install -r requirements-training.txt
```

The default base model is `Qwen/Qwen2.5-1.5B-Instruct`. It is a relatively small
instruction model, but downloading it still requires internet access and several GB
of disk space. GPU training is recommended. CPU training may be very slow and may
require reducing `--max-length`, batch size, and model size.

## 3. Run LoRA fine-tuning

```bash
python train_lora.py train \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --output-dir data/training \
  --epochs 3 \
  --batch-size 1 \
  --gradient-accumulation-steps 8
```

The trained adapter and tokenizer are saved to `data/training/adapter/`. Training
checkpoints are saved under `data/training/trainer_checkpoints/`.

## 4. Evaluate base model and fine-tuned adapter

Run the base model first:

```bash
python train_lora.py evaluate \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --output reports/base_model_downstream.json
```

Then run the adapter on the exact same held-out tasks:

```bash
python train_lora.py evaluate \
  --model-name Qwen/Qwen2.5-1.5B-Instruct \
  --adapter data/training/adapter \
  --output reports/lora_model_downstream.json
```

Compare `task_success_rate`, `tool_call_accuracy`, and `outcome_accuracy`. The
benchmark labels are used only by the evaluator; they are not included in model
prompts. The task-success metric requires both exact tool-sequence and exact outcome
matches. Review per-task details, especially malformed JSON and safety cases.

## 5. Compare with the existing retrieval baseline

The original nearest-example results (6.5%, 41.9%, 58.1%, 58.1%) are retrieval/prompt
demonstration results, not model training results. Keep them in a separate column.
Add actual base-model and LoRA-adapter scores only after the commands above finish
successfully. Do not invent or estimate model results.

Suggested final comparison table:

| Variant | Tool-call accuracy | Outcome accuracy | Task success |
|---|---:|---:|---:|
| Existing zero-shot / base policy | measured by existing baseline | measured | measured |
| Manual-data retrieval | measured by existing baseline | measured | measured |
| Synthetic-data retrieval | measured by existing baseline | measured | measured |
| Pretrained instruction model | populate from base_model_downstream.json | | |
| LoRA fine-tuned model | populate from lora_model_downstream.json | | |

## Limitations

- This is text-generation SFT: the model predicts a structured tool plan and final
  answer. It does not execute real banking tools or connect to a bank.
- The 300-example corpus is modest; results may be noisy and overfit. Consider repeated
  seeds, more high-quality examples, and a larger independent benchmark.
- The training labels are derived heuristically from generated trajectories. Manually
  audit labels and tool arguments before claiming a performance improvement.
- The evaluation uses greedy decoding and exact-match tool sequences/outcome labels.
  Add semantic/manual review for responses, policy adherence, and argument correctness.
- A completed training run and actual evaluation outputs are required before claiming
  fine-tuning has been performed or has improved task success.
