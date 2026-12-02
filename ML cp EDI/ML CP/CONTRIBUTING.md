# Contributing

Thanks for helping improve the synthetic banking-support pipeline. Keep changes small enough to review and preserve the project’s research and safety boundaries.

## Before changing code

1. Read the relevant section of `README.md` and `docs/walkthrough.md`.
2. Keep account, card, customer, and transaction data fictional. Do not connect mock tools to financial services.
3. Keep held-out prompts and expected labels out of generation, retrieval examples, and tuning.
4. Add or update tests when behavior changes. Prefer deterministic tests that do not need API credentials or network access.

## Local checks

```powershell
python -m compileall -q src tests
python -m unittest discover -s tests -p "test_*.py" -v
```

If the default Windows temp directory is unavailable, set `TEMP` and `TMP` to a writable project-local folder as shown in the README.

## Data and reports

- Add seed records to `seeds/seeds.jsonl` with a stable, unique `seed_id`, clear objective, allowed tools, constraints, and success criteria.
- Add benchmark tasks only when they are independently authored and their expected labels remain separate from predictor inputs.
- Do not commit generated run folders, API keys, `.env` files, or real customer data.
- When metrics change, regenerate the report and state the method, sample size, and limitations. Retrieval results must not be described as model-training results.

## Review checklist

- The README and relevant docs describe the new behavior accurately.
- The full offline test suite passes.
- No credentials, private customer data, generated bulk output, or unrelated files are included.
- Any benchmark or score claim can be reproduced from the checked-in code and documented command.
