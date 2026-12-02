# Live LLM generation experiment

## 1. Configure credentials

For OpenAI-compatible API access, set the API key in the terminal session. Do not paste keys into source files, YAML files, notebooks, screenshots, or Git.

PowerShell:

```powershell
$env:OPENAI_API_KEY = "YOUR_API_KEY"
```

For an NVIDIA NIM endpoint instead:

```powershell
$env:NVIDIA_API_KEY = "YOUR_NVIDIA_API_KEY"
```

## 2. Select the API provider

Copy `configs/models-api.example.yaml` over `configs/models.yaml` (or edit the existing file) and select a model available to your account. The sample uses `gpt-4o-mini`; model availability and API pricing can change.

For NVIDIA NIM, set `provider: nemotron`, choose the model ID required by your NIM endpoint, and optionally set `base_url` to the provider's OpenAI-compatible `/v1` base URL.

## 3. Run temperature experiments

Run the same seed file and same variant count at each temperature, changing only `temperature` in `configs/models.yaml`:

- 0.2: more conservative / consistent
- 0.5: moderate variation
- 0.8: more diverse wording, with a greater risk of invalid or inconsistent output

Example command (use the project's existing generate command shown by `python run.py --help`):

```powershell
python run.py generate --help
```

Keep each run's output directory and manifest. Do not overwrite previous runs. Compare acceptance rate, mean quality, duplicate rate, mean API latency, tokens, and estimated cost.

## 4. Retry and rate-limit behavior

The API adapter retries HTTP 429 and 5xx responses and transient transport/response failures. It uses exponential backoff with jitter and honors a numeric `Retry-After` header when supplied. `retries: 4` means up to five total attempts (the first request plus four retries).

A malformed or off-schema model response (bad JSON, missing keys) is treated differently from a transport failure: the parse/validation error is fed back into the *next* attempt's prompt as `previous_attempt_error`, so the retry is a genuine repair rather than an identical re-ask. Each generated trajectory's metadata records `repaired_after_format_error` so you can track how often this happens per model/temperature.

### Parity with the offline provider

The live adapter now mirrors the offline generator's persona system: each `(seed, variant)` pair is assigned the same persona (from the shared 12-persona list, selected by `variant % 12`) that the offline provider would use, and that persona's name and voice are passed to the model explicitly. This keeps persona-level comparisons between `provider: offline` and `provider: openai` runs meaningful, and metadata now records `persona` for API-generated trajectories as it already did for offline ones.

The prompt also now includes:
- A short worked example (`worked_example`) showing the exact `request`/`events`/`final_answer` shape, which reduces first-attempt schema rejections.
- An explicit `failure_injection` block (built from the seed's `expected_failure` and `recovery_steps`) whenever a seed expects a failure/recovery trajectory, since the model previously had no signal that it should simulate a transient failure or an already-frozen-card case before succeeding.

## 5. Metrics

Each successful trajectory records prompt tokens, completion tokens, total tokens, API latency, and attempts. The run manifest aggregates successful request count, retry count, total/mean latency, token usage, and estimated cost.

Cost is an estimate, not a billing statement. The adapter has fallback pricing values; set these environment variables to the current rates for the selected model (USD per 1 million tokens):

```powershell
$env:LLM_INPUT_PRICE_PER_1M = "YOUR_CURRENT_INPUT_RATE"
$env:LLM_OUTPUT_PRICE_PER_1M = "YOUR_CURRENT_OUTPUT_RATE"
```

Check the provider's current pricing before reporting cost in the project report. Some providers use different token accounting or pricing for cached tokens.

## 6. Safety and reproducibility

All banking tools remain mock/inert data. Use only fictional scenario seeds. Store the model ID, temperature, seed file, generation settings, manifest, and output dataset for every experiment. Never use real customer records.
