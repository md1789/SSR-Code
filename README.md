# SSR-Code

Research code for constrained Socratic Self-Refine (SSR) repair experiments.

The runnable Python package lives in [`swe_ssr_agent/`](swe_ssr_agent/). It includes:

- SSR, direct, and Self-Refine baselines for SWE-bench-style code repair.
- A minimal `repair-pilot` loop for one failed patch followed by baseline vs SSR-guided repair.
- A lightweight `json-repair-pilot` benchmark for one-step JSON config repair after deterministic validator feedback.
- Mock-mode smoke paths that run without API keys.

## Quickstart

From a fresh clone:

```powershell
git clone https://github.com/md1789/SSR-Code.git
cd SSR-Code\swe_ssr_agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev,swebench,analysis]
```

Run the full unit test suite:

```powershell
python -m pytest
```

Run a no-API-key smoke test:

```powershell
python -m swe_ssr_agent run --config configs/eval_small.yaml
```

Run the mock JSON repair pilot:

```powershell
python -m swe_ssr_agent json-repair-pilot --config configs/json_repair_pilot.yaml
```

## Real Model Setup

Set OpenAI-compatible API variables in PowerShell:

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:OPENAI_MODEL="gpt-4.1-mini"
```

Then run the JSON repair pilot with a real model:

```powershell
python -m swe_ssr_agent json-repair-pilot --config configs/json_repair_pilot.yaml --model-provider openai_compatible --model $env:OPENAI_MODEL --output-dir outputs/json_repair_pilot_real
```

For the larger SWE-bench and repair-pilot commands, see [`swe_ssr_agent/README.md`](swe_ssr_agent/README.md).

## What Not To Commit

Generated outputs, local caches, virtual environments, temporary checkouts, and model-response caches are intentionally ignored. Recreate them by running the commands above.
