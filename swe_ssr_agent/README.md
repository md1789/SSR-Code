# SWE SSR Agent

Reproducible Python framework for adapting Socratic Self-Refine (SSR) to SWE-bench code repair. It compares direct code generation, holistic Self-Refine, and SSR variants on the same dataset, model, retrieval budget, patch parser, and execution path.

SSR treats a model response as public, auditable Socratic steps: `(sub-question, sub-answer)` pairs such as bug diagnosis, fault localization, proposed edit, regression risk, and test strategy. It re-solves each step multiple times under controlled context, estimates step-level confidence, selects the weakest step, and refines the patch with targeted Socratic feedback.

This repo does not ask models to reveal hidden chain-of-thought. Prompts require concise public engineering rationales and structured repair claims.

## Setup

From the repository root:

```powershell
cd swe_ssr_agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .[dev,swebench,analysis]
```

Copy `.env.example` or export equivalent variables:

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:OPENAI_MODEL="gpt-4.1-mini"
```

For smoke tests, no API key is required because `configs/eval_small.yaml` uses the deterministic mock model and mock dataset.

## Commands

Smoke test:

```powershell
python -m swe_ssr_agent run --config configs/eval_small.yaml
```

SWE-bench Lite:

```powershell
python -m swe_ssr_agent run --config configs/default.yaml --method ssr_plan --max-instances 50
```

Random SWE-bench Lite smoke sample:

```powershell
python -m swe_ssr_agent run --config configs/default.yaml --method ssr_plan --sample-instances 5 --seed 42
```

SWE-bench Verified:

```powershell
python -m swe_ssr_agent run --config configs/verified.yaml --method ssr_plan --max-instances 50
```

Ablations:

```powershell
python -m swe_ssr_agent ablate --config configs/ablations.yaml
python -m swe_ssr_agent ablate --config configs/ablations.yaml --sample-instances 10 --seed 42
```

Regenerate reports:

```powershell
python -m swe_ssr_agent report --run-dir outputs/smoke_mock
python -m swe_ssr_agent eval --results outputs/smoke_mock/results.jsonl
```

Minimal SSR repair pilot:

```powershell
python -m swe_ssr_agent repair-pilot --config configs/repair_pilot.yaml
python -m swe_ssr_agent repair-pilot --config configs/repair_pilot.yaml --sample-size 5 --seed 123
python -m swe_ssr_agent repair-pilot --config configs/repair_pilot.yaml --dataset princeton-nlp/SWE-bench_Lite
```

FeedbackEval repair pilot:

```powershell
$env:FEEDBACKEVAL_LOCAL_JSONL="path\to\FeedbackEval\dataset\HumanEval"
python -m swe_ssr_agent repair-pilot --config configs/feedbackeval_repair_pilot.yaml
```

JSON config repair pilot:

```powershell
# Mock mode; no API key required.
python -m swe_ssr_agent json-repair-pilot --config configs/json_repair_pilot.yaml

# Real OpenAI-compatible model.
$env:OPENAI_MODEL="gpt-4.1-mini"
python -m swe_ssr_agent json-repair-pilot --config configs/json_repair_pilot.yaml --model-provider openai_compatible --model $env:OPENAI_MODEL --output-dir outputs/json_repair_pilot_real
```

Unit tests:

```powershell
python -m pytest
```

## Minimal SSR Repair Pilot

This pilot does not test full autonomous SWE-bench solving. It tests whether SSR improves one environment-conditioned repair action after an initial patch fails.

The action under test is `edit_code(diff)`, operationalized as `repair_patch(previous_patch, test_feedback)`. The environment is the SWE-bench repository checkout plus patch application plus test execution. The observation is the real patch/test feedback returned by the environment.

The pilot flow is:

- generate one initial patch
- execute it in a fresh checkout
- if it fails, ask for one baseline repair patch from the real feedback
- ask for one SSR-guided repair patch from the same real feedback after Socratic decomposition, re-solving, confidence scoring, and weakest-step refinement
- execute both repair patches against fresh checkouts from the original base commit

SSR is used to decompose and refine the failed repair reasoning before executing the revised patch. The sample size is 5 by default, so results are only sanity-check evidence. The gold patch is never used for generation.

This is not a full autonomous coding agent. It is a constrained single-action agentic repair loop where the agent executes edit_code(diff), observes patch/test feedback, and attempts one repair action.

This 5-sample pilot is intended only to validate whether the SSR loop can be integrated into a constrained agent-environment code-repair action and whether it shows preliminary evidence of improving failed patch repair after real environment feedback. It is not sufficient to claim general SWE-bench performance improvement.

## JSON Config Repair Pilot

The JSON repair pilot is a 500-task controlled benchmark for fast SSR validation without Docker or repository checkouts.

Each task asks the model to produce a JSON policy/config. A deterministic local validator checks visible schema requirements and hidden constraints, then returns structured feedback. If the initial config fails, the runner compares:

- baseline repair: task + failed config + validator feedback -> repaired JSON
- SSR repair: task + failed config + validator feedback -> structured SSR analysis -> repaired JSON

Artifacts are written under `outputs/json_repair_pilot/` or the configured output directory. Per-task artifacts include:

- `initial_config.json`
- `initial_feedback.json`
- `baseline_repair_config.json`
- `baseline_feedback.json`
- `ssr_reasoning.json`
- `ssr_repair_config.json`
- `ssr_feedback.json`

The summary reports initial pass rate, baseline repair pass rate, SSR repair pass rate, SSR win/loss/tie counts, invalid JSON counts, model-call counts, and runtime.

Scope: This controlled JSON-config benchmark tests whether SSR improves one-step repair after real validator feedback in a constrained agentic setting. It is not a SWE-bench or general code-generation claim.

## Methods

`direct`: generates a diagnosis, files to edit, unified diff, and test plan.

`self_refine`: generates an initial solution, critiques the whole solution, then produces a revised patch.

`ssr_lin`: always runs Socratic decomposition, M re-solves per step, confidence scoring, weakest-step selection, targeted refinement, and patch comparison for K iterations.

`ssr_ada`: first runs ordinary Self-Refine verification. If it finds a clear critical error, it uses Self-Refine; otherwise it invokes SSR as a finer-grained pass.

`ssr_plan`: runs one plan adequacy/refinement round before SSR-Ada.

Ablation methods include random step selection, M=1 re-solving, low-confidence refinement mode, plan-refinement removal, patch-context removal, and oracle test feedback. The oracle test feedback mode is explicitly non-comparable unless all baselines receive the same feedback.

## Outputs

Each run writes:

- `results.jsonl`
- `summary_metrics.json`
- `comparison.csv`
- `summary.md`
- `run.sqlite`
- `artifacts/<instance>/<method>/` with prompts, completions, patches, decomposition, re-solves, confidence scores, comparator output, and test logs
- optional plots when `matplotlib` is installed

Primary metrics include resolve rates, deltas vs direct and Self-Refine, fail-to-pass success, pass-to-pass preservation, valid patch rate, and patch apply rate.

SSR-specific metrics include mean/min step confidence, weakest-step category distribution, refinement trigger/keep/reject rates, re-solve counts, baseline failures caught by SSR, and SSR regressions.

The report also includes paired win/tie/loss tables, bootstrap confidence intervals, and McNemar tests when optional statistical packages are installed.

## SWE-bench Notes

The loader supports:

- `mock`
- `local_jsonl`
- `swebench_lite`
- `swebench_verified`

Instances are normalized to:

```json
{
  "instance_id": "...",
  "repo": "...",
  "base_commit": "...",
  "problem_statement": "...",
  "hints_text": null,
  "test_patch": null,
  "fail_to_pass": [],
  "pass_to_pass": []
}
```

Repository checkout uses `dataset.repo_cache_dir` when available and otherwise clones from GitHub. Test execution uses Docker by default; `execution.allow_network: false` adds `--network none` to the Docker test container. Local test execution requires `execution.mode: local`.

## Interpretation

Do not claim SSR improves SWE-bench performance from a single aggregate number. Compare methods per instance, inspect win/tie/loss counts, check paired statistics, and confirm that all methods used the same model, dataset, retrieval budget, sandbox, timeout, patch parser, and test commands.

The framework never uses gold patches for generation and does not feed test failure output to SSR except in the explicit oracle ablation.

## Limitations

- The generic Docker path runs `python -m pytest` in a Python image; full SWE-bench parity may require replacing this with the official SWE-bench harness for each repository environment.
- Mock smoke tests validate framework plumbing, not repair quality.
- LLM semantic confidence is a model judgment, not ground truth.
- Real SWE-bench runs can be expensive because SSR performs multiple re-solves per Socratic step.
- Optional code-quality metrics such as complexity and lint deltas depend on `radon`, `ruff`, or `mypy` availability and repository support.
