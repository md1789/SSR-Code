# FeedbackEval Integration for Repair Pilot

This document describes the integration of [FeedbackEval](https://github.com/SYSUSELab/FeedbackEval) datasets with the SSR repair pilot.

## Overview

FeedbackEval provides a benchmark for evaluating LLMs' ability to interpret and utilize feedback in code repair. It includes three main datasets:

- **HumanEval**: 164 programming problems (simplest, no Docker required)
- **CoderEval**: ~500 programming problems (moderate complexity, Docker required)
- **SWE-Bench-verified**: Real repository bugs (complex, Docker required)

The FeedbackEval integration enables testing whether SSR improves repair performance when using comprehensive test feedback as environment observations.

## Setup

### 1. Prepare FeedbackEval Data

Download or generate FeedbackEval data in JSONL format. Each line should contain:

```json
{
  "task_id": "HumanEval/0",
  "prompt": "Write a function that computes X",
  "entry_point": "solution",
  "buggy_code": "def solution(...):\n    # buggy implementation",
  "test_code": "def test_solution():\n    # test cases",
  "canonical_solution": "def solution(...):\n    # correct implementation",
  "description": "Optional description"
}
```

### 2. Configuration

Create a repair pilot config file (e.g., `configs/feedbackeval_repair_pilot.yaml`):

```yaml
dataset:
  source: feedbackeval_humaneval
  local_jsonl: path/to/feedbackeval_data.jsonl  # REQUIRED
  sample_size: 5
  repo_filter: null  # FeedbackEval doesn't use repo filtering

repair:
  target_repair_needed: true  # Sample only instances that need repair
  file_replacement_fallback: true

# Rest of config same as other repair pilots
```

### 3. Run Repair Pilot

```bash
python -m swe_ssr_agent repair-pilot --config configs/feedbackeval_repair_pilot.yaml
```

## Data Format Details

### Input (Buggy Code)

Each FeedbackEval instance expects:
- `buggy_code`: The initial buggy Python implementation
- `test_code`: Test functions that verify correctness
- `entry_point`: Name of the main function to fix (default: "solution")

### Test Execution

The runner:
1. Creates a temporary checkout directory with `solution.py` (buggy code)
2. Creates `test_solution.py` with the test code
3. Applies patches to `solution.py`
4. Runs tests with: `pytest -xvs test_solution.py::test_solution`
5. Parses pytest output for pass/fail status

### Context Building

When building repair context for FeedbackEval instances, the system uses:
- `prompt`: Problem statement
- `buggy_code`: Source file content
- `test_code`: Test file content
- All additional fields in `instance.extra[raw_data]`

## Supported Sources

### `feedbackeval_humaneval`

Simple Python programming problems. No external dependencies typical.

```bash
# Example config
dataset:
  source: feedbackeval_humaneval
  local_jsonl: data/humaneval.jsonl
```

### `feedbackeval_codereval`

More complex programming problems with various language features.

```bash
# Example config
dataset:
  source: feedbackeval_codereval
  local_jsonl: data/codereval.jsonl
```

**Note**: CoderEval requires Docker setup. Ensure `environment.docker_required: true` if needed.

## Repair Workflow

For each FeedbackEval instance:

1. **Initial Patch** (LLM generates fix based on problem + buggy code)
2. **Environment Feedback** (Test output from TestRunner)
3. **Baseline Repair** (LLM repairs using only feedback)
4. **SSR Repair** (LLM repairs using Socratic reasoning over feedback)

This flow directly tests: "Does SSR help agents interpret test feedback better than naive retries?"

## Comparison with Other Datasets

| Feature | QuixBugs | FeedbackEval(HumanEval) | SWE-Bench |
|---------|----------|------------------------|-----------|
| **Complexity** | Low (10-30 lines) | Low-Medium (50-200 lines) | High (repo-scale) |
| **Setup** | None | Minimal (pytest) | High (Docker, dependencies) |
| **Test Feedback** | Unit tests | Comprehensive | Integration tests |
| **Repair Domain** | Algorithm bugs | General programming | Real-world bugs |
| **Speed** | Very fast | Fast | Slow (minutes/instance) |
| **For SSR Validation** | ✓ Good | ✓✓ Excellent | ✓✓✓ Most realistic |

## Example Workflow

### Step 1: Create sample dataset

```python
import json

data = [
    {
        "task_id": "test/0",
        "prompt": "Write a function that returns the sum of two numbers",
        "entry_point": "add",
        "buggy_code": "def add(a, b):\n    return a - b",
        "test_code": "def test_add():\n    assert add(2, 3) == 5\n    assert add(0, 0) == 0",
        "canonical_solution": "def add(a, b):\n    return a + b"
    }
]

with open("test_feedbackeval.jsonl", "w") as f:
    for item in data:
        f.write(json.dumps(item) + "\n")
```

### Step 2: Create config

```yaml
dataset:
  source: feedbackeval_humaneval
  local_jsonl: test_feedbackeval.jsonl
  sample_size: 1

repair:
  target_repair_needed: true
```

### Step 3: Run pilot

```bash
python -m swe_ssr_agent repair-pilot --config my_config.yaml
```

## Troubleshooting

### "dataset.path is required for feedbackeval sources"

Ensure your config includes the `local_jsonl` path:
```yaml
dataset:
  local_jsonl: /path/to/data.jsonl
```

### "Test code execution failed"

Check that:
1. Pytest is installed: `pip install pytest`
2. Test functions are named `test_*` or `def test_*()`
3. Assertion statements use correct syntax

### "Insufficient repair-needed instances"

If most instances pass on first try:
- Increase `environment.max_preflight_candidates` to 50-100
- Verify the buggy code is actually buggy (tests should fail initially)
- Reduce `dataset.sample_size` if testing with limited pool

## Key Implementation Files

- `src/swe_ssr_agent/feedbackeval_runner.py`: FeedbackEvalRunner execution engine
- `src/swe_ssr_agent/dataset.py`: FeedbackEval loader (_load_feedbackeval)
- `src/swe_ssr_agent/repair_pilot.py`: Integration with repair pilot
- `configs/feedbackeval_repair_pilot.yaml`: Example configuration

## Future Extensions

Potential enhancements:

1. **Multi-round repair**: Loop with enhanced feedback over multiple rounds
2. **Feedback types**: Support different feedback variations (minimal, expert, etc)
3. **Other datasets**: CoderEval, Project CodeNet with Docker support
4. **Metrics**: Add specialized metrics for programming task evaluation
5. **Result analysis**: Breakdown by problem category/difficulty

## References

- [FeedbackEval GitHub](https://github.com/SYSUSELab/FeedbackEval)
- [FeedbackEval Paper](https://arxiv.org/abs/2401.15983)
- [HumanEval Dataset](https://huggingface.co/datasets/openai_humaneval)
