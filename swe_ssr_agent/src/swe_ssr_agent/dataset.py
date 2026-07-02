from __future__ import annotations

import json
import os
import random
import re
import subprocess
from pathlib import Path
from typing import Iterable

from .config import DatasetConfig
from .ssr.schemas import SWEInstance

QUIXBUGS_REPO_URL = "https://github.com/jkoppel/QuixBugs.git"
QUIXBUGS_REPO = "jkoppel/QuixBugs"


def load_instances(
    config: DatasetConfig,
    *,
    max_instances: int | None = None,
    sample_instances: int | None = None,
    seed: int = 0,
) -> list[SWEInstance]:
    if config.source == "mock":
        instances = _mock_instances()
    elif config.source == "local_jsonl":
        if not config.path:
            raise ValueError("dataset.path is required for local_jsonl")
        instances = list(_load_jsonl(config.path))
    elif config.source == "quixbugs_python":
        instances = list(_load_quixbugs_python(config))
    elif config.source in {"swebench_lite", "swebench_verified"}:
        instances = list(_load_huggingface(config))
    elif config.source in {"feedbackeval_humaneval", "feedbackeval_codereval"}:
        instances = list(_load_feedbackeval(config))
    else:
        raise ValueError(f"Unsupported dataset source: {config.source}")
    if not config.include_hints:
        for instance in instances:
            instance.hints_text = None
    if sample_instances is not None:
        instances = select_instances(instances, sample_instances, seed=seed)
    return instances[:max_instances] if max_instances is not None else instances


def select_instances(instances: list[SWEInstance], n: int, *, seed: int) -> list[SWEInstance]:
    if n < 0:
        raise ValueError("sample_instances must be non-negative")
    if n == 0:
        return []
    rng = random.Random(seed)
    count = min(n, len(instances))
    indexes = rng.sample(range(len(instances)), count)
    return [instances[index] for index in indexes]


def _load_jsonl(path: str) -> Iterable[SWEInstance]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield SWEInstance.from_dict(json.loads(line), source="local_jsonl")


def _load_huggingface(config: DatasetConfig) -> Iterable[SWEInstance]:
    _ensure_hf_cache(config)
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the swebench extra to load SWE-bench datasets: pip install -e .[swebench]") from exc

    dataset_name = config.name
    if not dataset_name:
        dataset_name = "princeton-nlp/SWE-bench_Lite" if config.source == "swebench_lite" else "princeton-nlp/SWE-bench_Verified"
    ds = load_dataset(dataset_name, split=config.split, cache_dir=str(Path(os.environ["HF_HOME"]) / "datasets"))
    for row in ds:
        yield SWEInstance.from_dict(dict(row), source=config.source)


def _load_quixbugs_python(config: DatasetConfig) -> Iterable[SWEInstance]:
    root = _ensure_quixbugs_repo(config)
    program_dir = root / "python_programs"
    test_dir = root / "python_testcases"
    correct_dir = root / "correct_python_programs"
    base_commit = _git_rev_parse(root) or "quixbugs-local"

    for program_path in sorted(program_dir.glob("*.py")):
        program = program_path.stem
        if program == "node" or program.endswith("_test"):
            continue
        test_path = test_dir / f"test_{program}.py"
        correct_path = correct_dir / f"{program}.py"
        if not test_path.exists() or not correct_path.exists():
            continue
        target_file = f"python_programs/{program}.py"
        test_file = f"python_testcases/test_{program}.py"
        yield SWEInstance(
            instance_id=f"quixbugs-python-{program}",
            repo=QUIXBUGS_REPO,
            base_commit=base_commit,
            problem_statement=_quixbugs_problem_statement(program, target_file, test_file),
            hints_text=None,
            fail_to_pass=[test_file],
            pass_to_pass=[],
            source="quixbugs_python",
            extra={
                "program": program,
                "target_file": target_file,
                "test_file": test_file,
                "context_files": [target_file, test_file],
                "quixbugs_repo_path": str(root),
            },
        )


def _ensure_quixbugs_repo(config: DatasetConfig) -> Path:
    root = Path(config.path) if config.path else Path(config.repo_cache_dir) / "quixbugs"
    if (root / "python_programs").exists() and (root / "python_testcases").exists():
        return root
    if root.exists():
        raise RuntimeError(
            f"QuixBugs path exists but does not look like a QuixBugs checkout: {root}. "
            "Expected python_programs/ and python_testcases/."
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", QUIXBUGS_REPO_URL, str(root)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "Could not clone QuixBugs. Clone https://github.com/jkoppel/QuixBugs.git manually "
            f"to {root} or set dataset.path to an existing checkout."
        ) from exc
    return root


def _load_feedbackeval(config: DatasetConfig) -> Iterable[SWEInstance]:
    """Load instances from FeedbackEval dataset (HumanEval, CoderEval, etc).
    
    Expects a JSONL file where each line is:
    {
        "task_id": "HumanEval/0",
        "buggy_code": "def solution(...):\n    ...",
        "test_code": "def test_...():\n    ...",
        "entry_point": "solution",
        ...
    }
    """
    # Accept dataset.path (set by RepairPilot as dataset.local_jsonl) or an
    # environment variable fallback for convenience when running locally.
    env_path = os.environ.get("FEEDBACKEVAL_LOCAL_JSONL") or os.environ.get("FEEDBACKEVAL_PATH")
    if not config.path and not env_path:
        raise ValueError(
            "dataset.path is required for feedbackeval sources. "
            "Set `dataset.local_jsonl` in the repair-pilot config or set the "
            "environment variable `FEEDBACKEVAL_LOCAL_JSONL` to the JSONL file path."
        )

    data_path = Path(config.path) if config.path else Path(env_path)
    if not data_path.exists():
        raise ValueError(f"FeedbackEval data path not found: {data_path}")

    # If a directory is provided (e.g., a cloned FeedbackEval repo or dataset/HumanEval),
    # iterate over all .jsonl files inside it (non-recursive) in sorted order.
    jsonl_files = []
    if data_path.is_dir():
        jsonl_files = sorted(data_path.glob("*.jsonl"))
        if not jsonl_files:
            # try one level deeper, some repos place files under dataset/HumanEval/*.jsonl
            jsonl_files = sorted((data_path / "HumanEval").glob("*.jsonl")) if (data_path / "HumanEval").exists() else []
        if not jsonl_files:
            raise ValueError(f"No .jsonl files found in directory: {data_path}")
    else:
        jsonl_files = [data_path]

    for file_path in jsonl_files:
        with file_path.open("r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(f"Warning: skipping line {line_num} in {file_path}: {exc}", flush=True)
                    continue

                task_id = data.get("task_id") or data.get("_id") or f"feedbackeval-{file_path.stem}-{line_num}"
                buggy_code = _extract_feedbackeval_buggy_code(data)
                entry_point = _extract_feedbackeval_entry_point(data, buggy_code)
                test_code = _extract_feedbackeval_test_code(data, entry_point=entry_point)
                fail_to_pass = ["test_solution.py::test_solution"]

                instance = SWEInstance(
                    instance_id=f"{config.source}-{task_id}",
                    repo="feedbackeval",
                    base_commit="0",
                    problem_statement=data.get("prompt", f"Fix the buggy implementation of {entry_point}"),
                    hints_text=data.get("description"),
                    fail_to_pass=fail_to_pass,
                    pass_to_pass=[],
                    source=config.source,
                    extra={
                        "task_id": task_id,
                        "buggy_code": buggy_code,
                        "test_code": test_code,
                        "entry_point": entry_point,
                        "target_file": "solution.py",
                        "context_files": ["solution.py", "test_solution.py"],
                        "canonical_solution": data.get("canonical_solution"),
                        "raw_data": data,
                    },
                )
                yield instance


def _extract_feedbackeval_buggy_code(data: dict) -> str:
    buggy_code = data.get("buggy_code")
    if isinstance(buggy_code, str) and buggy_code.strip():
        return buggy_code

    false_results = data.get("false_results")
    if isinstance(false_results, list) and false_results:
        first = false_results[0]
        if isinstance(first, dict):
            candidate = first.get("generate_code") or first.get("buggy_code")
            if isinstance(candidate, str) and candidate.strip():
                return candidate
    return ""


def _extract_feedbackeval_fail_to_pass(test_code: str) -> list[str]:
    return ["test_solution.py::test_solution"]


def _extract_feedbackeval_test_code(data: dict, *, entry_point: str) -> str:
    test_code = data.get("test_code")
    if isinstance(test_code, str) and test_code.strip():
        return _normalize_feedbackeval_test_code(test_code, entry_point=entry_point)

    if isinstance(data.get("test"), str) and data["test"].strip():
        return _normalize_feedbackeval_test_code(data["test"], entry_point=entry_point)

    raw_data = data.get("raw_data")
    if isinstance(raw_data, dict) and isinstance(raw_data.get("test"), str):
        return _normalize_feedbackeval_test_code(raw_data["test"], entry_point=entry_point)

    return ""


def _extract_feedbackeval_entry_point(data: dict, buggy_code: str) -> str:
    for key in ("entry_point", "function_name", "name"):
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    match = re.search(r"(?m)^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", buggy_code)
    if match:
        return match.group(1)
    return "solution"


def _normalize_feedbackeval_test_code(test_code: str, *, entry_point: str) -> str:
    stripped = test_code.strip()
    if not stripped:
        return ""

    if re.search(r"(?m)^\s*def\s+test_[A-Za-z0-9_]*\s*\(", stripped):
        return _ensure_feedbackeval_solution_import(stripped, entry_point=entry_point)

    if not re.search(r"(?m)^\s*def\s+check\s*\(", stripped):
        return _ensure_feedbackeval_solution_import(stripped, entry_point=entry_point)

    body_lines = []
    top_level_check_call = re.compile(r"^\s*check\(\s*[A-Za-z_][A-Za-z0-9_]*\s*\)\s*$")
    for line in stripped.splitlines():
        if top_level_check_call.match(line):
            continue
        body_lines.append(line)

    body = "\n".join(body_lines).rstrip()
    normalized = f"{body}\n\n\ndef test_solution():\n    check({entry_point})\n"
    return _ensure_feedbackeval_solution_import(normalized, entry_point=entry_point)


def _ensure_feedbackeval_solution_import(test_code: str, *, entry_point: str) -> str:
    import_pattern = rf"(?m)^\s*from\s+solution\s+import\s+.*\b{re.escape(entry_point)}\b"
    if re.search(import_pattern, test_code):
        return test_code.rstrip() + "\n"
    return f"from solution import {entry_point}\n\n{test_code.rstrip()}\n"



def _git_rev_parse(root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    commit = result.stdout.strip()
    return commit or None


def _quixbugs_problem_statement(program: str, target_file: str, test_file: str) -> str:
    return (
        f"QuixBugs Python task `{program}`: the implementation in `{target_file}` is buggy. "
        f"Fix the buggy implementation so `python -m pytest {test_file}` passes. "
        "Edit only the buggy implementation unless the test output proves another non-reference helper is required. "
        "Do not edit tests or files under `correct_python_programs/`."
    )


def _ensure_hf_cache(config: DatasetConfig) -> None:
    configured = os.environ.get("HF_HOME")
    if configured:
        path = Path(configured)
        anchor = path.anchor
        anchor_missing = bool(anchor) and not Path(anchor).exists()
        if not anchor_missing:
            path.mkdir(parents=True, exist_ok=True)
            return
    fallback = Path(config.hf_cache_dir)
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(fallback)


def _mock_instances() -> list[SWEInstance]:
    patch_one = """diff --git a/calculator.py b/calculator.py
--- a/calculator.py
+++ b/calculator.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a - b
+    return a + b
"""
    patch_two = """diff --git a/slugify.py b/slugify.py
--- a/slugify.py
+++ b/slugify.py
@@ -1,4 +1,4 @@
 def slugify(value):
     value = value.strip().lower()
-    return value.replace(" ", "_")
+    return "-".join(value.split())
"""
    return [
        SWEInstance(
            instance_id="mock-addition-bug",
            repo="mock/calculator",
            base_commit="mock-base",
            problem_statement="The add(a, b) helper returns the wrong result for positive integers. Fix it without changing the public function name.",
            hints_text="The implementation uses the wrong arithmetic operator.",
            fail_to_pass=["tests/test_calculator.py::test_add_positive_numbers"],
            pass_to_pass=["tests/test_calculator.py::test_add_zero"],
            source="mock",
            extra={"expected_patch_contains": ["return a + b"], "gold_patch_for_mock_only": patch_one},
        ),
        SWEInstance(
            instance_id="mock-slug-whitespace",
            repo="mock/text",
            base_commit="mock-base",
            problem_statement="slugify should collapse any run of whitespace into a single hyphen. It currently only replaces literal spaces and can emit underscores.",
            hints_text="Use split() to normalize whitespace.",
            fail_to_pass=["tests/test_slugify.py::test_collapses_tabs_and_spaces"],
            pass_to_pass=["tests/test_slugify.py::test_lowercases"],
            source="mock",
            extra={"expected_patch_contains": ["\"-\".join(value.split())"], "gold_patch_for_mock_only": patch_two},
        ),
    ]
