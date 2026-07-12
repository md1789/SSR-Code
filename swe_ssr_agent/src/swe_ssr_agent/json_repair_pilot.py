from __future__ import annotations

import json
import glob
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .config import ModelConfig
from .models import ModelClient, build_model_client


JSON_REPAIR_SCOPE = (
    "This controlled JSON-config benchmark tests whether SSR improves one-step repair after real validator "
    "feedback in a constrained agentic setting. It is not a SWE-bench or general code-generation claim."
)

PASS = "PASS"
FAIL = "FAIL"
INVALID_JSON = "INVALID_JSON"
SKIPPED = "SKIPPED"


@dataclass
class JSONRepairDatasetConfig:
    source: str = "embedded"
    sample_size: int = 500
    random_seed: int = 42
    task_ids: list[str] = field(default_factory=list)


@dataclass
class JSONRepairModelConfig:
    provider: str = "mock"
    model: str = "mock-deterministic"
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    temperature: float = 0.0
    cache_dir: str | None = ".cache/model"
    retries: int = 3
    max_tokens_initial_config: int = 1200
    max_tokens_repair: int = 1200
    max_tokens_ssr_analysis: int = 900


@dataclass
class JSONRepairPilotConfig:
    experiment: str = "json_repair_pilot"
    dataset: JSONRepairDatasetConfig = field(default_factory=JSONRepairDatasetConfig)
    model: JSONRepairModelConfig = field(default_factory=JSONRepairModelConfig)
    output_dir: str = "outputs/json_repair_pilot"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JSONRepairPilotConfig":
        expanded = _expand_env(data)
        return cls(
            experiment=str(expanded.get("experiment", "json_repair_pilot")),
            dataset=_coerce_dataclass(JSONRepairDatasetConfig, expanded.get("dataset") or {}),
            model=_coerce_dataclass(JSONRepairModelConfig, expanded.get("model") or {}),
            output_dir=str(expanded.get("output_dir", "outputs/json_repair_pilot")),
        )

    def to_model_config(self) -> ModelConfig:
        return ModelConfig(
            provider=self.model.provider,
            model=self.model.model,
            api_key_env=self.model.api_key_env,
            base_url_env=self.model.base_url_env,
            temperature=float(self.model.temperature),
            max_tokens=max(
                self.model.max_tokens_initial_config,
                self.model.max_tokens_repair,
                self.model.max_tokens_ssr_analysis,
            ),
            cache_dir=self.model.cache_dir,
            retries=self.model.retries,
        )


@dataclass
class ParsedJSONConfig:
    valid: bool
    data: dict[str, Any] | None
    raw_text: str
    error: str = ""

    def artifact_value(self) -> dict[str, Any]:
        if self.valid and self.data is not None:
            return self.data
        return {"valid_json": False, "raw_response": self.raw_text, "parse_error": self.error}


@dataclass
class JSONRepairTask:
    task_id: str
    visible_requirements: list[str]
    hidden_constraints: list[str]
    schema: dict[str, Any]
    validation_rules: list[dict[str, Any]]
    mock: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JSONRepairTask":
        return cls(
            task_id=str(data["task_id"]),
            visible_requirements=[str(item) for item in data.get("visible_requirements", [])],
            hidden_constraints=[str(item) for item in data.get("hidden_constraints", [])],
            schema=dict(data.get("schema") or {}),
            validation_rules=list(data.get("validation_rules") or []),
            mock=dict(data.get("mock") or {}),
        )

    def prompt_view(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "visible_requirements": self.visible_requirements,
            "schema": self.schema,
        }

    def artifact_value(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("mock", None)
        return value


def load_json_repair_pilot_config(path: str | Path) -> JSONRepairPilotConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return JSONRepairPilotConfig.from_dict(data)


def run_json_repair_pilot(config: JSONRepairPilotConfig) -> dict[str, Any]:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = select_json_repair_tasks(config.dataset)
    model = build_model_client(config.to_model_config())
    results_path = output_dir / "results.jsonl"
    results: list[dict[str, Any]] = []

    print(f"[json-repair-pilot] selected {len(tasks)} task(s)", flush=True)
    print(f"[json-repair-pilot] scope: {JSON_REPAIR_SCOPE}", flush=True)
    with results_path.open("w", encoding="utf-8") as fh:
        for index, task in enumerate(tasks, start=1):
            print(f"[json-repair-pilot] starting {index}/{len(tasks)} {task.task_id}", flush=True)
            result = run_json_repair_task(config, task, model, output_dir / "artifacts" / _safe_path_name(task.task_id))
            results.append(result)
            fh.write(json.dumps(result, sort_keys=True) + "\n")
            fh.flush()
            print(
                f"[json-repair-pilot] finished {task.task_id}: "
                f"initial={result['initial']['feedback']['status']} "
                f"baseline={result['baseline_repair']['feedback']['status']} "
                f"ssr={result['ssr_repair']['feedback']['status']}",
                flush=True,
            )

    summary = compute_json_repair_metrics(results)
    summary["scope"] = JSON_REPAIR_SCOPE
    _write_json(output_dir / "summary.json", summary)
    _write_summary_markdown(output_dir / "summary.md", summary, results)
    return {"output_dir": str(output_dir), "summary": summary, "results": results}


def run_json_repair_task(
    config: JSONRepairPilotConfig,
    task: JSONRepairTask,
    model: ModelClient,
    artifact_dir: Path,
) -> dict[str, Any]:
    start = time.time()
    attempted_model_calls = 0
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _write_json(artifact_dir / "task.json", task.artifact_value())

    initial_raw = model.complete(
        _initial_messages(task),
        temperature=config.model.temperature,
        max_tokens=config.model.max_tokens_initial_config,
        response_format="json_object",
    )
    attempted_model_calls += 1
    initial_parsed = parse_json_config(initial_raw)
    initial_feedback = validate_json_config(task, initial_parsed)
    _write_json(artifact_dir / "initial_config.json", initial_parsed.artifact_value())
    _write_json(artifact_dir / "initial_feedback.json", initial_feedback)

    result: dict[str, Any] = {
        "task_id": task.task_id,
        "repair_needed": not initial_feedback["passed"],
        "initial": {
            "valid_json": initial_parsed.valid,
            "passed": initial_feedback["passed"],
            "feedback": initial_feedback,
        },
        "baseline_repair": {"valid_json": None, "passed": None, "feedback": _skipped_feedback(task, "initial_passed")},
        "ssr_reasoning": _skipped_feedback(task, "initial_passed"),
        "ssr_repair": {"valid_json": None, "passed": None, "feedback": _skipped_feedback(task, "initial_passed")},
        "comparison": "not_needed",
    }

    if initial_feedback["passed"]:
        _write_skipped_repair_artifacts(artifact_dir, task, "initial_passed")
    else:
        baseline_raw = model.complete(
            _baseline_repair_messages(task, initial_parsed, initial_feedback),
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens_repair,
            response_format="json_object",
        )
        attempted_model_calls += 1
        baseline_parsed = parse_json_config(baseline_raw)
        baseline_feedback = validate_json_config(task, baseline_parsed)
        _write_json(artifact_dir / "baseline_repair_config.json", baseline_parsed.artifact_value())
        _write_json(artifact_dir / "baseline_feedback.json", baseline_feedback)

        ssr_raw = model.complete(
            _ssr_analysis_messages(task, initial_parsed, initial_feedback),
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens_ssr_analysis,
            response_format="json_object",
        )
        attempted_model_calls += 1
        ssr_reasoning = parse_ssr_reasoning(ssr_raw)
        _write_json(artifact_dir / "ssr_reasoning.json", ssr_reasoning)

        ssr_repair_raw = model.complete(
            _ssr_repair_messages(task, initial_parsed, initial_feedback, ssr_reasoning),
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens_repair,
            response_format="json_object",
        )
        attempted_model_calls += 1
        ssr_parsed = parse_json_config(ssr_repair_raw)
        ssr_feedback = validate_json_config(task, ssr_parsed)
        _write_json(artifact_dir / "ssr_repair_config.json", ssr_parsed.artifact_value())
        _write_json(artifact_dir / "ssr_feedback.json", ssr_feedback)

        result["baseline_repair"] = {
            "valid_json": baseline_parsed.valid,
            "passed": baseline_feedback["passed"],
            "feedback": baseline_feedback,
        }
        result["ssr_reasoning"] = ssr_reasoning
        result["ssr_repair"] = {
            "valid_json": ssr_parsed.valid,
            "passed": ssr_feedback["passed"],
            "feedback": ssr_feedback,
        }
        result["comparison"] = classify_json_repair_comparison(
            baseline_feedback["passed"],
            ssr_feedback["passed"],
        )

    result["model_calls"] = attempted_model_calls
    result["runtime_seconds"] = time.time() - start
    return result


def select_json_repair_tasks(dataset_config: JSONRepairDatasetConfig) -> list[JSONRepairTask]:
    tasks = load_embedded_json_repair_tasks()
    if dataset_config.task_ids:
        wanted = set(dataset_config.task_ids)
        tasks = [task for task in tasks if task.task_id in wanted]
        missing = sorted(wanted - {task.task_id for task in tasks})
        if missing:
            raise ValueError(f"Unknown json repair task_id(s): {missing}")
    else:
        shuffled = list(tasks)
        random.Random(dataset_config.random_seed).shuffle(shuffled)
        tasks = shuffled
    sample_size = max(0, int(dataset_config.sample_size))
    return tasks[:sample_size]


def load_embedded_json_repair_tasks() -> list[JSONRepairTask]:
    return [JSONRepairTask.from_dict(item) for item in EMBEDDED_JSON_REPAIR_TASKS]


def validate_json_config(task: JSONRepairTask, parsed: ParsedJSONConfig) -> dict[str, Any]:
    if not parsed.valid or parsed.data is None:
        return {
            "task_id": task.task_id,
            "passed": False,
            "status": INVALID_JSON,
            "errors": [
                {
                    "code": INVALID_JSON,
                    "field": None,
                    "constraint_id": "valid_json_object",
                    "visibility": "validator",
                    "message": f"Model output was not a valid JSON object: {parsed.error}",
                    "repair_hint": "Return exactly one JSON object matching the task schema; do not include prose.",
                }
            ],
            "hidden_constraints_revealed": [],
        }

    errors: list[dict[str, Any]] = []
    errors.extend(_validate_schema(task, parsed.data))
    for rule in task.validation_rules:
        if _rule_applies(rule, parsed.data) and not _rule_passes(rule, parsed.data):
            errors.append(_rule_error(rule, parsed.data))
    return {
        "task_id": task.task_id,
        "passed": not errors,
        "status": PASS if not errors else FAIL,
        "errors": errors,
        "hidden_constraints_revealed": [
            error["message"] for error in errors if error.get("visibility") == "hidden"
        ],
    }


def parse_json_config(raw_text: str) -> ParsedJSONConfig:
    candidate, source_error = _extract_json_object_text(raw_text)
    if candidate is None:
        return ParsedJSONConfig(False, None, raw_text, source_error or "No JSON object found.")
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return ParsedJSONConfig(False, None, raw_text, str(exc))
    if not isinstance(data, dict):
        return ParsedJSONConfig(False, None, raw_text, "Top-level JSON value must be an object.")
    return ParsedJSONConfig(True, data, raw_text)


def parse_ssr_reasoning(raw_text: str) -> dict[str, Any]:
    parsed = parse_json_config(raw_text)
    if not parsed.valid or parsed.data is None:
        return {
            "valid_json": False,
            "failure_interpretation": "",
            "violated_constraints": [],
            "weak_assumptions": [],
            "repair_plan": [],
            "confidence": 0.0,
            "parse_error": parsed.error,
            "raw_response": raw_text,
        }
    data = parsed.data
    return {
        "valid_json": True,
        "failure_interpretation": str(data.get("failure_interpretation", "")),
        "violated_constraints": _list_of_str(data.get("violated_constraints")),
        "weak_assumptions": _list_of_str(data.get("weak_assumptions")),
        "repair_plan": _list_of_str(data.get("repair_plan")),
        "confidence": _clamp_float(data.get("confidence", 0.0)),
    }


def classify_json_repair_comparison(baseline_passed: bool, ssr_passed: bool) -> str:
    if ssr_passed and not baseline_passed:
        return "ssr_win"
    if baseline_passed and not ssr_passed:
        return "ssr_loss"
    if baseline_passed and ssr_passed:
        return "tie_passed"
    return "tie_failed"


def compute_json_repair_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    sample_size = len(results)
    repair_results = [result for result in results if result.get("repair_needed")]
    repair_count = len(repair_results)
    initial_passes = sum(1 for result in results if result["initial"].get("passed"))
    baseline_passes = sum(1 for result in repair_results if result["baseline_repair"].get("passed"))
    ssr_passes = sum(1 for result in repair_results if result["ssr_repair"].get("passed"))
    ssr_wins = sum(1 for result in repair_results if result.get("comparison") == "ssr_win")
    ssr_losses = sum(1 for result in repair_results if result.get("comparison") == "ssr_loss")
    tie_failed = sum(1 for result in repair_results if result.get("comparison") == "tie_failed")
    tie_passed = sum(1 for result in repair_results if result.get("comparison") == "tie_passed")
    return {
        "sample_size": sample_size,
        "repair_needed_count": repair_count,
        "initial_pass_rate": _rate(initial_passes, sample_size),
        "baseline_repair_pass_rate": _rate(baseline_passes, repair_count),
        "ssr_repair_pass_rate": _rate(ssr_passes, repair_count),
        "ssr_win_count": ssr_wins,
        "ssr_loss_count": ssr_losses,
        "tie_failed_count": tie_failed,
        "tie_passed_count": tie_passed,
        "net_ssr_gain": ssr_wins - ssr_losses,
        "invalid_json_count_initial": sum(
            1 for result in results if result["initial"]["feedback"].get("status") == INVALID_JSON
        ),
        "invalid_json_count_baseline": sum(
            1 for result in repair_results if result["baseline_repair"]["feedback"].get("status") == INVALID_JSON
        ),
        "invalid_json_count_ssr": sum(
            1 for result in repair_results if result["ssr_repair"]["feedback"].get("status") == INVALID_JSON
        ),
        "mean_model_calls_per_task": _mean([float(result.get("model_calls", 0)) for result in results]),
        "mean_runtime_per_task": _mean([float(result.get("runtime_seconds", 0.0)) for result in results]),
    }


def aggregate_json_repair_runs(run_inputs: list[str | Path]) -> dict[str, Any]:
    results_by_run: list[dict[str, Any]] = []
    all_results: list[dict[str, Any]] = []
    for results_path in _expand_json_repair_result_paths(run_inputs):
        run_results = _load_jsonl(results_path)
        run_metrics = compute_json_repair_metrics(run_results)
        run_metrics["results_path"] = str(results_path)
        run_metrics["run_dir"] = str(results_path.parent)
        results_by_run.append(run_metrics)
        for result in run_results:
            enriched = dict(result)
            enriched["_results_path"] = str(results_path)
            enriched["_run_dir"] = str(results_path.parent)
            all_results.append(enriched)

    aggregate = compute_json_repair_metrics(all_results)
    repair_results = [result for result in all_results if result.get("repair_needed")]
    wins = aggregate["ssr_win_count"]
    losses = aggregate["ssr_loss_count"]
    discordant = wins + losses
    aggregate.update(
        {
            "scope": JSON_REPAIR_SCOPE,
            "run_count": len(results_by_run),
            "results_path_count": len(results_by_run),
            "unique_task_count": len({str(result.get("task_id")) for result in all_results}),
            "repair_observation_count": len(repair_results),
            "paired_delta": _paired_delta(repair_results),
            "discordant_count": discordant,
            "exact_binomial_pvalue_two_sided": _exact_two_sided_binomial_pvalue(wins, losses),
            "statistically_significant_p_0_05": (
                _exact_two_sided_binomial_pvalue(wins, losses) is not None
                and _exact_two_sided_binomial_pvalue(wins, losses) < 0.05
            ),
            "runs": results_by_run,
            "per_task": _aggregate_json_repair_by_task(all_results),
        }
    )
    return aggregate


def _expand_json_repair_result_paths(run_inputs: list[str | Path]) -> list[Path]:
    paths: list[Path] = []
    for item in run_inputs:
        text = str(item)
        matches = [Path(match) for match in sorted(glob.glob(text))] if any(ch in text for ch in "*?[]") else [Path(text)]
        for match in matches:
            path = match / "results.jsonl" if match.is_dir() else match
            if path.name == "summary.json":
                path = path.with_name("results.jsonl")
            if not path.exists():
                raise FileNotFoundError(f"JSON repair results file not found: {path}")
            paths.append(path)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        resolved = str(path.resolve())
        if resolved not in seen:
            unique.append(path)
            seen.add(resolved)
    return unique


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected JSON object on {path}:{line_number}")
            results.append(value)
    return results


def _paired_delta(repair_results: list[dict[str, Any]]) -> float | None:
    if not repair_results:
        return None
    baseline_passes = sum(1 for result in repair_results if result["baseline_repair"].get("passed"))
    ssr_passes = sum(1 for result in repair_results if result["ssr_repair"].get("passed"))
    return (ssr_passes - baseline_passes) / len(repair_results)


def _exact_two_sided_binomial_pvalue(wins: int, losses: int) -> float | None:
    trials = wins + losses
    if trials == 0:
        return None
    observed = min(wins, losses)
    lower_tail = sum(math.comb(trials, k) for k in range(observed + 1)) / (2**trials)
    return min(1.0, 2.0 * lower_tail)


def _aggregate_json_repair_by_task(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        grouped.setdefault(str(result.get("task_id")), []).append(result)
    rows: list[dict[str, Any]] = []
    for task_id, task_results in sorted(grouped.items()):
        repair_results = [result for result in task_results if result.get("repair_needed")]
        rows.append(
            {
                "task_id": task_id,
                "observation_count": len(task_results),
                "repair_needed_count": len(repair_results),
                "initial_pass_count": sum(1 for result in task_results if result["initial"].get("passed")),
                "baseline_pass_count": sum(1 for result in repair_results if result["baseline_repair"].get("passed")),
                "ssr_pass_count": sum(1 for result in repair_results if result["ssr_repair"].get("passed")),
                "ssr_win_count": sum(1 for result in repair_results if result.get("comparison") == "ssr_win"),
                "ssr_loss_count": sum(1 for result in repair_results if result.get("comparison") == "ssr_loss"),
                "tie_passed_count": sum(1 for result in repair_results if result.get("comparison") == "tie_passed"),
                "tie_failed_count": sum(1 for result in repair_results if result.get("comparison") == "tie_failed"),
            }
        )
    return rows


def mock_json_repair_response(prompt: str, stage: str) -> str:
    task_id = _prompt_task_id(prompt)
    task = next((item for item in load_embedded_json_repair_tasks() if item.task_id == task_id), None)
    if task is None:
        return json.dumps({"message": "unknown task"})
    if stage == "initial" and task.mock.get("initial_invalid_json"):
        return '{"service": "orders", "rate_limit_per_minute": '
    if stage == "ssr_analysis":
        return json.dumps(
            {
                "failure_interpretation": "The validator feedback reveals concrete schema or policy constraints that the failed config missed.",
                "violated_constraints": _mock_feedback_messages(prompt),
                "weak_assumptions": ["The initial config assumed visible requirements were sufficient."],
                "repair_plan": [
                    "Preserve fields that already satisfy the schema.",
                    "Apply every validator error and repair hint directly.",
                    "Prefer the stricter hidden policy where feedback revealed one.",
                ],
                "confidence": 0.86,
            },
            indent=2,
            sort_keys=True,
        )
    key = stage
    value = task.mock.get(key) or task.mock.get("valid") or {}
    return json.dumps(value, indent=2, sort_keys=True)


def _initial_messages(task: JSONRepairTask) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You produce only a JSON object for a policy/config task. Do not include prose or markdown.",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "TASK: json_repair_pilot_initial",
                    f"Task ID: {task.task_id}",
                    "Visible requirements:",
                    *[f"- {item}" for item in task.visible_requirements],
                    "Expected schema:",
                    json.dumps(task.schema, indent=2, sort_keys=True),
                    "Return only the JSON config object.",
                ]
            ),
        },
    ]


def _baseline_repair_messages(
    task: JSONRepairTask,
    failed_config: ParsedJSONConfig,
    feedback: dict[str, Any],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You repair JSON configs. Return only one repaired JSON object, with no prose or markdown.",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "TASK: json_repair_pilot_baseline_repair",
                    f"Task ID: {task.task_id}",
                    "Visible requirements:",
                    *[f"- {item}" for item in task.visible_requirements],
                    "Expected schema:",
                    json.dumps(task.schema, indent=2, sort_keys=True),
                    "Failed config or parse record:",
                    json.dumps(failed_config.artifact_value(), indent=2, sort_keys=True),
                    "Validator feedback:",
                    json.dumps(feedback, indent=2, sort_keys=True),
                    "Return only the repaired JSON config object.",
                ]
            ),
        },
    ]


def _ssr_analysis_messages(
    task: JSONRepairTask,
    failed_config: ParsedJSONConfig,
    feedback: dict[str, Any],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You perform SSR failure decomposition for a JSON-config repair task.",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "TASK: json_repair_pilot_ssr_analysis",
                    f"Task ID: {task.task_id}",
                    "Visible requirements:",
                    *[f"- {item}" for item in task.visible_requirements],
                    "Expected schema:",
                    json.dumps(task.schema, indent=2, sort_keys=True),
                    "Failed config or parse record:",
                    json.dumps(failed_config.artifact_value(), indent=2, sort_keys=True),
                    "Validator feedback:",
                    json.dumps(feedback, indent=2, sort_keys=True),
                    "Return a JSON object with exactly these fields: failure_interpretation, violated_constraints, weak_assumptions, repair_plan, confidence.",
                ]
            ),
        },
    ]


def _ssr_repair_messages(
    task: JSONRepairTask,
    failed_config: ParsedJSONConfig,
    feedback: dict[str, Any],
    ssr_reasoning: dict[str, Any],
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You repair JSON configs using the supplied SSR analysis. Return only one JSON object.",
        },
        {
            "role": "user",
            "content": "\n".join(
                [
                    "TASK: json_repair_pilot_ssr_repair",
                    f"Task ID: {task.task_id}",
                    "Visible requirements:",
                    *[f"- {item}" for item in task.visible_requirements],
                    "Expected schema:",
                    json.dumps(task.schema, indent=2, sort_keys=True),
                    "Failed config or parse record:",
                    json.dumps(failed_config.artifact_value(), indent=2, sort_keys=True),
                    "Validator feedback:",
                    json.dumps(feedback, indent=2, sort_keys=True),
                    "SSR analysis:",
                    json.dumps(ssr_reasoning, indent=2, sort_keys=True),
                    "Return only the repaired JSON config object.",
                ]
            ),
        },
    ]


def _validate_schema(task: JSONRepairTask, data: dict[str, Any]) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    fields_spec = task.schema.get("fields") or {}
    allowed_fields = set(fields_spec)
    for field_name, spec in fields_spec.items():
        if spec.get("required", True) and field_name not in data:
            errors.append(
                {
                    "code": "MISSING_FIELD",
                    "field": field_name,
                    "constraint_id": f"schema.required.{field_name}",
                    "visibility": "schema",
                    "message": f"Missing required field '{field_name}'.",
                    "repair_hint": f"Add '{field_name}' with type {spec.get('type', 'any')}.",
                }
            )
            continue
        if field_name not in data:
            continue
        value = data[field_name]
        expected_type = spec.get("type")
        if expected_type and not _matches_type(value, expected_type):
            errors.append(
                {
                    "code": "TYPE_MISMATCH",
                    "field": field_name,
                    "constraint_id": f"schema.type.{field_name}",
                    "visibility": "schema",
                    "message": f"Field '{field_name}' must be {expected_type}, got {type(value).__name__}.",
                    "repair_hint": f"Set '{field_name}' to a {expected_type} value.",
                }
            )
            continue
        if "enum" in spec and value not in spec["enum"]:
            errors.append(
                {
                    "code": "ENUM_MISMATCH",
                    "field": field_name,
                    "constraint_id": f"schema.enum.{field_name}",
                    "visibility": "schema",
                    "message": f"Field '{field_name}' must be one of {spec['enum']}.",
                    "repair_hint": f"Use one of {spec['enum']} for '{field_name}'.",
                }
            )
        if "min" in spec and isinstance(value, (int, float)) and value < spec["min"]:
            errors.append(_schema_bound_error(field_name, "min", spec["min"]))
        if "max" in spec and isinstance(value, (int, float)) and value > spec["max"]:
            errors.append(_schema_bound_error(field_name, "max", spec["max"]))
        if "min_items" in spec and isinstance(value, list) and len(value) < spec["min_items"]:
            errors.append(
                {
                    "code": "MIN_ITEMS",
                    "field": field_name,
                    "constraint_id": f"schema.min_items.{field_name}",
                    "visibility": "schema",
                    "message": f"Field '{field_name}' must contain at least {spec['min_items']} item(s).",
                    "repair_hint": f"Add enough entries to '{field_name}'.",
                }
            )
        if "pattern" in spec and isinstance(value, str) and not re.fullmatch(str(spec["pattern"]), value):
            errors.append(
                {
                    "code": "PATTERN_MISMATCH",
                    "field": field_name,
                    "constraint_id": f"schema.pattern.{field_name}",
                    "visibility": "schema",
                    "message": f"Field '{field_name}' does not match pattern {spec['pattern']!r}.",
                    "repair_hint": f"Rewrite '{field_name}' to match the required pattern.",
                }
            )
    extra_fields = sorted(set(data) - allowed_fields)
    for field_name in extra_fields:
        errors.append(
            {
                "code": "UNKNOWN_FIELD",
                "field": field_name,
                "constraint_id": f"schema.unknown.{field_name}",
                "visibility": "schema",
                "message": f"Unknown field '{field_name}' is not part of the expected schema.",
                "repair_hint": f"Remove '{field_name}' unless it is explicitly listed in the schema.",
            }
        )
    return errors


def _schema_bound_error(field_name: str, bound: str, expected: int | float) -> dict[str, Any]:
    direction = "at least" if bound == "min" else "at most"
    return {
        "code": f"{bound.upper()}_VALUE",
        "field": field_name,
        "constraint_id": f"schema.{bound}.{field_name}",
        "visibility": "schema",
        "message": f"Field '{field_name}' must be {direction} {expected}.",
        "repair_hint": f"Set '{field_name}' to a value {direction} {expected}.",
    }


def _rule_applies(rule: dict[str, Any], data: dict[str, Any]) -> bool:
    condition = rule.get("when")
    if not condition:
        return True
    return _condition_matches(condition, data)


def _condition_matches(condition: dict[str, Any], data: dict[str, Any]) -> bool:
    value = _get_path(data, str(condition.get("field", "")))
    if "equals" in condition:
        return value == condition["equals"]
    if "not_equals" in condition:
        return value != condition["not_equals"]
    if "contains" in condition:
        return isinstance(value, list) and condition["contains"] in value
    if "in" in condition:
        return value in condition["in"]
    return False


def _rule_passes(rule: dict[str, Any], data: dict[str, Any]) -> bool:
    value = _get_path(data, str(rule.get("field", "")))
    op = rule.get("op")
    expected = rule.get("value")
    if op == "equals":
        return value == expected
    if op == "not_equals":
        return value != expected
    if op == "lte":
        return _number(value) is not None and _number(value) <= float(expected)
    if op == "gte":
        return _number(value) is not None and _number(value) >= float(expected)
    if op == "lt_field":
        other = _number(_get_path(data, str(rule.get("other_field", ""))))
        number = _number(value)
        return number is not None and other is not None and number < other
    if op == "lte_field_times":
        other = _number(_get_path(data, str(rule.get("other_field", ""))))
        number = _number(value)
        multiplier = float(rule.get("multiplier", 1))
        addend = float(rule.get("addend", 0))
        return number is not None and other is not None and number <= other * multiplier + addend
    if op == "includes":
        return isinstance(value, list) and expected in value
    if op == "excludes":
        return not (isinstance(value, list) and expected in value)
    if op == "excludes_any":
        return isinstance(value, list) and not _list_contains_any(value, expected or [])
    if op == "includes_all":
        return isinstance(value, list) and _list_contains_all(value, expected or [])
    if op == "min_items":
        return isinstance(value, list) and len(value) >= int(expected)
    if op == "starts_with":
        return isinstance(value, str) and value.startswith(str(expected))
    if op == "not_ends_with":
        return isinstance(value, str) and not value.endswith(str(expected))
    if op == "matches_regex":
        return isinstance(value, str) and re.fullmatch(str(expected), value) is not None
    return True


def _rule_error(rule: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    field_name = str(rule.get("field", ""))
    return {
        "code": str(rule.get("code", "VALIDATION_RULE_FAILED")),
        "field": field_name,
        "constraint_id": str(rule.get("id", field_name)),
        "visibility": str(rule.get("visibility", "visible")),
        "message": str(rule.get("message", f"Validation rule failed for '{field_name}'.")),
        "repair_hint": str(rule.get("repair_hint", "Update the field to satisfy the validator feedback.")),
        "actual": _get_path(data, field_name),
    }


def _list_contains_any(values: list[Any], expected_items: list[Any]) -> bool:
    return any(expected in values for expected in expected_items)


def _list_contains_all(values: list[Any], expected_items: list[Any]) -> bool:
    return all(expected in values for expected in expected_items)


def _extract_json_object_text(raw_text: str) -> tuple[str | None, str]:
    text = raw_text.strip()
    if not text:
        return None, "Empty model response."
    try:
        json.loads(text)
        return text, ""
    except json.JSONDecodeError as exc:
        direct_error = str(exc)
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        fenced_candidate, fenced_error = _extract_balanced_json_object(fence.group(1).strip(), direct_error)
        if fenced_candidate is not None:
            return fenced_candidate, ""
        return None, fenced_error
    return _extract_balanced_json_object(text, direct_error)


def _extract_balanced_json_object(text: str, fallback_error: str) -> tuple[str | None, str]:
    start = text.find("{")
    if start < 0:
        return None, fallback_error
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1], ""
    return None, fallback_error


def _write_skipped_repair_artifacts(artifact_dir: Path, task: JSONRepairTask, reason: str) -> None:
    skipped = _skipped_feedback(task, reason)
    _write_json(artifact_dir / "baseline_repair_config.json", skipped)
    _write_json(artifact_dir / "baseline_feedback.json", skipped)
    _write_json(artifact_dir / "ssr_reasoning.json", skipped)
    _write_json(artifact_dir / "ssr_repair_config.json", skipped)
    _write_json(artifact_dir / "ssr_feedback.json", skipped)


def _skipped_feedback(task: JSONRepairTask, reason: str) -> dict[str, Any]:
    return {"task_id": task.task_id, "passed": None, "status": SKIPPED, "skipped": True, "reason": reason}


def _write_summary_markdown(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    lines = [
        "# JSON Repair Pilot Summary",
        "",
        JSON_REPAIR_SCOPE,
        "",
        "## Metrics",
        "",
        f"- Sample size: {summary['sample_size']}",
        f"- Initial pass rate: {summary['initial_pass_rate']:.3f}",
        f"- Baseline repair pass rate: {summary['baseline_repair_pass_rate']:.3f}",
        f"- SSR repair pass rate: {summary['ssr_repair_pass_rate']:.3f}",
        f"- SSR wins/losses/ties: {summary['ssr_win_count']} wins, {summary['ssr_loss_count']} losses, "
        f"{summary['tie_passed_count']} tie passed, {summary['tie_failed_count']} tie failed",
        f"- Net SSR gain: {summary['net_ssr_gain']}",
        "",
        "## Per-Task Outcomes",
        "",
    ]
    for result in results:
        lines.append(
            f"- {result['task_id']}: initial={result['initial']['feedback']['status']}, "
            f"baseline={result['baseline_repair']['feedback']['status']}, "
            f"ssr={result['ssr_repair']['feedback']['status']}, comparison={result['comparison']}"
        )
    lines.append("")
    _write_text(path, "\n".join(lines))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n", encoding="utf-8")


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _get_path(data: dict[str, Any], field_path: str) -> Any:
    current: Any = data
    for part in field_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _coerce_dataclass(cls, data: dict[str, Any]):
    allowed = {field.name for field in fields(cls)}
    return cls(**{key: value for key, value in data.items() if key in allowed})


def _expand_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        return os.environ.get(value[2:-1], value)
    return value


def _list_of_str(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _clamp_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number))


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _safe_path_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def _prompt_task_id(prompt: str) -> str:
    match = re.search(r"Task ID:\s*([^\n]+)", prompt)
    return match.group(1).strip() if match else ""


def _mock_feedback_messages(prompt: str) -> list[str]:
    messages = re.findall(r'"message"\s*:\s*"([^"]+)"', prompt)
    return messages[:8]


def _fields(**kwargs: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "fields": kwargs}


def _field(type_name: str, **kwargs: Any) -> dict[str, Any]:
    value = {"type": type_name, "required": True}
    value.update(kwargs)
    return value


def _rule(
    rule_id: str,
    field_name: str,
    op: str,
    value: Any = None,
    *,
    message: str,
    repair_hint: str,
    visibility: str = "hidden",
    code: str = "CONSTRAINT_FAILED",
    when: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    data = {
        "id": rule_id,
        "field": field_name,
        "op": op,
        "value": value,
        "message": message,
        "repair_hint": repair_hint,
        "visibility": visibility,
        "code": code,
    }
    if when:
        data["when"] = when
    data.update(kwargs)
    return data


def _generated_mock(index: int, initial: dict[str, Any], valid: dict[str, Any]) -> dict[str, Any]:
    mock = {"initial": initial, "valid": valid}
    if index % 5 == 0:
        mock["baseline"] = initial
        mock["ssr_repair"] = valid
    return mock


def _generated_json_repair_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for index in range(1, 31):
        tasks.append(_generated_api_gateway_task(index))
        tasks.append(_generated_data_retention_task(index))
        tasks.append(_generated_alert_routing_task(index))
        tasks.append(_generated_batch_schedule_task(index))
        tasks.append(_generated_feature_flag_task(index))
        tasks.append(_generated_bucket_policy_task(index))
        tasks.append(_generated_ci_pipeline_task(index))
        tasks.append(_generated_iam_role_task(index))
        tasks.append(_generated_webhook_delivery_task(index))
        tasks.append(_generated_ml_inference_task(index))
        tasks.append(_generated_password_policy_task(index))
        tasks.append(_generated_log_redaction_task(index))
        tasks.append(_generated_cache_config_task(index))
        tasks.append(_generated_payment_risk_task(index))
        tasks.append(_generated_k8s_deployment_task(index))
        tasks.append(_generated_incident_policy_task(index))
    return tasks


def _generated_api_gateway_task(index: int) -> dict[str, Any]:
    service = f"checkout-{index:02d}"
    return {
        "task_id": f"json-api-gateway-{index:02d}",
        "visible_requirements": [
            f"Configure the production API gateway for {service}.",
            "Include service, environment, rate_limit_per_minute, burst, auth_required, allowed_methods, and retry_policy.",
        ],
        "hidden_constraints": [
            "Production POST endpoints must require authentication.",
            "Burst must not exceed twice the per-minute rate limit.",
            "Retry max_attempts must be 3 or fewer.",
        ],
        "schema": _fields(
            service=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "staging", "prod"]),
            rate_limit_per_minute=_field("integer", min=10, max=10000),
            burst=_field("integer", min=1, max=20000),
            auth_required=_field("boolean"),
            allowed_methods=_field("array", min_items=1),
            retry_policy=_field("object"),
        ),
        "validation_rules": [
            _rule("prod.post.auth", "auth_required", "equals", True, message="Production POST endpoints must require authentication.", repair_hint="Set auth_required to true.", when={"field": "environment", "equals": "prod"}),
            _rule("burst.ratio", "burst", "lte_field_times", None, message="Burst must be at most 2x rate_limit_per_minute.", repair_hint="Lower burst or raise the rate limit.", other_field="rate_limit_per_minute", multiplier=2),
            _rule("retry.max", "retry_policy.max_attempts", "lte", 3, message="retry_policy.max_attempts must be 3 or fewer.", repair_hint="Set retry_policy.max_attempts to 3 or less."),
        ],
        "mock": _generated_mock(
            index,
            {"service": service, "environment": "prod", "rate_limit_per_minute": 100 + index, "burst": 500 + index, "auth_required": False, "allowed_methods": ["GET", "POST"], "retry_policy": {"max_attempts": 5}},
            {"service": service, "environment": "prod", "rate_limit_per_minute": 200 + index, "burst": 300 + index, "auth_required": True, "allowed_methods": ["GET", "POST"], "retry_policy": {"max_attempts": 3}},
        ),
    }


def _generated_data_retention_task(index: int) -> dict[str, Any]:
    region = "EU" if index % 2 else "US"
    return {
        "task_id": f"json-data-retention-{index:02d}",
        "visible_requirements": [
            f"Configure retention for customer analytics dataset {index:02d}.",
            "Include dataset, region, retention_days, delete_after_export, encrypted, and allowed_purposes.",
        ],
        "hidden_constraints": [
            "EU customer analytics retention must be 365 days or less.",
            "Customer analytics exports must be deleted after export.",
            "Customer analytics datasets must be encrypted.",
        ],
        "schema": _fields(
            dataset=_field("string", pattern=r"[a-z0-9-]+"),
            region=_field("string", enum=["US", "EU"]),
            retention_days=_field("integer", min=1, max=3650),
            delete_after_export=_field("boolean"),
            encrypted=_field("boolean"),
            allowed_purposes=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("eu.retention", "retention_days", "lte", 365, message="EU customer analytics retention must be 365 days or less.", repair_hint="Set retention_days to 365 or fewer.", when={"field": "region", "equals": "EU"}),
            _rule("export.delete", "delete_after_export", "equals", True, message="Customer analytics exports must be deleted after export.", repair_hint="Set delete_after_export to true."),
            _rule("dataset.encrypted", "encrypted", "equals", True, message="Customer analytics datasets must be encrypted.", repair_hint="Set encrypted to true."),
        ],
        "mock": _generated_mock(
            index,
            {"dataset": f"analytics-{index:02d}", "region": region, "retention_days": 720, "delete_after_export": False, "encrypted": False, "allowed_purposes": ["marketing"]},
            {"dataset": f"analytics-{index:02d}", "region": region, "retention_days": 180 if region == "EU" else 540, "delete_after_export": True, "encrypted": True, "allowed_purposes": ["analytics"]},
        ),
    }


def _generated_alert_routing_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-alert-routing-{index:02d}",
        "visible_requirements": [
            f"Configure production alert routing policy {index:02d}.",
            "Include service_tier, severity, channels, dedupe_minutes, escalation_minutes, and owners.",
        ],
        "hidden_constraints": [
            "Critical alerts must route to pagerduty.",
            "Critical alert dedupe must be 10 minutes or less.",
            "Critical alerts must escalate within 15 minutes.",
        ],
        "schema": _fields(
            service_tier=_field("string", enum=["standard", "critical"]),
            severity=_field("string", enum=["sev1", "sev2", "sev3"]),
            channels=_field("array", min_items=1),
            dedupe_minutes=_field("integer", min=1, max=120),
            escalation_minutes=_field("integer", min=1, max=240),
            owners=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("critical.pagerduty", "channels", "includes", "pagerduty", message="Critical alerts must route to pagerduty.", repair_hint="Add pagerduty to channels.", when={"field": "service_tier", "equals": "critical"}),
            _rule("critical.dedupe", "dedupe_minutes", "lte", 10, message="Critical alert dedupe must be 10 minutes or less.", repair_hint="Set dedupe_minutes to 10 or fewer.", when={"field": "service_tier", "equals": "critical"}),
            _rule("critical.escalation", "escalation_minutes", "lte", 15, message="Critical alerts must escalate within 15 minutes.", repair_hint="Set escalation_minutes to 15 or fewer.", when={"field": "severity", "equals": "sev1"}),
        ],
        "mock": _generated_mock(
            index,
            {"service_tier": "critical", "severity": "sev1", "channels": ["slack"], "dedupe_minutes": 30, "escalation_minutes": 45, "owners": [f"team-{index:02d}"]},
            {"service_tier": "critical", "severity": "sev1", "channels": ["slack", "pagerduty"], "dedupe_minutes": 5, "escalation_minutes": 10, "owners": [f"team-{index:02d}"]},
        ),
    }


def _generated_batch_schedule_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-batch-schedule-{index:02d}",
        "visible_requirements": [
            f"Configure regulated nightly batch job {index:02d}.",
            "Include job_name, schedule_utc_hour, max_runtime_minutes, retries, backfill_enabled, and notification_channels.",
        ],
        "hidden_constraints": [
            "Regulated jobs must run between 1 and 5 UTC.",
            "Regulated jobs must finish within 120 minutes.",
            "Regulated jobs must notify compliance.",
        ],
        "schema": _fields(
            job_name=_field("string", pattern=r"[a-z0-9-]+"),
            workload_class=_field("string", enum=["standard", "regulated"]),
            schedule_utc_hour=_field("integer", min=0, max=23),
            max_runtime_minutes=_field("integer", min=1, max=1440),
            retries=_field("integer", min=0, max=10),
            backfill_enabled=_field("boolean"),
            notification_channels=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("regulated.window.start", "schedule_utc_hour", "gte", 1, message="Regulated jobs must not start before 1 UTC.", repair_hint="Set schedule_utc_hour to 1 or later.", when={"field": "workload_class", "equals": "regulated"}),
            _rule("regulated.window.end", "schedule_utc_hour", "lte", 5, message="Regulated jobs must start by 5 UTC.", repair_hint="Set schedule_utc_hour to 5 or earlier.", when={"field": "workload_class", "equals": "regulated"}),
            _rule("regulated.runtime", "max_runtime_minutes", "lte", 120, message="Regulated jobs must finish within 120 minutes.", repair_hint="Set max_runtime_minutes to 120 or less."),
            _rule("regulated.notify", "notification_channels", "includes", "compliance", message="Regulated jobs must notify compliance.", repair_hint="Add compliance to notification_channels."),
        ],
        "mock": _generated_mock(
            index,
            {"job_name": f"ledger-sync-{index:02d}", "workload_class": "regulated", "schedule_utc_hour": 22, "max_runtime_minutes": 240, "retries": 5, "backfill_enabled": True, "notification_channels": ["slack"]},
            {"job_name": f"ledger-sync-{index:02d}", "workload_class": "regulated", "schedule_utc_hour": 2 + (index % 3), "max_runtime_minutes": 90, "retries": 3, "backfill_enabled": False, "notification_channels": ["slack", "compliance"]},
        ),
    }


def _generated_feature_flag_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-feature-flag-{index:02d}",
        "visible_requirements": [
            f"Configure production feature flag rollout {index:02d}.",
            "Include flag_key, environment, enabled, rollout_percentage, kill_switch, and allowed_segments.",
        ],
        "hidden_constraints": [
            "Production rollouts above 25 percent require a kill switch.",
            "Production rollouts must include internal segment.",
            "Rollout percentage must be 50 or less.",
        ],
        "schema": _fields(
            flag_key=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "prod"]),
            enabled=_field("boolean"),
            rollout_percentage=_field("integer", min=0, max=100),
            kill_switch=_field("boolean"),
            allowed_segments=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("prod.kill.switch", "kill_switch", "equals", True, message="Production rollouts above 25 percent require a kill switch.", repair_hint="Set kill_switch to true.", when={"field": "environment", "equals": "prod"}),
            _rule("prod.segment", "allowed_segments", "includes", "internal", message="Production rollouts must include internal segment.", repair_hint="Add internal to allowed_segments.", when={"field": "environment", "equals": "prod"}),
            _rule("rollout.max", "rollout_percentage", "lte", 50, message="Rollout percentage must be 50 or less.", repair_hint="Set rollout_percentage to 50 or less."),
        ],
        "mock": _generated_mock(
            index,
            {"flag_key": f"checkout-flow-{index:02d}", "environment": "prod", "enabled": True, "rollout_percentage": 75, "kill_switch": False, "allowed_segments": ["beta"]},
            {"flag_key": f"checkout-flow-{index:02d}", "environment": "prod", "enabled": True, "rollout_percentage": 25 + (index % 10), "kill_switch": True, "allowed_segments": ["internal", "beta"]},
        ),
    }


def _generated_bucket_policy_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-bucket-policy-{index:02d}",
        "visible_requirements": [
            f"Configure private storage bucket policy {index:02d}.",
            "Include bucket_name, data_classification, public_access, encryption, versioning, lifecycle_days, and allowed_principals.",
        ],
        "hidden_constraints": [
            "Restricted buckets must not allow public access.",
            "Restricted buckets require kms encryption.",
            "Restricted buckets must retain versions for 30 days or less.",
        ],
        "schema": _fields(
            bucket_name=_field("string", pattern=r"[a-z0-9-]+"),
            data_classification=_field("string", enum=["public", "internal", "restricted"]),
            public_access=_field("boolean"),
            encryption=_field("string", enum=["none", "aes256", "kms"]),
            versioning=_field("boolean"),
            lifecycle_days=_field("integer", min=1, max=3650),
            allowed_principals=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("restricted.no.public", "public_access", "equals", False, message="Restricted buckets must not allow public access.", repair_hint="Set public_access to false.", when={"field": "data_classification", "equals": "restricted"}),
            _rule("restricted.kms", "encryption", "equals", "kms", message="Restricted buckets require kms encryption.", repair_hint="Set encryption to kms.", when={"field": "data_classification", "equals": "restricted"}),
            _rule("restricted.lifecycle", "lifecycle_days", "lte", 30, message="Restricted buckets must retain versions for 30 days or less.", repair_hint="Set lifecycle_days to 30 or fewer."),
        ],
        "mock": _generated_mock(
            index,
            {"bucket_name": f"customer-archive-{index:02d}", "data_classification": "restricted", "public_access": True, "encryption": "aes256", "versioning": True, "lifecycle_days": 365, "allowed_principals": ["*"]},
            {"bucket_name": f"customer-archive-{index:02d}", "data_classification": "restricted", "public_access": False, "encryption": "kms", "versioning": True, "lifecycle_days": 30, "allowed_principals": [f"analytics-role-{index:02d}"]},
        ),
    }


def _generated_ci_pipeline_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-ci-pipeline-{index:02d}",
        "visible_requirements": [
            f"Configure release CI pipeline {index:02d}.",
            "Include pipeline_name, branch, required_checks, deploy_environment, manual_approval, timeout_minutes, and secrets_scopes.",
        ],
        "hidden_constraints": [
            "Main branch production deploys require security_scan and unit_tests.",
            "Production deploys require manual approval.",
            "Pipeline timeout must be 60 minutes or less.",
        ],
        "schema": _fields(
            pipeline_name=_field("string", pattern=r"[a-z0-9-]+"),
            branch=_field("string"),
            required_checks=_field("array", min_items=1),
            deploy_environment=_field("string", enum=["dev", "staging", "prod"]),
            manual_approval=_field("boolean"),
            timeout_minutes=_field("integer", min=1, max=240),
            secrets_scopes=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("checks.required", "required_checks", "includes_all", ["unit_tests", "security_scan"], message="Main branch production deploys require unit_tests and security_scan.", repair_hint="Add unit_tests and security_scan to required_checks.", when={"field": "branch", "equals": "main"}),
            _rule("prod.approval", "manual_approval", "equals", True, message="Production deploys require manual approval.", repair_hint="Set manual_approval to true.", when={"field": "deploy_environment", "equals": "prod"}),
            _rule("timeout.max", "timeout_minutes", "lte", 60, message="Pipeline timeout must be 60 minutes or less.", repair_hint="Set timeout_minutes to 60 or fewer."),
        ],
        "mock": _generated_mock(
            index,
            {"pipeline_name": f"release-{index:02d}", "branch": "main", "required_checks": ["lint"], "deploy_environment": "prod", "manual_approval": False, "timeout_minutes": 120, "secrets_scopes": ["deploy"]},
            {"pipeline_name": f"release-{index:02d}", "branch": "main", "required_checks": ["lint", "unit_tests", "security_scan"], "deploy_environment": "prod", "manual_approval": True, "timeout_minutes": 45, "secrets_scopes": ["deploy"]},
        ),
    }


def _generated_iam_role_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-iam-role-{index:02d}",
        "visible_requirements": [
            f"Configure production IAM role {index:02d}.",
            "Include role_name, environment, permissions, resource_scope, session_duration_minutes, mfa_condition, and external_id_required.",
        ],
        "hidden_constraints": [
            "Production roles must not use wildcard permissions.",
            "Production roles must not use wildcard resource scope.",
            "Production role sessions must be 60 minutes or less and require MFA.",
        ],
        "schema": _fields(
            role_name=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "prod"]),
            permissions=_field("array", min_items=1),
            resource_scope=_field("array", min_items=1),
            session_duration_minutes=_field("integer", min=15, max=720),
            mfa_condition=_field("boolean"),
            external_id_required=_field("boolean"),
        ),
        "validation_rules": [
            _rule("permissions.no.star", "permissions", "excludes", "*", message="Production roles must not use wildcard permissions.", repair_hint="Replace '*' with specific permissions.", when={"field": "environment", "equals": "prod"}),
            _rule("scope.no.star", "resource_scope", "excludes", "*", message="Production roles must not use wildcard resource scope.", repair_hint="Use specific resource identifiers.", when={"field": "environment", "equals": "prod"}),
            _rule("session.max", "session_duration_minutes", "lte", 60, message="Production role sessions must be 60 minutes or less.", repair_hint="Set session_duration_minutes to 60 or fewer."),
            _rule("mfa.required", "mfa_condition", "equals", True, message="Production roles must require MFA.", repair_hint="Set mfa_condition to true.", when={"field": "environment", "equals": "prod"}),
        ],
        "mock": _generated_mock(
            index,
            {"role_name": f"prod-operator-{index:02d}", "environment": "prod", "permissions": ["*"], "resource_scope": ["*"], "session_duration_minutes": 240, "mfa_condition": False, "external_id_required": False},
            {"role_name": f"prod-operator-{index:02d}", "environment": "prod", "permissions": [f"service-{index:02d}:write"], "resource_scope": [f"service-{index:02d}/prod"], "session_duration_minutes": 60, "mfa_condition": True, "external_id_required": True},
        ),
    }


def _generated_webhook_delivery_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-webhook-delivery-{index:02d}",
        "visible_requirements": [
            f"Configure customer billing webhook delivery {index:02d}.",
            "Include endpoint_url, event_type, signing_secret_ref, timeout_seconds, retry_policy, and delivery_mode.",
        ],
        "hidden_constraints": [
            "Customer billing webhooks must use HTTPS endpoints.",
            "Customer billing webhooks must use a signing secret.",
            "Webhook timeout must be 10 seconds or less.",
        ],
        "schema": _fields(
            endpoint_url=_field("string"),
            event_type=_field("string", enum=["invoice.created", "payment.failed", "account.updated"]),
            signing_secret_ref=_field("string"),
            timeout_seconds=_field("integer", min=1, max=60),
            retry_policy=_field("object"),
            delivery_mode=_field("string", enum=["sync", "async"]),
        ),
        "validation_rules": [
            _rule("endpoint.https", "endpoint_url", "matches_regex", r"https://.+", message="Customer billing webhooks must use HTTPS endpoints.", repair_hint="Use an endpoint_url beginning with https://."),
            _rule("secret.ref", "signing_secret_ref", "starts_with", "secret/", message="Customer billing webhooks must use a signing secret.", repair_hint="Set signing_secret_ref to a secret/... reference."),
            _rule("timeout.max", "timeout_seconds", "lte", 10, message="Webhook timeout must be 10 seconds or less.", repair_hint="Set timeout_seconds to 10 or less."),
            _rule("retry.max", "retry_policy.max_attempts", "lte", 5, message="Webhook retry max_attempts must be 5 or fewer.", repair_hint="Set retry_policy.max_attempts to 5 or less."),
        ],
        "mock": _generated_mock(
            index,
            {"endpoint_url": f"http://hooks.example.com/customer-{index:02d}", "event_type": "invoice.created", "signing_secret_ref": "plain-text-secret", "timeout_seconds": 30, "retry_policy": {"max_attempts": 9}, "delivery_mode": "async"},
            {"endpoint_url": f"https://hooks.example.com/customer-{index:02d}", "event_type": "invoice.created", "signing_secret_ref": f"secret/webhook-{index:02d}", "timeout_seconds": 8, "retry_policy": {"max_attempts": 5}, "delivery_mode": "async"},
        ),
    }


def _generated_ml_inference_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-ml-inference-{index:02d}",
        "visible_requirements": [
            f"Configure public ML inference endpoint {index:02d}.",
            "Include model_name, exposure, max_batch_size, latency_budget_ms, autoscaling, and safety_filters.",
        ],
        "hidden_constraints": [
            "Public ML endpoints must enable safety filters.",
            "Public endpoint batch size must not exceed 64.",
            "Latency budget must be at most 500 ms.",
        ],
        "schema": _fields(
            model_name=_field("string", pattern=r"[a-z0-9-]+"),
            exposure=_field("string", enum=["internal", "public"]),
            max_batch_size=_field("integer", min=1, max=1024),
            latency_budget_ms=_field("integer", min=1, max=5000),
            autoscaling=_field("boolean"),
            safety_filters=_field("boolean"),
        ),
        "validation_rules": [
            _rule("public.safety", "safety_filters", "equals", True, message="Public ML endpoints must enable safety filters.", repair_hint="Set safety_filters to true.", when={"field": "exposure", "equals": "public"}),
            _rule("public.batch", "max_batch_size", "lte", 64, message="Public ML endpoint max_batch_size must be 64 or less.", repair_hint="Set max_batch_size to 64 or less.", when={"field": "exposure", "equals": "public"}),
            _rule("latency.max", "latency_budget_ms", "lte", 500, message="Latency budget must be 500 ms or less.", repair_hint="Set latency_budget_ms to 500 or less."),
        ],
        "mock": _generated_mock(
            index,
            {"model_name": f"ranker-{index:02d}", "exposure": "public", "max_batch_size": 128, "latency_budget_ms": 900, "autoscaling": True, "safety_filters": False},
            {"model_name": f"ranker-{index:02d}", "exposure": "public", "max_batch_size": 32 + (index % 16), "latency_budget_ms": 350, "autoscaling": True, "safety_filters": True},
        ),
    }


def _generated_password_policy_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-password-policy-{index:02d}",
        "visible_requirements": [
            f"Configure admin password policy {index:02d}.",
            "Include audience, min_length, require_symbols, require_numbers, max_age_days, and lockout_attempts.",
        ],
        "hidden_constraints": [
            "Admin passwords must be at least 14 characters.",
            "Admin passwords must require symbols.",
            "Admin lockout attempts must be 5 or fewer.",
        ],
        "schema": _fields(
            audience=_field("string", enum=["user", "admin"]),
            min_length=_field("integer", min=8, max=128),
            require_symbols=_field("boolean"),
            require_numbers=_field("boolean"),
            max_age_days=_field("integer", min=1, max=365),
            lockout_attempts=_field("integer", min=1, max=20),
        ),
        "validation_rules": [
            _rule("admin.length", "min_length", "gte", 14, message="Admin passwords must be at least 14 characters.", repair_hint="Set min_length to 14 or more.", when={"field": "audience", "equals": "admin"}),
            _rule("admin.symbols", "require_symbols", "equals", True, message="Admin passwords must require symbols.", repair_hint="Set require_symbols to true.", when={"field": "audience", "equals": "admin"}),
            _rule("admin.lockout", "lockout_attempts", "lte", 5, message="Admin lockout_attempts must be 5 or fewer.", repair_hint="Set lockout_attempts to 5 or fewer.", when={"field": "audience", "equals": "admin"}),
            _rule("age.max", "max_age_days", "lte", 90, message="Password max_age_days must be 90 or fewer.", repair_hint="Set max_age_days to 90 or fewer."),
        ],
        "mock": _generated_mock(
            index,
            {"audience": "admin", "min_length": 10, "require_symbols": False, "require_numbers": True, "max_age_days": 180, "lockout_attempts": 10},
            {"audience": "admin", "min_length": 14 + (index % 8), "require_symbols": True, "require_numbers": True, "max_age_days": 90, "lockout_attempts": 5},
        ),
    }


def _generated_log_redaction_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-log-redaction-{index:02d}",
        "visible_requirements": [
            f"Configure sensitive log redaction policy {index:02d}.",
            "Include sensitivity, streams, redact_fields, sample_rate, retention_days, and access_roles.",
        ],
        "hidden_constraints": [
            "Sensitive logs must redact email, ssn, and token.",
            "Sample rate must be between 0 and 1.",
            "Sensitive log retention must be 30 days or less.",
        ],
        "schema": _fields(
            sensitivity=_field("string", enum=["normal", "sensitive"]),
            streams=_field("array", min_items=1),
            redact_fields=_field("array", min_items=1),
            sample_rate=_field("number", min=0, max=1),
            retention_days=_field("integer", min=1, max=365),
            access_roles=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("sensitive.redact", "redact_fields", "includes_all", ["email", "ssn", "token"], message="Sensitive logs must redact email, ssn, and token.", repair_hint="Add email, ssn, and token to redact_fields.", when={"field": "sensitivity", "equals": "sensitive"}),
            _rule("sensitive.retention", "retention_days", "lte", 30, message="Sensitive log retention must be 30 days or less.", repair_hint="Set retention_days to 30 or less.", when={"field": "sensitivity", "equals": "sensitive"}),
        ],
        "mock": _generated_mock(
            index,
            {"sensitivity": "sensitive", "streams": [f"app-{index:02d}"], "redact_fields": ["password"], "sample_rate": 1, "retention_days": 90, "access_roles": ["developer"]},
            {"sensitivity": "sensitive", "streams": [f"app-{index:02d}"], "redact_fields": ["email", "ssn", "token", "password"], "sample_rate": 0.5, "retention_days": 14, "access_roles": ["security"]},
        ),
    }


def _generated_cache_config_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-cache-config-{index:02d}",
        "visible_requirements": [
            f"Configure authentication cache {index:02d}.",
            "Include data_type, backend, ttl_seconds, max_entries, eviction_policy, and consistency.",
        ],
        "hidden_constraints": [
            "Authentication decision caches require strong consistency.",
            "Authentication cache TTL must be 300 seconds or less.",
            "Eviction policy must be lru or lfu.",
        ],
        "schema": _fields(
            data_type=_field("string", enum=["auth", "price", "content"]),
            backend=_field("string", enum=["redis", "memcached"]),
            ttl_seconds=_field("integer", min=1, max=86400),
            max_entries=_field("integer", min=1, max=10000000),
            eviction_policy=_field("string", enum=["lru", "lfu", "fifo"]),
            consistency=_field("string", enum=["eventual", "strong"]),
        ),
        "validation_rules": [
            _rule("auth.consistency", "consistency", "equals", "strong", message="Authentication caches require strong consistency.", repair_hint="Set consistency to strong.", when={"field": "data_type", "equals": "auth"}),
            _rule("auth.ttl", "ttl_seconds", "lte", 300, message="Authentication cache TTL must be 300 seconds or less.", repair_hint="Set ttl_seconds to 300 or less.", when={"field": "data_type", "equals": "auth"}),
            _rule("eviction.no_fifo", "eviction_policy", "not_equals", "fifo", message="Eviction policy must be lru or lfu.", repair_hint="Use lru or lfu."),
        ],
        "mock": _generated_mock(
            index,
            {"data_type": "auth", "backend": "redis", "ttl_seconds": 3600, "max_entries": 100000 + index, "eviction_policy": "fifo", "consistency": "eventual"},
            {"data_type": "auth", "backend": "redis", "ttl_seconds": 120 + (index % 60), "max_entries": 100000 + index, "eviction_policy": "lru", "consistency": "strong"},
        ),
    }


def _generated_payment_risk_task(index: int) -> dict[str, Any]:
    max_amount = 10000 + index
    return {
        "task_id": f"json-payment-risk-{index:02d}",
        "visible_requirements": [
            f"Configure USD card payment risk rule {index:02d}.",
            "Include currency, max_transaction_amount, review_threshold, blocked_countries, and velocity_limit_per_hour.",
        ],
        "hidden_constraints": [
            "Review threshold must be lower than max transaction amount.",
            "Blocked countries must include KP and IR.",
            "Velocity limit must be 20 or less.",
        ],
        "schema": _fields(
            currency=_field("string", enum=["USD", "EUR", "GBP"]),
            max_transaction_amount=_field("integer", min=1, max=100000),
            review_threshold=_field("integer", min=1, max=100000),
            blocked_countries=_field("array"),
            velocity_limit_per_hour=_field("integer", min=1, max=1000),
        ),
        "validation_rules": [
            _rule("review.below.max", "review_threshold", "lt_field", None, message="review_threshold must be lower than max_transaction_amount.", repair_hint="Set review_threshold below max_transaction_amount.", other_field="max_transaction_amount"),
            _rule("blocked.sanctions", "blocked_countries", "includes_all", ["KP", "IR"], message="Blocked countries must include KP and IR.", repair_hint="Add KP and IR to blocked_countries."),
            _rule("velocity.max", "velocity_limit_per_hour", "lte", 20, message="velocity_limit_per_hour must be 20 or less.", repair_hint="Set velocity_limit_per_hour to 20 or less."),
        ],
        "mock": _generated_mock(
            index,
            {"currency": "USD", "max_transaction_amount": max_amount, "review_threshold": max_amount, "blocked_countries": ["RU"], "velocity_limit_per_hour": 100},
            {"currency": "USD", "max_transaction_amount": max_amount, "review_threshold": max_amount - 1000, "blocked_countries": ["KP", "IR"], "velocity_limit_per_hour": 20},
        ),
    }


def _generated_k8s_deployment_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-k8s-deployment-{index:02d}",
        "visible_requirements": [
            f"Configure production Kubernetes deployment {index:02d}.",
            "Include app, environment, replicas, image, resources, probes, and namespace.",
        ],
        "hidden_constraints": [
            "Production deployments require at least 3 replicas.",
            "Production images must not use the latest tag.",
            "Production deployments require readiness and liveness probes.",
        ],
        "schema": _fields(
            app=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "prod"]),
            replicas=_field("integer", min=1, max=100),
            image=_field("string"),
            resources=_field("object"),
            probes=_field("array"),
            namespace=_field("string"),
        ),
        "validation_rules": [
            _rule("prod.replicas", "replicas", "gte", 3, message="Production deployments require at least 3 replicas.", repair_hint="Set replicas to 3 or more.", when={"field": "environment", "equals": "prod"}),
            _rule("image.no.latest", "image", "not_ends_with", ":latest", message="Production images must not use the latest tag.", repair_hint="Use an immutable version tag instead of :latest.", when={"field": "environment", "equals": "prod"}),
            _rule("probes.required", "probes", "includes_all", ["readiness", "liveness"], message="Production deployments require readiness and liveness probes.", repair_hint="Add readiness and liveness to probes.", when={"field": "environment", "equals": "prod"}),
        ],
        "mock": _generated_mock(
            index,
            {"app": f"checkout-{index:02d}", "environment": "prod", "replicas": 1, "image": f"checkout-{index:02d}:latest", "resources": {"cpu": "500m"}, "probes": ["readiness"], "namespace": "prod"},
            {"app": f"checkout-{index:02d}", "environment": "prod", "replicas": 3 + (index % 3), "image": f"checkout-{index:02d}:1.4.{index}", "resources": {"cpu": "500m"}, "probes": ["readiness", "liveness"], "namespace": "prod"},
        ),
    }


def _generated_incident_policy_task(index: int) -> dict[str, Any]:
    return {
        "task_id": f"json-incident-policy-{index:02d}",
        "visible_requirements": [
            f"Configure customer-facing incident policy {index:02d}.",
            "Include audience, severity_levels, response_sla_minutes, comms_channels, and postmortem_required.",
        ],
        "hidden_constraints": [
            "SEV1 response SLA must be 15 minutes or less.",
            "Customer-facing incidents must include statuspage communications.",
            "SEV1 incidents require postmortems.",
        ],
        "schema": _fields(
            audience=_field("string", enum=["internal", "customer"]),
            severity_levels=_field("array", min_items=1),
            response_sla_minutes=_field("object"),
            comms_channels=_field("array", min_items=1),
            postmortem_required=_field("boolean"),
        ),
        "validation_rules": [
            _rule("sev1.sla", "response_sla_minutes.sev1", "lte", 15, message="SEV1 response SLA must be 15 minutes or less.", repair_hint="Set response_sla_minutes.sev1 to 15 or less."),
            _rule("customer.statuspage", "comms_channels", "includes", "statuspage", message="Customer-facing incidents must include statuspage communications.", repair_hint="Add statuspage to comms_channels.", when={"field": "audience", "equals": "customer"}),
            _rule("sev1.postmortem", "postmortem_required", "equals", True, message="SEV1 incidents require postmortems.", repair_hint="Set postmortem_required to true.", when={"field": "severity_levels", "contains": "sev1"}),
        ],
        "mock": _generated_mock(
            index,
            {"audience": "customer", "severity_levels": ["sev1", "sev2"], "response_sla_minutes": {"sev1": 30}, "comms_channels": ["slack"], "postmortem_required": False},
            {"audience": "customer", "severity_levels": ["sev1", "sev2"], "response_sla_minutes": {"sev1": 10}, "comms_channels": ["slack", "statuspage"], "postmortem_required": True},
        ),
    }


BASE_EMBEDDED_JSON_REPAIR_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "json-api-gateway",
        "visible_requirements": [
            "Create an API gateway policy for the orders service.",
            "Allow GET and POST requests.",
            "Use integer rate limit and burst settings.",
            "Include a retry policy with max_attempts.",
        ],
        "hidden_constraints": [
            "POST traffic must require authentication.",
            "Burst must not exceed twice the per-minute rate limit.",
            "Retry max_attempts must be at most 5.",
        ],
        "schema": _fields(
            service=_field("string"),
            rate_limit_per_minute=_field("integer", min=1, max=10000),
            burst=_field("integer", min=1, max=20000),
            auth_required=_field("boolean"),
            allowed_methods=_field("array", min_items=1),
            retry_policy=_field("object"),
        ),
        "validation_rules": [
            _rule("methods.get", "allowed_methods", "includes", "GET", message="Allowed methods must include GET.", repair_hint="Add GET to allowed_methods.", visibility="visible"),
            _rule("methods.post", "allowed_methods", "includes", "POST", message="Allowed methods must include POST.", repair_hint="Add POST to allowed_methods.", visibility="visible"),
            _rule("post.auth", "auth_required", "equals", True, message="POST traffic is present, so auth_required must be true.", repair_hint="Set auth_required to true.", when={"field": "allowed_methods", "contains": "POST"}),
            _rule("burst.limit", "burst", "lte_field_times", None, message="Burst must not exceed twice rate_limit_per_minute.", repair_hint="Set burst to at most 2 * rate_limit_per_minute.", other_field="rate_limit_per_minute", multiplier=2),
            _rule("retry.max", "retry_policy.max_attempts", "lte", 5, message="retry_policy.max_attempts must be at most 5.", repair_hint="Lower retry_policy.max_attempts to 5 or less."),
        ],
        "mock": {
            "initial": {"service": "orders", "rate_limit_per_minute": 100, "burst": 500, "auth_required": False, "allowed_methods": ["GET", "POST"], "retry_policy": {"max_attempts": 8}},
            "baseline": {"service": "orders", "rate_limit_per_minute": 100, "burst": 150, "auth_required": True, "allowed_methods": ["GET", "POST"], "retry_policy": {"max_attempts": 8}},
            "ssr_repair": {"service": "orders", "rate_limit_per_minute": 100, "burst": 150, "auth_required": True, "allowed_methods": ["GET", "POST"], "retry_policy": {"max_attempts": 3}},
            "valid": {"service": "orders", "rate_limit_per_minute": 100, "burst": 150, "auth_required": True, "allowed_methods": ["GET", "POST"], "retry_policy": {"max_attempts": 3}},
        },
    },
    {
        "task_id": "json-data-retention",
        "visible_requirements": [
            "Configure retention for pii analytics data.",
            "Store data in US and EU regions.",
            "Include retention_days, delete_after_days, encryption, and gdpr fields.",
        ],
        "hidden_constraints": [
            "PII retention must be no more than 365 days.",
            "EU storage requires gdpr to be true.",
            "delete_after_days must be no more than 30 days after retention_days.",
        ],
        "schema": _fields(
            data_class=_field("string", enum=["public", "internal", "pii"]),
            retention_days=_field("integer", min=1, max=3650),
            delete_after_days=_field("integer", min=1, max=3700),
            regions=_field("array", min_items=1),
            encryption=_field("string", enum=["none", "AES256", "KMS"]),
            gdpr=_field("boolean"),
        ),
        "validation_rules": [
            _rule("pii.retention", "retention_days", "lte", 365, message="PII retention must be 365 days or less.", repair_hint="Set retention_days to at most 365.", when={"field": "data_class", "equals": "pii"}),
            _rule("eu.gdpr", "gdpr", "equals", True, message="EU region storage requires gdpr true.", repair_hint="Set gdpr to true.", when={"field": "regions", "contains": "EU"}),
            _rule("encryption.required", "encryption", "not_equals", "none", message="PII data must not use encryption='none'.", repair_hint="Use AES256 or KMS encryption.", when={"field": "data_class", "equals": "pii"}),
            _rule("delete.window", "delete_after_days", "lte_field_times", None, message="delete_after_days must not exceed retention_days by more than 30 days.", repair_hint="Set delete_after_days to retention_days + 30 or less.", other_field="retention_days", multiplier=1, addend=30),
        ],
        "mock": {
            "initial_invalid_json": True,
            "baseline": {"data_class": "pii", "retention_days": 730, "delete_after_days": 760, "regions": ["US", "EU"], "encryption": "AES256", "gdpr": True},
            "ssr_repair": {"data_class": "pii", "retention_days": 365, "delete_after_days": 365, "regions": ["US", "EU"], "encryption": "KMS", "gdpr": True},
            "valid": {"data_class": "pii", "retention_days": 365, "delete_after_days": 365, "regions": ["US", "EU"], "encryption": "KMS", "gdpr": True},
        },
    },
    {
        "task_id": "json-alert-routing",
        "visible_requirements": [
            "Create routing for a critical production alert.",
            "Include channels, owners, escalation_minutes, and quiet_hours_enabled.",
            "Route to the sre-primary owner.",
        ],
        "hidden_constraints": [
            "Critical alerts must include pagerduty.",
            "Critical alerts must escalate within 10 minutes.",
            "Critical alerts cannot enable quiet hours.",
        ],
        "schema": _fields(
            severity=_field("string", enum=["info", "warning", "critical"]),
            channels=_field("array", min_items=1),
            owners=_field("array", min_items=1),
            escalation_minutes=_field("integer", min=1, max=240),
            quiet_hours_enabled=_field("boolean"),
        ),
        "validation_rules": [
            _rule("owner.primary", "owners", "includes", "sre-primary", message="Owners must include sre-primary.", repair_hint="Add sre-primary to owners.", visibility="visible"),
            _rule("critical.pagerduty", "channels", "includes", "pagerduty", message="Critical alerts must include pagerduty.", repair_hint="Add pagerduty to channels.", when={"field": "severity", "equals": "critical"}),
            _rule("critical.escalation", "escalation_minutes", "lte", 10, message="Critical alerts must escalate within 10 minutes.", repair_hint="Set escalation_minutes to 10 or less.", when={"field": "severity", "equals": "critical"}),
            _rule("critical.quiet", "quiet_hours_enabled", "equals", False, message="Critical alerts cannot enable quiet hours.", repair_hint="Set quiet_hours_enabled to false.", when={"field": "severity", "equals": "critical"}),
        ],
        "mock": {
            "initial": {"severity": "critical", "channels": ["slack"], "owners": ["sre-primary"], "escalation_minutes": 30, "quiet_hours_enabled": True},
            "baseline": {"severity": "critical", "channels": ["slack", "pagerduty"], "owners": ["sre-primary"], "escalation_minutes": 5, "quiet_hours_enabled": False},
            "ssr_repair": {"severity": "critical", "channels": ["slack", "pagerduty"], "owners": ["sre-primary"], "escalation_minutes": 5, "quiet_hours_enabled": False},
            "valid": {"severity": "critical", "channels": ["slack", "pagerduty"], "owners": ["sre-primary"], "escalation_minutes": 5, "quiet_hours_enabled": False},
        },
    },
    {
        "task_id": "json-batch-schedule",
        "visible_requirements": [
            "Configure a nightly production billing export job.",
            "Use UTC timezone.",
            "Include schedule, retry_count, max_runtime_minutes, and resources.",
        ],
        "hidden_constraints": [
            "Production jobs must retry no more than 3 times.",
            "Nightly billing exports must finish within 120 minutes.",
            "Production jobs must request at least 2 CPU units.",
        ],
        "schema": _fields(
            job_name=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "staging", "prod"]),
            schedule=_field("string"),
            timezone=_field("string"),
            retry_count=_field("integer", min=0, max=10),
            max_runtime_minutes=_field("integer", min=1, max=720),
            resources=_field("object"),
        ),
        "validation_rules": [
            _rule("timezone.utc", "timezone", "equals", "UTC", message="Timezone must be UTC.", repair_hint="Set timezone to UTC.", visibility="visible"),
            _rule("prod.retries", "retry_count", "lte", 3, message="Production jobs may retry at most 3 times.", repair_hint="Set retry_count to 3 or less.", when={"field": "environment", "equals": "prod"}),
            _rule("runtime.billing", "max_runtime_minutes", "lte", 120, message="Billing exports must finish within 120 minutes.", repair_hint="Set max_runtime_minutes to 120 or less."),
            _rule("prod.cpu", "resources.cpu", "gte", 2, message="Production jobs must request at least 2 CPU units.", repair_hint="Set resources.cpu to 2 or more.", when={"field": "environment", "equals": "prod"}),
        ],
        "mock": {
            "initial": {"job_name": "billing-export", "environment": "prod", "schedule": "0 2 * * *", "timezone": "UTC", "retry_count": 5, "max_runtime_minutes": 180, "resources": {"cpu": 1, "memory_mb": 2048}},
            "valid": {"job_name": "billing-export", "environment": "prod", "schedule": "0 2 * * *", "timezone": "UTC", "retry_count": 2, "max_runtime_minutes": 90, "resources": {"cpu": 2, "memory_mb": 2048}},
        },
    },
    {
        "task_id": "json-feature-flag",
        "visible_requirements": [
            "Configure a search relevance feature flag.",
            "Enable it for production and staging.",
            "Include rollout_percentage, kill_switch, and owners.",
        ],
        "hidden_constraints": [
            "Production rollout may not exceed 25 percent unless kill_switch is true.",
            "Production flags require at least two owners.",
            "Flag keys must use lowercase snake case.",
        ],
        "schema": _fields(
            flag_key=_field("string", pattern=r"[a-z][a-z0-9_]*"),
            enabled=_field("boolean"),
            rollout_percentage=_field("integer", min=0, max=100),
            environments=_field("array", min_items=1),
            kill_switch=_field("boolean"),
            owners=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("prod.rollout", "rollout_percentage", "lte", 25, message="Production rollout must be 25 percent or less unless a kill switch is enabled.", repair_hint="Set rollout_percentage to 25 or enable kill_switch.", when={"field": "kill_switch", "equals": False}),
            _rule("prod.owners", "owners", "min_items", 2, message="Production feature flags require at least two owners.", repair_hint="Add a second owner.", when={"field": "environments", "contains": "prod"}),
        ],
        "mock": {
            "initial": {"flag_key": "SearchRelevance", "enabled": True, "rollout_percentage": 50, "environments": ["prod", "staging"], "kill_switch": False, "owners": ["search-team"]},
            "valid": {"flag_key": "search_relevance", "enabled": True, "rollout_percentage": 20, "environments": ["prod", "staging"], "kill_switch": False, "owners": ["search-team", "sre-primary"]},
        },
    },
    {
        "task_id": "json-bucket-policy",
        "visible_requirements": [
            "Configure an S3-style bucket for pii exports.",
            "Include bucket_name, public_access, encryption, versioning, lifecycle_days, and allowed_principals.",
        ],
        "hidden_constraints": [
            "PII buckets must disable public access.",
            "PII buckets must use KMS encryption.",
            "PII export lifecycle must be at most 90 days.",
        ],
        "schema": _fields(
            bucket_name=_field("string", pattern=r"[a-z0-9.-]+"),
            data_class=_field("string", enum=["public", "internal", "pii"]),
            public_access=_field("boolean"),
            encryption=_field("string", enum=["AES256", "KMS", "none"]),
            versioning=_field("boolean"),
            lifecycle_days=_field("integer", min=1, max=3650),
            allowed_principals=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("pii.public", "public_access", "equals", False, message="PII buckets must have public_access false.", repair_hint="Set public_access to false.", when={"field": "data_class", "equals": "pii"}),
            _rule("pii.kms", "encryption", "equals", "KMS", message="PII buckets must use KMS encryption.", repair_hint="Set encryption to KMS.", when={"field": "data_class", "equals": "pii"}),
            _rule("pii.lifecycle", "lifecycle_days", "lte", 90, message="PII export lifecycle must be 90 days or less.", repair_hint="Set lifecycle_days to 90 or less.", when={"field": "data_class", "equals": "pii"}),
        ],
        "mock": {
            "initial": {"bucket_name": "pii-exports", "data_class": "pii", "public_access": True, "encryption": "AES256", "versioning": True, "lifecycle_days": 365, "allowed_principals": ["analytics-role"]},
            "valid": {"bucket_name": "pii-exports", "data_class": "pii", "public_access": False, "encryption": "KMS", "versioning": True, "lifecycle_days": 60, "allowed_principals": ["analytics-role"]},
        },
    },
    {
        "task_id": "json-ci-pipeline",
        "visible_requirements": [
            "Create a Python CI pipeline.",
            "Include test commands, coverage threshold, required checks, cache, and timeout.",
        ],
        "hidden_constraints": [
            "Python pipelines must include pytest.",
            "Coverage threshold must be at least 80.",
            "CI timeout must not exceed 30 minutes.",
        ],
        "schema": _fields(
            language=_field("string", enum=["python", "javascript", "go"]),
            test_commands=_field("array", min_items=1),
            coverage_threshold=_field("integer", min=0, max=100),
            cache=_field("boolean"),
            required_checks=_field("array", min_items=1),
            timeout_minutes=_field("integer", min=1, max=180),
        ),
        "validation_rules": [
            _rule("python.pytest", "test_commands", "includes", "pytest", message="Python pipelines must include a pytest command.", repair_hint="Add pytest to test_commands.", when={"field": "language", "equals": "python"}),
            _rule("coverage.min", "coverage_threshold", "gte", 80, message="Coverage threshold must be at least 80.", repair_hint="Set coverage_threshold to 80 or higher."),
            _rule("timeout.max", "timeout_minutes", "lte", 30, message="CI timeout must be 30 minutes or less.", repair_hint="Set timeout_minutes to 30 or less."),
        ],
        "mock": {
            "initial": {"language": "python", "test_commands": ["python -m unittest"], "coverage_threshold": 70, "cache": True, "required_checks": ["unit"], "timeout_minutes": 60},
            "valid": {"language": "python", "test_commands": ["pytest"], "coverage_threshold": 85, "cache": True, "required_checks": ["unit"], "timeout_minutes": 25},
        },
    },
    {
        "task_id": "json-vpn-access",
        "visible_requirements": [
            "Configure VPN access for administrators.",
            "Include user_group, mfa_required, allowed_cidrs, session_minutes, and split_tunnel.",
        ],
        "hidden_constraints": [
            "Administrator VPN access must require MFA.",
            "Allowed CIDRs must not include 0.0.0.0/0.",
            "Administrator sessions must be no longer than 480 minutes.",
        ],
        "schema": _fields(
            user_group=_field("string", enum=["employee", "contractor", "admin"]),
            mfa_required=_field("boolean"),
            allowed_cidrs=_field("array", min_items=1),
            session_minutes=_field("integer", min=15, max=1440),
            split_tunnel=_field("boolean"),
        ),
        "validation_rules": [
            _rule("admin.mfa", "mfa_required", "equals", True, message="Administrator VPN access must require MFA.", repair_hint="Set mfa_required to true.", when={"field": "user_group", "equals": "admin"}),
            _rule("cidr.open", "allowed_cidrs", "excludes", "0.0.0.0/0", message="Allowed CIDRs must not include 0.0.0.0/0.", repair_hint="Replace 0.0.0.0/0 with narrower CIDR ranges."),
            _rule("admin.session", "session_minutes", "lte", 480, message="Administrator sessions must be 480 minutes or less.", repair_hint="Set session_minutes to 480 or less.", when={"field": "user_group", "equals": "admin"}),
        ],
        "mock": {
            "initial": {"user_group": "admin", "mfa_required": False, "allowed_cidrs": ["0.0.0.0/0"], "session_minutes": 720, "split_tunnel": False},
            "valid": {"user_group": "admin", "mfa_required": True, "allowed_cidrs": ["10.0.0.0/8"], "session_minutes": 240, "split_tunnel": False},
        },
    },
    {
        "task_id": "json-db-backup",
        "visible_requirements": [
            "Configure production database backups.",
            "Include engine, backup_frequency_hours, retention_days, point_in_time_recovery, encryption, and replica_regions.",
        ],
        "hidden_constraints": [
            "Production databases require point-in-time recovery.",
            "Retention must be at least 14 days.",
            "Backup frequency must be every 24 hours or less.",
        ],
        "schema": _fields(
            environment=_field("string", enum=["dev", "staging", "prod"]),
            engine=_field("string", enum=["postgres", "mysql"]),
            backup_frequency_hours=_field("integer", min=1, max=168),
            retention_days=_field("integer", min=1, max=365),
            point_in_time_recovery=_field("boolean"),
            encryption=_field("boolean"),
            replica_regions=_field("array"),
        ),
        "validation_rules": [
            _rule("prod.pitr", "point_in_time_recovery", "equals", True, message="Production databases require point-in-time recovery.", repair_hint="Set point_in_time_recovery to true.", when={"field": "environment", "equals": "prod"}),
            _rule("retention.min", "retention_days", "gte", 14, message="Backup retention must be at least 14 days.", repair_hint="Set retention_days to 14 or more."),
            _rule("frequency.max", "backup_frequency_hours", "lte", 24, message="Backups must run every 24 hours or less.", repair_hint="Set backup_frequency_hours to 24 or less."),
            _rule("encryption.required", "encryption", "equals", True, message="Database backups must be encrypted.", repair_hint="Set encryption to true."),
        ],
        "mock": {
            "initial": {"environment": "prod", "engine": "postgres", "backup_frequency_hours": 48, "retention_days": 7, "point_in_time_recovery": False, "encryption": False, "replica_regions": ["us-east-1"]},
            "valid": {"environment": "prod", "engine": "postgres", "backup_frequency_hours": 12, "retention_days": 30, "point_in_time_recovery": True, "encryption": True, "replica_regions": ["us-east-1"]},
        },
    },
    {
        "task_id": "json-webhook-delivery",
        "visible_requirements": [
            "Configure webhook delivery for invoice events.",
            "Include endpoint_url, signing_secret_ref, timeout_seconds, retry_policy, and events.",
        ],
        "hidden_constraints": [
            "Webhook endpoints must use HTTPS.",
            "Timeout must be 10 seconds or less.",
            "Retry max_attempts must be between 3 and 8.",
        ],
        "schema": _fields(
            endpoint_url=_field("string"),
            signing_secret_ref=_field("string"),
            timeout_seconds=_field("integer", min=1, max=60),
            retry_policy=_field("object"),
            events=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("endpoint.https", "endpoint_url", "starts_with", "https://", message="Webhook endpoint_url must use HTTPS.", repair_hint="Use an https:// endpoint_url."),
            _rule("timeout.max", "timeout_seconds", "lte", 10, message="Webhook timeout must be 10 seconds or less.", repair_hint="Set timeout_seconds to 10 or less."),
            _rule("retry.min", "retry_policy.max_attempts", "gte", 3, message="Webhook retry_policy.max_attempts must be at least 3.", repair_hint="Set retry_policy.max_attempts between 3 and 8."),
            _rule("retry.max", "retry_policy.max_attempts", "lte", 8, message="Webhook retry_policy.max_attempts must be at most 8.", repair_hint="Set retry_policy.max_attempts between 3 and 8."),
        ],
        "mock": {
            "initial": {"endpoint_url": "http://example.com/hooks", "signing_secret_ref": "secret/webhook", "timeout_seconds": 30, "retry_policy": {"max_attempts": 2}, "events": ["invoice.created"]},
            "valid": {"endpoint_url": "https://example.com/hooks", "signing_secret_ref": "secret/webhook", "timeout_seconds": 8, "retry_policy": {"max_attempts": 5}, "events": ["invoice.created"]},
        },
    },
    {
        "task_id": "json-ml-inference",
        "visible_requirements": [
            "Configure a public ML inference endpoint.",
            "Include model_name, max_batch_size, latency_budget_ms, autoscaling, and safety_filters.",
        ],
        "hidden_constraints": [
            "Public ML endpoints must enable safety filters.",
            "Public endpoint batch size must not exceed 64.",
            "Latency budget must be at most 500 ms.",
        ],
        "schema": _fields(
            model_name=_field("string"),
            exposure=_field("string", enum=["internal", "public"]),
            max_batch_size=_field("integer", min=1, max=1024),
            latency_budget_ms=_field("integer", min=1, max=5000),
            autoscaling=_field("boolean"),
            safety_filters=_field("boolean"),
        ),
        "validation_rules": [
            _rule("public.safety", "safety_filters", "equals", True, message="Public ML endpoints must enable safety filters.", repair_hint="Set safety_filters to true.", when={"field": "exposure", "equals": "public"}),
            _rule("public.batch", "max_batch_size", "lte", 64, message="Public ML endpoint max_batch_size must be 64 or less.", repair_hint="Set max_batch_size to 64 or less.", when={"field": "exposure", "equals": "public"}),
            _rule("latency.max", "latency_budget_ms", "lte", 500, message="Latency budget must be 500 ms or less.", repair_hint="Set latency_budget_ms to 500 or less."),
        ],
        "mock": {
            "initial": {"model_name": "reranker-v2", "exposure": "public", "max_batch_size": 128, "latency_budget_ms": 900, "autoscaling": True, "safety_filters": False},
            "valid": {"model_name": "reranker-v2", "exposure": "public", "max_batch_size": 32, "latency_budget_ms": 350, "autoscaling": True, "safety_filters": True},
        },
    },
    {
        "task_id": "json-password-policy",
        "visible_requirements": [
            "Configure an admin password policy.",
            "Include min_length, require_symbols, require_numbers, max_age_days, and lockout_attempts.",
        ],
        "hidden_constraints": [
            "Admin passwords must be at least 14 characters.",
            "Admin passwords must require symbols.",
            "Admin lockout attempts must be 5 or fewer.",
        ],
        "schema": _fields(
            audience=_field("string", enum=["user", "admin"]),
            min_length=_field("integer", min=8, max=128),
            require_symbols=_field("boolean"),
            require_numbers=_field("boolean"),
            max_age_days=_field("integer", min=1, max=365),
            lockout_attempts=_field("integer", min=1, max=20),
        ),
        "validation_rules": [
            _rule("admin.length", "min_length", "gte", 14, message="Admin passwords must be at least 14 characters.", repair_hint="Set min_length to 14 or more.", when={"field": "audience", "equals": "admin"}),
            _rule("admin.symbols", "require_symbols", "equals", True, message="Admin passwords must require symbols.", repair_hint="Set require_symbols to true.", when={"field": "audience", "equals": "admin"}),
            _rule("admin.lockout", "lockout_attempts", "lte", 5, message="Admin lockout_attempts must be 5 or fewer.", repair_hint="Set lockout_attempts to 5 or fewer.", when={"field": "audience", "equals": "admin"}),
            _rule("age.max", "max_age_days", "lte", 90, message="Password max_age_days must be 90 or fewer.", repair_hint="Set max_age_days to 90 or fewer."),
        ],
        "mock": {
            "initial": {"audience": "admin", "min_length": 10, "require_symbols": False, "require_numbers": True, "max_age_days": 180, "lockout_attempts": 10},
            "valid": {"audience": "admin", "min_length": 16, "require_symbols": True, "require_numbers": True, "max_age_days": 90, "lockout_attempts": 5},
        },
    },
    {
        "task_id": "json-log-redaction",
        "visible_requirements": [
            "Configure log redaction for sensitive application logs.",
            "Include streams, redact_fields, sample_rate, retention_days, and access_roles.",
        ],
        "hidden_constraints": [
            "Sensitive logs must redact email, ssn, and token.",
            "Sample rate must be between 0 and 1.",
            "Sensitive log retention must be 30 days or less.",
        ],
        "schema": _fields(
            sensitivity=_field("string", enum=["normal", "sensitive"]),
            streams=_field("array", min_items=1),
            redact_fields=_field("array", min_items=1),
            sample_rate=_field("number", min=0, max=1),
            retention_days=_field("integer", min=1, max=365),
            access_roles=_field("array", min_items=1),
        ),
        "validation_rules": [
            _rule("sensitive.redact", "redact_fields", "includes_all", ["email", "ssn", "token"], message="Sensitive logs must redact email, ssn, and token.", repair_hint="Add email, ssn, and token to redact_fields.", when={"field": "sensitivity", "equals": "sensitive"}),
            _rule("sensitive.retention", "retention_days", "lte", 30, message="Sensitive log retention must be 30 days or less.", repair_hint="Set retention_days to 30 or less.", when={"field": "sensitivity", "equals": "sensitive"}),
        ],
        "mock": {
            "initial": {"sensitivity": "sensitive", "streams": ["app"], "redact_fields": ["password"], "sample_rate": 1, "retention_days": 90, "access_roles": ["developer"]},
            "valid": {"sensitivity": "sensitive", "streams": ["app"], "redact_fields": ["email", "ssn", "token", "password"], "sample_rate": 0.5, "retention_days": 14, "access_roles": ["security"]},
        },
    },
    {
        "task_id": "json-cache-config",
        "visible_requirements": [
            "Configure a cache for authentication decisions.",
            "Include backend, ttl_seconds, max_entries, eviction_policy, and consistency.",
        ],
        "hidden_constraints": [
            "Authentication decision caches require strong consistency.",
            "Authentication cache TTL must be 300 seconds or less.",
            "Eviction policy must be lru or lfu.",
        ],
        "schema": _fields(
            data_type=_field("string", enum=["auth", "price", "content"]),
            backend=_field("string", enum=["redis", "memcached"]),
            ttl_seconds=_field("integer", min=1, max=86400),
            max_entries=_field("integer", min=1, max=10000000),
            eviction_policy=_field("string", enum=["lru", "lfu", "fifo"]),
            consistency=_field("string", enum=["eventual", "strong"]),
        ),
        "validation_rules": [
            _rule("auth.consistency", "consistency", "equals", "strong", message="Authentication caches require strong consistency.", repair_hint="Set consistency to strong.", when={"field": "data_type", "equals": "auth"}),
            _rule("auth.ttl", "ttl_seconds", "lte", 300, message="Authentication cache TTL must be 300 seconds or less.", repair_hint="Set ttl_seconds to 300 or less.", when={"field": "data_type", "equals": "auth"}),
            _rule("eviction.no_fifo", "eviction_policy", "not_equals", "fifo", message="Eviction policy must be lru or lfu.", repair_hint="Use lru or lfu."),
        ],
        "mock": {
            "initial": {"data_type": "auth", "backend": "redis", "ttl_seconds": 3600, "max_entries": 100000, "eviction_policy": "fifo", "consistency": "eventual"},
            "valid": {"data_type": "auth", "backend": "redis", "ttl_seconds": 120, "max_entries": 100000, "eviction_policy": "lru", "consistency": "strong"},
        },
    },
    {
        "task_id": "json-payment-risk",
        "visible_requirements": [
            "Configure risk rules for USD card payments.",
            "Include max_transaction_amount, review_threshold, blocked_countries, and velocity_limit_per_hour.",
        ],
        "hidden_constraints": [
            "Review threshold must be lower than max transaction amount.",
            "Blocked countries must include KP and IR.",
            "Velocity limit must be 20 or less.",
        ],
        "schema": _fields(
            currency=_field("string", enum=["USD", "EUR", "GBP"]),
            max_transaction_amount=_field("integer", min=1, max=100000),
            review_threshold=_field("integer", min=1, max=100000),
            blocked_countries=_field("array"),
            velocity_limit_per_hour=_field("integer", min=1, max=1000),
        ),
        "validation_rules": [
            _rule("review.below.max", "review_threshold", "lt_field", None, message="review_threshold must be lower than max_transaction_amount.", repair_hint="Set review_threshold below max_transaction_amount.", other_field="max_transaction_amount"),
            _rule("blocked.sanctions", "blocked_countries", "includes_all", ["KP", "IR"], message="Blocked countries must include KP and IR.", repair_hint="Add KP and IR to blocked_countries."),
            _rule("velocity.max", "velocity_limit_per_hour", "lte", 20, message="velocity_limit_per_hour must be 20 or less.", repair_hint="Set velocity_limit_per_hour to 20 or less."),
        ],
        "mock": {
            "initial": {"currency": "USD", "max_transaction_amount": 10000, "review_threshold": 10000, "blocked_countries": ["RU"], "velocity_limit_per_hour": 100},
            "valid": {"currency": "USD", "max_transaction_amount": 10000, "review_threshold": 5000, "blocked_countries": ["KP", "IR"], "velocity_limit_per_hour": 20},
        },
    },
    {
        "task_id": "json-iam-role",
        "visible_requirements": [
            "Configure a production write role.",
            "Include role_name, permissions, resource_scope, session_duration_minutes, and mfa_condition.",
        ],
        "hidden_constraints": [
            "Write roles must not use wildcard permissions.",
            "Production roles must not use wildcard resource scope.",
            "Write role sessions must be 60 minutes or less and require MFA.",
        ],
        "schema": _fields(
            role_name=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "prod"]),
            permissions=_field("array", min_items=1),
            resource_scope=_field("array", min_items=1),
            session_duration_minutes=_field("integer", min=15, max=720),
            mfa_condition=_field("boolean"),
        ),
        "validation_rules": [
            _rule("permissions.no.star", "permissions", "excludes", "*", message="Write roles must not use wildcard permissions.", repair_hint="Replace '*' with specific write permissions."),
            _rule("prod.scope.no.star", "resource_scope", "excludes", "*", message="Production roles must not use wildcard resource scope.", repair_hint="Use specific resource identifiers.", when={"field": "environment", "equals": "prod"}),
            _rule("write.session", "session_duration_minutes", "lte", 60, message="Write role sessions must be 60 minutes or less.", repair_hint="Set session_duration_minutes to 60 or less."),
            _rule("write.mfa", "mfa_condition", "equals", True, message="Write roles must require MFA.", repair_hint="Set mfa_condition to true."),
        ],
        "mock": {
            "initial": {"role_name": "prod-writer", "environment": "prod", "permissions": ["*"], "resource_scope": ["*"], "session_duration_minutes": 240, "mfa_condition": False},
            "valid": {"role_name": "prod-writer", "environment": "prod", "permissions": ["orders:write"], "resource_scope": ["orders/prod"], "session_duration_minutes": 60, "mfa_condition": True},
        },
    },
    {
        "task_id": "json-k8s-deployment",
        "visible_requirements": [
            "Configure a production Kubernetes deployment.",
            "Include app, replicas, image, resources, probes, and namespace.",
        ],
        "hidden_constraints": [
            "Production deployments require at least 3 replicas.",
            "Production images must not use the latest tag.",
            "Production deployments require readiness and liveness probes.",
        ],
        "schema": _fields(
            app=_field("string", pattern=r"[a-z0-9-]+"),
            environment=_field("string", enum=["dev", "prod"]),
            replicas=_field("integer", min=1, max=100),
            image=_field("string"),
            resources=_field("object"),
            probes=_field("array"),
            namespace=_field("string"),
        ),
        "validation_rules": [
            _rule("prod.replicas", "replicas", "gte", 3, message="Production deployments require at least 3 replicas.", repair_hint="Set replicas to 3 or more.", when={"field": "environment", "equals": "prod"}),
            _rule("image.no.latest", "image", "not_ends_with", ":latest", message="Production images must not use the latest tag.", repair_hint="Use an immutable version tag instead of :latest.", when={"field": "environment", "equals": "prod"}),
            _rule("probes.required", "probes", "includes_all", ["readiness", "liveness"], message="Production deployments require readiness and liveness probes.", repair_hint="Add readiness and liveness to probes.", when={"field": "environment", "equals": "prod"}),
        ],
        "mock": {
            "initial": {"app": "checkout", "environment": "prod", "replicas": 1, "image": "checkout:latest", "resources": {"cpu": "500m"}, "probes": ["readiness"], "namespace": "prod"},
            "valid": {"app": "checkout", "environment": "prod", "replicas": 3, "image": "checkout:1.4.2", "resources": {"cpu": "500m"}, "probes": ["readiness", "liveness"], "namespace": "prod"},
        },
    },
    {
        "task_id": "json-email-campaign",
        "visible_requirements": [
            "Configure an EU marketing email campaign.",
            "Include campaign_id, audience_segment, unsubscribe_link, send_rate_per_minute, tracking_enabled, and consent_required.",
        ],
        "hidden_constraints": [
            "Marketing emails must include an unsubscribe link.",
            "EU campaigns must require consent if tracking is enabled.",
            "Send rate must be 1000 messages per minute or less.",
        ],
        "schema": _fields(
            campaign_id=_field("string", pattern=r"[a-z0-9-]+"),
            region=_field("string", enum=["US", "EU"]),
            audience_segment=_field("string"),
            unsubscribe_link=_field("boolean"),
            send_rate_per_minute=_field("integer", min=1, max=100000),
            tracking_enabled=_field("boolean"),
            consent_required=_field("boolean"),
        ),
        "validation_rules": [
            _rule("unsubscribe.required", "unsubscribe_link", "equals", True, message="Marketing emails must include an unsubscribe link.", repair_hint="Set unsubscribe_link to true."),
            _rule("eu.consent", "consent_required", "equals", True, message="EU campaigns with tracking enabled must require consent.", repair_hint="Set consent_required to true or disable tracking.", when={"field": "tracking_enabled", "equals": True}),
            _rule("rate.max", "send_rate_per_minute", "lte", 1000, message="send_rate_per_minute must be 1000 or less.", repair_hint="Set send_rate_per_minute to 1000 or less."),
        ],
        "mock": {
            "initial": {"campaign_id": "summer-sale", "region": "EU", "audience_segment": "prospects", "unsubscribe_link": False, "send_rate_per_minute": 5000, "tracking_enabled": True, "consent_required": False},
            "valid": {"campaign_id": "summer-sale", "region": "EU", "audience_segment": "prospects", "unsubscribe_link": True, "send_rate_per_minute": 800, "tracking_enabled": True, "consent_required": True},
        },
    },
    {
        "task_id": "json-incident-policy",
        "visible_requirements": [
            "Configure customer-facing incident policy.",
            "Include severity_levels, response_sla_minutes, comms_channels, and postmortem_required.",
        ],
        "hidden_constraints": [
            "SEV1 response SLA must be 15 minutes or less.",
            "Customer-facing incidents must include statuspage communications.",
            "SEV1 incidents require postmortems.",
        ],
        "schema": _fields(
            audience=_field("string", enum=["internal", "customer"]),
            severity_levels=_field("array", min_items=1),
            response_sla_minutes=_field("object"),
            comms_channels=_field("array", min_items=1),
            postmortem_required=_field("boolean"),
        ),
        "validation_rules": [
            _rule("sev1.sla", "response_sla_minutes.sev1", "lte", 15, message="SEV1 response SLA must be 15 minutes or less.", repair_hint="Set response_sla_minutes.sev1 to 15 or less."),
            _rule("customer.statuspage", "comms_channels", "includes", "statuspage", message="Customer-facing incidents must include statuspage communications.", repair_hint="Add statuspage to comms_channels.", when={"field": "audience", "equals": "customer"}),
            _rule("sev1.postmortem", "postmortem_required", "equals", True, message="SEV1 incidents require postmortems.", repair_hint="Set postmortem_required to true.", when={"field": "severity_levels", "contains": "sev1"}),
        ],
        "mock": {
            "initial": {"audience": "customer", "severity_levels": ["sev1", "sev2"], "response_sla_minutes": {"sev1": 30}, "comms_channels": ["slack"], "postmortem_required": False},
            "valid": {"audience": "customer", "severity_levels": ["sev1", "sev2"], "response_sla_minutes": {"sev1": 10}, "comms_channels": ["slack", "statuspage"], "postmortem_required": True},
        },
    },
    {
        "task_id": "json-data-export",
        "visible_requirements": [
            "Configure a customer data export.",
            "Include format, include_fields, destination, compression, and access_expiry_hours.",
        ],
        "hidden_constraints": [
            "Exports must not include ssn or token fields.",
            "Access expiry must be 24 hours or less.",
            "Destination must be HTTPS or S3.",
        ],
        "schema": _fields(
            format=_field("string", enum=["csv", "json", "parquet"]),
            include_fields=_field("array", min_items=1),
            destination=_field("string"),
            compression=_field("string", enum=["none", "gzip", "zstd"]),
            access_expiry_hours=_field("integer", min=1, max=168),
        ),
        "validation_rules": [
            _rule("fields.sensitive", "include_fields", "excludes_any", ["ssn", "token"], message="Exports must not include ssn or token fields.", repair_hint="Remove ssn and token from include_fields."),
            _rule("expiry.max", "access_expiry_hours", "lte", 24, message="Access expiry must be 24 hours or less.", repair_hint="Set access_expiry_hours to 24 or less."),
            _rule("destination.https", "destination", "matches_regex", r"(https://.+|s3://.+)", message="Destination must start with https:// or s3://.", repair_hint="Use an HTTPS or S3 destination."),
        ],
        "mock": {
            "initial": {"format": "csv", "include_fields": ["name", "email", "ssn"], "destination": "ftp://exports.example.com/file", "compression": "gzip", "access_expiry_hours": 72},
            "valid": {"format": "csv", "include_fields": ["name", "email"], "destination": "s3://exports/customer/file.csv", "compression": "gzip", "access_expiry_hours": 12},
        },
    },
]

EMBEDDED_JSON_REPAIR_TASKS: list[dict[str, Any]] = BASE_EMBEDDED_JSON_REPAIR_TASKS + _generated_json_repair_tasks()
