import json

import pytest

from swe_ssr_agent.json_repair_pilot import (
    INVALID_JSON,
    JSONRepairDatasetConfig,
    aggregate_json_repair_runs,
    compute_json_repair_metrics,
    load_embedded_json_repair_tasks,
    load_json_repair_pilot_config,
    parse_json_config,
    run_json_repair_pilot,
    select_json_repair_tasks,
    validate_json_config,
)


def test_embedded_dataset_has_five_hundred_declarative_tasks():
    tasks = load_embedded_json_repair_tasks()

    assert len(tasks) == 500
    assert len({task.task_id for task in tasks}) == 500
    for task in tasks:
        assert task.task_id
        assert task.visible_requirements
        assert task.hidden_constraints
        assert task.schema["fields"]
        assert task.validation_rules
        assert task.mock.get("valid")
        valid_feedback = validate_json_config(task, parse_json_config(json.dumps(task.mock["valid"])))
        assert valid_feedback["passed"] is True, task.task_id
        if task.mock.get("initial_invalid_json"):
            continue
        assert task.mock.get("initial")
        initial_feedback = validate_json_config(task, parse_json_config(json.dumps(task.mock["initial"])))
        assert initial_feedback["passed"] is False, task.task_id


def test_validator_returns_structured_hidden_feedback():
    task = next(task for task in load_embedded_json_repair_tasks() if task.task_id == "json-api-gateway")
    parsed = parse_json_config(
        json.dumps(
            {
                "service": "orders",
                "rate_limit_per_minute": 100,
                "burst": 500,
                "auth_required": False,
                "allowed_methods": ["GET", "POST"],
                "retry_policy": {"max_attempts": 8},
            }
        )
    )

    feedback = validate_json_config(task, parsed)

    assert feedback["passed"] is False
    assert feedback["status"] == "FAIL"
    assert {error["constraint_id"] for error in feedback["errors"]} >= {
        "post.auth",
        "burst.limit",
        "retry.max",
    }
    assert all(error["repair_hint"] for error in feedback["errors"])
    assert feedback["hidden_constraints_revealed"]


def test_validator_accepts_valid_config():
    task = next(task for task in load_embedded_json_repair_tasks() if task.task_id == "json-alert-routing")
    parsed = parse_json_config(json.dumps(task.mock["valid"]))

    feedback = validate_json_config(task, parsed)

    assert feedback["passed"] is True
    assert feedback["errors"] == []


def test_validator_handles_unhashable_array_items_as_feedback():
    task = next(task for task in load_embedded_json_repair_tasks() if task.task_id == "json-k8s-deployment")
    parsed = parse_json_config(
        json.dumps(
            {
                "app": "checkout",
                "environment": "prod",
                "replicas": 3,
                "image": "checkout:1.4.2",
                "resources": {"cpu": "500m"},
                "probes": [{"type": "readiness"}, {"type": "liveness"}],
                "namespace": "prod",
            }
        )
    )

    feedback = validate_json_config(task, parsed)

    assert feedback["passed"] is False
    assert feedback["status"] == "FAIL"
    assert any(error["constraint_id"] == "probes.required" for error in feedback["errors"])


def test_json_extraction_handles_wrapped_json_and_invalid_json():
    wrapped = 'Here is the config:\n```json\n{"enabled": true, "retry_policy": {"max_attempts": 3}}\n```'
    parsed = parse_json_config(wrapped)
    invalid = parse_json_config('{"enabled": true')

    assert parsed.valid is True
    assert parsed.data == {"enabled": True, "retry_policy": {"max_attempts": 3}}
    assert invalid.valid is False
    assert invalid.artifact_value()["valid_json"] is False


def test_invalid_json_feedback_does_not_raise():
    task = next(task for task in load_embedded_json_repair_tasks() if task.task_id == "json-alert-routing")
    parsed = parse_json_config("{not json")

    feedback = validate_json_config(task, parsed)

    assert feedback["status"] == INVALID_JSON
    assert feedback["passed"] is False
    assert feedback["errors"][0]["code"] == INVALID_JSON


def test_json_repair_metrics_win_loss_and_ties():
    results = [
        _result("a", False, False, True, "ssr_win"),
        _result("b", False, True, False, "ssr_loss"),
        _result("c", False, True, True, "tie_passed"),
        _result("d", False, False, False, "tie_failed"),
        _result("e", True, None, None, "not_needed", repair_needed=False),
    ]

    metrics = compute_json_repair_metrics(results)

    assert metrics["sample_size"] == 5
    assert metrics["repair_needed_count"] == 4
    assert metrics["initial_pass_rate"] == pytest.approx(0.2)
    assert metrics["baseline_repair_pass_rate"] == pytest.approx(0.5)
    assert metrics["ssr_repair_pass_rate"] == pytest.approx(0.5)
    assert metrics["ssr_win_count"] == 1
    assert metrics["ssr_loss_count"] == 1
    assert metrics["tie_passed_count"] == 1
    assert metrics["tie_failed_count"] == 1
    assert metrics["net_ssr_gain"] == 0


def test_task_selection_is_seeded_and_task_id_filterable():
    config = JSONRepairDatasetConfig(sample_size=2, random_seed=1)

    first = [task.task_id for task in select_json_repair_tasks(config)]
    second = [task.task_id for task in select_json_repair_tasks(config)]
    selected = select_json_repair_tasks(JSONRepairDatasetConfig(task_ids=["json-api-gateway"], sample_size=10))

    assert first == second
    assert len(first) == 2
    assert [task.task_id for task in selected] == ["json-api-gateway"]


def test_default_json_repair_config_is_mock_and_local():
    config = load_json_repair_pilot_config("configs/json_repair_pilot.yaml")

    assert config.experiment == "json_repair_pilot"
    assert config.dataset.source == "embedded"
    assert config.dataset.sample_size == 500
    assert config.model.provider == "mock"
    assert config.output_dir == "outputs/json_repair_pilot"


def test_json_repair_mock_smoke_has_ssr_win_and_tie(tmp_path):
    config_path = tmp_path / "json_repair_pilot.yaml"
    config_path.write_text(
        f"""
experiment: json_repair_pilot
dataset:
  source: embedded
  sample_size: 3
  random_seed: 42
  task_ids:
    - json-api-gateway
    - json-alert-routing
    - json-data-retention
model:
  provider: mock
  model: mock-deterministic
  cache_dir: {tmp_path.as_posix()}/cache
output_dir: {tmp_path.as_posix()}/json_repair_pilot
""",
        encoding="utf-8",
    )
    config = load_json_repair_pilot_config(config_path)

    result = run_json_repair_pilot(config)
    summary = result["summary"]
    artifact_dir = tmp_path / "json_repair_pilot" / "artifacts" / "json-api-gateway"

    assert summary["sample_size"] == 3
    assert summary["ssr_win_count"] >= 1
    assert summary["tie_passed_count"] >= 1
    assert summary["invalid_json_count_initial"] == 1
    assert (tmp_path / "json_repair_pilot" / "summary.json").exists()
    assert (artifact_dir / "initial_config.json").exists()
    assert (artifact_dir / "initial_feedback.json").exists()
    assert (artifact_dir / "baseline_repair_config.json").exists()
    assert (artifact_dir / "baseline_feedback.json").exists()
    assert (artifact_dir / "ssr_reasoning.json").exists()
    assert (artifact_dir / "ssr_repair_config.json").exists()
    assert (artifact_dir / "ssr_feedback.json").exists()


def test_json_repair_aggregate_reports_paired_stats(tmp_path):
    run1 = tmp_path / "run1"
    run2 = tmp_path / "run2"
    run1.mkdir()
    run2.mkdir()
    _write_results(run1 / "results.jsonl", [_result("a", False, False, True, "ssr_win")])
    _write_results(run2 / "results.jsonl", [_result("b", False, True, False, "ssr_loss")])

    metrics = aggregate_json_repair_runs([run1, run2 / "results.jsonl"])

    assert metrics["run_count"] == 2
    assert metrics["repair_observation_count"] == 2
    assert metrics["ssr_win_count"] == 1
    assert metrics["ssr_loss_count"] == 1
    assert metrics["paired_delta"] == pytest.approx(0.0)
    assert metrics["exact_binomial_pvalue_two_sided"] == pytest.approx(1.0)
    assert metrics["statistically_significant_p_0_05"] is False
    assert {row["task_id"] for row in metrics["per_task"]} == {"a", "b"}


def _result(task_id, initial_passed, baseline_passed, ssr_passed, comparison, *, repair_needed=True):
    def feedback(passed):
        if passed is None:
            return {"status": "SKIPPED", "passed": None}
        return {"status": "PASS" if passed else "FAIL", "passed": passed}

    return {
        "task_id": task_id,
        "repair_needed": repair_needed,
        "initial": {"passed": initial_passed, "feedback": feedback(initial_passed)},
        "baseline_repair": {"passed": baseline_passed, "feedback": feedback(baseline_passed)},
        "ssr_repair": {"passed": ssr_passed, "feedback": feedback(ssr_passed)},
        "comparison": comparison,
        "model_calls": 4 if repair_needed else 1,
        "runtime_seconds": 0.1,
    }


def _write_results(path, results):
    path.write_text("\n".join(json.dumps(result) for result in results) + "\n", encoding="utf-8")
