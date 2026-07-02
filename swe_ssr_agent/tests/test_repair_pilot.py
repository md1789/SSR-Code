import json

import pytest

from swe_ssr_agent.dataset import load_instances
from swe_ssr_agent.repair_pilot import (
    EnvironmentObservation,
    RepairPilotConfig,
    RepairPilotConfidenceScore,
    RepairPilotEnvironmentConfig,
    RepairPilotResolveAnswer,
    RepairPilotSocraticStep,
    _repo_filtered_instances,
    build_environment_observation,
    build_repair_pilot_context,
    classify_patch_status,
    classify_repair_comparison,
    compute_repair_pilot_metrics,
    extract_patch_from_json_response,
    heuristic_repair_confidence,
    load_repair_pilot_config,
    parse_json_response,
    reject_simulated_environment,
    run_repair_pilot,
    select_weakest_repair_step,
)
from swe_ssr_agent.ssr.schemas import SWEInstance


PATCH = """diff --git a/example.py b/example.py
--- a/example.py
+++ b/example.py
@@ -1 +1 @@
-value = 1
+value = 2
"""


def test_repair_pilot_config_loading(tmp_path):
    config_path = tmp_path / "repair_pilot.yaml"
    config_path.write_text(
        """
experiment: repair_pilot
dataset:
  name: mock
  source: mock
  sample_size: 2
  random_seed: 123
environment:
  forbid_simulated_observations: false
model:
  provider: mock
  model: mock-deterministic
  cache_dir: null
output_dir: custom_output
""",
        encoding="utf-8",
    )

    config = load_repair_pilot_config(config_path)

    assert config.dataset.sample_size == 2
    assert config.dataset.random_seed == 123
    assert config.dataset.repo_filter == "jkoppel/QuixBugs"
    assert config.to_dataset_config().source == "mock"
    assert config.environment.forbid_simulated_observations is False
    assert config.output_dir == "custom_output"


def test_repair_pilot_continues_when_insufficient_repair_needed_candidates(monkeypatch, tmp_path):
    config_path = tmp_path / "repair_pilot.yaml"
    config_path.write_text(
        f"""
experiment: repair_pilot
dataset:
  name: mock
  source: mock
  sample_size: 5
  random_seed: 42
  repo_filter: jkoppel/QuixBugs
execution:
  mode: local
  timeout_seconds: 60
repair:
  target_repair_needed: true
model:
  provider: mock
  model: mock-deterministic
  cache_dir: null
output_dir: {tmp_path.as_posix()}/repair_pilot
""",
        encoding="utf-8",
    )

    config = load_repair_pilot_config(config_path)

    instances = [
        SWEInstance(
            instance_id=f"mock-{i}",
            repo="jkoppel/QuixBugs",
            base_commit="base",
            problem_statement="problem",
            source="mock",
        )
        for i in range(5)
    ]

    monkeypatch.setattr(
        "swe_ssr_agent.repair_pilot.load_instances",
        lambda dataset_config: instances,
    )
    monkeypatch.setattr(
        "swe_ssr_agent.repair_pilot._build_repair_pilot_runner",
        lambda config, dataset_config, output_dir: object(),
    )
    monkeypatch.setattr(
        "swe_ssr_agent.repair_pilot._preflight_execution_environment",
        lambda config: None,
    )
    monkeypatch.setattr(
        "swe_ssr_agent.repair_pilot.build_model_client",
        lambda model_config: object(),
    )

    def fake_run_repair_pilot_instance(config_arg, instance, model, runner):
        repair_needed = instance.instance_id in {"mock-0", "mock-1"}
        return {
            "instance_id": instance.instance_id,
            "repair_needed": repair_needed,
            "initial": {
                "resolved": not repair_needed,
                "observation": {"test_status": "RESOLVED" if not repair_needed else "TEST_FAILED"},
            },
            "baseline_repair": {"resolved": False, "observation": None},
            "ssr_repair": {
                "resolved": False,
                "observation": None,
                "weakest_confidence": {"confidence": 0.0},
                "changed_patch": False,
            },
            "comparison": "not_needed" if not repair_needed else "tie_failed",
            "model_calls": 0,
            "runtime_seconds": 0.0,
        }

    monkeypatch.setattr(
        "swe_ssr_agent.repair_pilot.run_repair_pilot_instance",
        fake_run_repair_pilot_instance,
    )

    result = run_repair_pilot(config)

    assert result["summary"]["repair_needed_count"] == 2
    assert result["summary"]["sample_size"] == 2
    assert (tmp_path / "repair_pilot" / "results.jsonl").exists()


def test_default_repair_pilot_config_is_quixbugs_local():
    config = load_repair_pilot_config("configs/repair_pilot.yaml")

    assert config.dataset.name == "quixbugs-python"
    assert config.dataset.source == "quixbugs_python"
    assert config.dataset.repo_filter == "jkoppel/QuixBugs"
    assert config.dataset.sample_size == 5
    assert config.execution.mode == "local"
    assert config.execution.timeout_seconds == 30
    assert config.execution.run_pass_to_pass is False
    assert config.execution.docker_required is False
    assert config.execution.local_setup_command is None
    assert config.execution.local_setup_timeout_seconds is None
    assert config.environment.type == "local_repo_test_runner"
    assert config.environment.repo_dependency_check is True
    assert config.environment.max_preflight_candidates == 20
    assert config.repair.target_repair_needed is True
    assert config.repair.file_replacement_fallback is True
    assert config.ssr.num_resolves == 1


def test_repo_filter_limits_repair_pilot_candidates():
    config = RepairPilotConfig()
    instances = [
        SWEInstance(
            instance_id="quixbugs-1",
            repo="jkoppel/QuixBugs",
            base_commit="base",
            problem_statement="problem",
        ),
        SWEInstance(
            instance_id="django-1",
            repo="django/django",
            base_commit="base",
            problem_statement="problem",
        ),
    ]

    filtered = _repo_filtered_instances(config, instances)

    assert [instance.instance_id for instance in filtered] == ["quixbugs-1"]


def test_strict_json_parsing_fallback_and_patch_extraction():
    response = "prefix " + json.dumps({"patch": PATCH, "confidence": 0.5}) + " suffix"

    parsed = parse_json_response(response)
    _, patch = extract_patch_from_json_response(response, ["patch"])

    assert parsed["confidence"] == 0.5
    assert patch.startswith("diff --git")
    assert "+value = 2" in patch


def test_patch_status_and_environment_observation_schema():
    instance = SWEInstance(
        instance_id="i-1",
        repo="mock/repo",
        base_commit="base",
        problem_statement="problem",
        fail_to_pass=["tests/test_bug.py::test_bug"],
        pass_to_pass=["tests/test_bug.py::test_existing"],
    )
    execution = {
        "status": "TEST_FAILED",
        "patch_status": "APPLIED",
        "fail_to_pass_success": False,
        "pass_to_pass_success": True,
        "stdout": "FAILED tests/test_bug.py::test_bug - AssertionError",
        "stderr": "",
    }

    observation = build_environment_observation(execution, instance, action="edit_code")

    assert classify_patch_status(execution) == "APPLIED"
    assert observation.to_dict() == {
        "action": "edit_code",
        "patch_status": "APPLIED",
        "test_status": "TEST_FAILED",
        "stdout_summary": "FAILED tests/test_bug.py::test_bug - AssertionError",
        "stderr_summary": "",
        "failure_summary": "FAILED tests/test_bug.py::test_bug - AssertionError",
        "fail_to_pass_passed": 0,
        "fail_to_pass_total": 1,
        "pass_to_pass_passed": 1,
        "pass_to_pass_total": 1,
    }


def test_environment_observation_preserves_runner_error_status():
    instance = SWEInstance(
        instance_id="i-1",
        repo="mock/repo",
        base_commit="base",
        problem_statement="problem",
        fail_to_pass=["tests/test_bug.py::test_bug"],
        pass_to_pass=["tests/test_bug.py::test_existing"],
    )
    execution = {
        "status": "ERROR",
        "patch_status": "APPLIED",
        "fail_to_pass_success": False,
        "pass_to_pass_success": False,
        "stderr": "docker: error during connect: cannot connect to the Docker daemon",
    }

    observation = build_environment_observation(execution, instance, action="edit_code")

    assert observation.test_status == "ERROR"
    assert observation.patch_status == "APPLIED"
    assert "docker" in observation.failure_summary


def test_environment_observation_surfaces_missing_pytest_error():
    instance = SWEInstance(
        instance_id="i-1",
        repo="mock/repo",
        base_commit="base",
        problem_statement="problem",
        fail_to_pass=["tests/test_bug.py::test_bug"],
        pass_to_pass=["tests/test_bug.py::test_existing"],
    )
    execution = {
        "status": "ERROR",
        "patch_status": "APPLIED",
        "fail_to_pass_success": False,
        "pass_to_pass_success": False,
        "stderr": "/usr/local/bin/python: No module named pytest",
    }

    observation = build_environment_observation(execution, instance, action="edit_code")

    assert observation.test_status == "ERROR"
    assert "No module named pytest" in observation.failure_summary


def test_repair_pilot_context_adds_line_numbered_source(tmp_path):
    repo = tmp_path / "repo"
    source = repo / "django" / "db" / "migrations" / "operations"
    source.mkdir(parents=True)
    fields_py = source / "fields.py"
    fields_py.write_text(
        "\n".join(
            [
                "class RenameField(FieldOperation):",
                "    def state_forwards(self, app_label, state):",
                "        model_state = state.models[app_label, self.model_name_lower]",
                "        for index, (name, field) in enumerate(model_state.fields):",
                "            remote_field = field.remote_field",
                "            if getattr(remote_field, 'field_name', None) == self.old_name:",
                "                remote_field.field_name = self.new_name",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    instance = SWEInstance(
        instance_id="django__example",
        repo="django/django",
        base_commit="base",
        problem_statement="ForeignKey to_field is wrong after RenameField state_forwards.",
        source="local_jsonl",
    )

    context = build_repair_pilot_context(instance, repo, RepairPilotConfig())

    snippet = context["snippets"][0]["line_numbered_text"]
    assert "1: class RenameField" in snippet
    assert "2:     def state_forwards" in snippet
    assert "line_numbered_text" in context["snippets"][0]


def test_rejects_simulated_observations_when_forbidden():
    config = RepairPilotConfig(environment=RepairPilotEnvironmentConfig(forbid_simulated_observations=True))
    instance = SWEInstance(
        instance_id="mock",
        repo="mock/repo",
        base_commit="base",
        problem_statement="problem",
        source="mock",
    )

    with pytest.raises(ValueError, match="simulated"):
        reject_simulated_environment(config, instance)


def test_weakest_step_selection_and_confidence_aggregation():
    step = RepairPilotSocraticStep(
        step_id=3,
        sub_question="What code behavior must be changed now?",
        sub_answer="Change calculator.py::add to return a + b.",
        category="edit_decision",
    )
    references = [
        RepairPilotResolveAnswer(
            sub_answer="calculator.py::add should return the sum.",
            confidence=0.9,
            patch_implication="Change calculator.py::add to return a + b.",
            likely_failure_modes=["Changing the signature would regress callers."],
            supporting_evidence=["The add helper fails positive integer addition."],
            contradicting_evidence=[],
        ),
        RepairPilotResolveAnswer(
            sub_answer="Use addition instead of subtraction.",
            confidence=0.8,
            patch_implication="Replace return a - b with return a + b.",
            likely_failure_modes=["Editing unrelated functions could regress behavior."],
            supporting_evidence=["The function name and test imply addition."],
            contradicting_evidence=[],
        ),
    ]

    score = heuristic_repair_confidence(step, references)
    weakest = select_weakest_repair_step(
        [
            RepairPilotConfidenceScore(1, 0.8, 2, 0, "a", "a", [], False, ""),
            RepairPilotConfidenceScore(2, 0.3, 0, 2, "b", "b", [], True, ""),
            score,
        ]
    )

    assert score.step_id == 3
    assert score.agreement_count >= 1
    assert score.dominant_patch_implication
    assert weakest.step_id == 2


def test_repair_pilot_metrics_win_loss_tie():
    initial_failed = EnvironmentObservation("edit_code", "APPLIED", "TEST_FAILED", "", "", "", 0, 1, 1, 1).to_dict()
    initial_resolved = EnvironmentObservation("edit_code", "APPLIED", "RESOLVED", "", "", "", 1, 1, 1, 1).to_dict()
    initial_env_error = EnvironmentObservation(
        "edit_code",
        "APPLIED",
        "ENV_SETUP_ERROR",
        "",
        "No module named matplotlib",
        "No module named matplotlib",
        0,
        1,
        0,
        1,
    ).to_dict()
    baseline_failed = EnvironmentObservation("repair_patch", "APPLIED", "TEST_FAILED", "", "", "", 0, 1, 1, 1).to_dict()
    baseline_resolved = EnvironmentObservation("repair_patch", "APPLIED", "RESOLVED", "", "", "", 1, 1, 1, 1).to_dict()
    ssr_failed = EnvironmentObservation("repair_patch", "FAILED_APPLY", "PATCH_FAILED", "", "", "", 0, 1, 0, 1).to_dict()
    ssr_resolved = EnvironmentObservation("repair_patch", "APPLIED", "RESOLVED", "", "", "", 1, 1, 1, 1).to_dict()
    results = [
        _result("a", initial_failed, baseline_failed, ssr_resolved, "ssr_win", changed=True),
        _result("b", initial_failed, baseline_resolved, ssr_failed, "ssr_loss"),
        _result("c", initial_resolved, None, None, "not_needed", repair_needed=False),
        _result("d", initial_env_error, None, None, "not_needed", repair_needed=False),
    ]

    metrics = compute_repair_pilot_metrics(results)

    assert classify_repair_comparison(False, True, repair_needed=True) == "ssr_win"
    assert metrics["sample_size"] == 4
    assert metrics["repair_needed_count"] == 2
    assert metrics["initial_env_setup_error_count"] == 1
    assert metrics["initial_resolve_rate"] == pytest.approx(1 / 4)
    assert metrics["ssr_win_count"] == 1
    assert metrics["ssr_loss_count"] == 1
    assert metrics["net_ssr_correction"] == 0
    assert metrics["patch_apply_failure_rate_ssr_repair"] == 0.5
    assert metrics["changed_patch_rate"] == 0.5


def test_repair_pilot_writes_artifacts_with_mock_when_allowed(tmp_path):
    config_path = tmp_path / "mock_repair_pilot.yaml"
    config_path.write_text(
        f"""
experiment: repair_pilot
dataset:
  name: mock
  source: mock
  sample_size: 1
  random_seed: 7
  include_hints: true
environment:
  forbid_simulated_observations: false
execution:
  mode: local
  timeout_seconds: 60
model:
  provider: mock
  model: mock-deterministic
  cache_dir: {tmp_path.as_posix()}/cache
output_dir: {tmp_path.as_posix()}/repair_pilot
""",
        encoding="utf-8",
    )
    config = load_repair_pilot_config(config_path)

    result = run_repair_pilot(config)

    output_dir = tmp_path / "repair_pilot"
    artifact_dir = output_dir / "artifacts" / result["results"][0]["instance_id"]
    assert (output_dir / "results.jsonl").exists()
    assert (output_dir / "summary.json").exists()
    assert (output_dir / "summary.md").exists()
    assert (artifact_dir / "instance.json").exists()
    assert (artifact_dir / "initial_patch.diff").read_text(encoding="utf-8").startswith("diff --git")


def test_feedbackeval_dataset_loader(tmp_path):
    """Test that FeedbackEval datasets can be loaded correctly."""
    import json

    data_file = tmp_path / "feedbackeval.jsonl"
    data_file.write_text(
        json.dumps(
            {
                "task_id": "test/0",
                "prompt": "Fix the addition function",
                "entry_point": "add",
                "buggy_code": "def add(a, b):\n    return a - b",
                "test_code": "def test_add():\n    assert add(2, 3) == 5",
                "canonical_solution": "def add(a, b):\n    return a + b",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    from swe_ssr_agent.config import DatasetConfig

    config = DatasetConfig(
        source="feedbackeval_humaneval",
        path=str(data_file),
        include_hints=False,
    )

    instances = load_instances(config)

    assert len(instances) == 1
    assert instances[0].source == "feedbackeval_humaneval"
    assert "feedbackeval" in instances[0].instance_id
    assert instances[0].extra["buggy_code"] == "def add(a, b):\n    return a - b"
    assert instances[0].extra["entry_point"] == "add"
    assert instances[0].fail_to_pass == ["test_solution.py::test_solution"]


def _result(
    instance_id,
    initial_observation,
    baseline_observation,
    ssr_observation,
    comparison,
    *,
    repair_needed=True,
    changed=False,
):
    return {
        "instance_id": instance_id,
        "repair_needed": repair_needed,
        "initial": {"resolved": initial_observation["test_status"] == "RESOLVED", "observation": initial_observation},
        "baseline_repair": {
            "resolved": bool(baseline_observation and baseline_observation["test_status"] == "RESOLVED"),
            "observation": baseline_observation,
        },
        "ssr_repair": {
            "resolved": bool(ssr_observation and ssr_observation["test_status"] == "RESOLVED"),
            "observation": ssr_observation,
            "weakest_confidence": {"confidence": 0.4} if repair_needed else None,
            "changed_patch": changed,
        },
        "comparison": comparison,
        "model_calls": 3,
        "runtime_seconds": 1.0,
    }
