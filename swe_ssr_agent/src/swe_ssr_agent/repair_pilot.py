from __future__ import annotations

import difflib
import json
import os
import random
import re
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .config import DatasetConfig, ExecutionConfig, ModelConfig, RetrievalConfig
from .dataset import load_instances
from .models import ModelClient, build_model_client
from .patching import PatchStatus, apply_patch_to_repo, extract_unified_diff
from .prompts import PATCH_FORMAT_RULES, SYSTEM_CODE_REPAIR
from .quixbugs_runner import QuixBugsRunner
from .feedbackeval_runner import FeedbackEvalRunner
from .repo_context import retrieve_context
from .ssr.schemas import SWEInstance, extract_json
from .swebench_runner import CandidateExecutionResult, SWEBenchRunner


VALID_STEP_CATEGORIES = {
    "failure_interpretation",
    "bad_assumption",
    "localization",
    "edit_decision",
    "test_reasoning",
    "regression_risk",
}

REQUIRED_LIMITATION = (
    "This 5-sample pilot is intended only to validate whether the SSR loop can be integrated into a "
    "constrained agent-environment code-repair action and whether it shows preliminary evidence of improving "
    "failed patch repair after real environment feedback. It is not sufficient to claim general SWE-bench "
    "performance improvement."
)

REQUIRED_AGENTIC_SCOPE = (
    "This is not a full autonomous coding agent. It is a constrained single-action agentic repair loop where "
    "the agent executes edit_code(diff), observes patch/test feedback, and attempts one repair action."
)

MATPLOTLIB_PILOT_SCOPE = (
    "This run is restricted to Matplotlib instances only. It is intended to test whether SSR improves an "
    "environment-conditioned repair action in one repository, not to claim general SWE-bench improvement."
)

QUIXBUGS_PILOT_SCOPE = (
    "This run is restricted to QuixBugs Python repair tasks. It is intended to test whether SSR improves an "
    "environment-conditioned repair action on small Python bugs, not to claim general SWE-bench improvement."
)

FEEDBACKEVAL_PILOT_SCOPE = (
    "This run is restricted to FeedbackEval repair tasks. It is intended to test whether SSR improves an "
    "environment-conditioned repair action on isolated programming bugs with comprehensive test feedback."
)

ENV_SETUP_ERROR = "ENV_SETUP_ERROR"


@dataclass
class RepairPilotDatasetConfig:
    name: str = "quixbugs-python"
    split: str = "test"
    sample_size: int = 5
    random_seed: int = 42
    repo_filter: str | None = "jkoppel/QuixBugs"
    local_jsonl: str | None = None
    source: str | None = "quixbugs_python"
    include_hints: bool = False
    repo_cache_dir: str = ".cache/repos"
    hf_cache_dir: str = ".cache/huggingface"


@dataclass
class RepairPilotRepoConfig:
    use_existing_checkout_logic: bool = True
    context_budget_tokens: int = 12000
    retrieval_top_k: int = 8


@dataclass
class RepairPilotEnvironmentConfig:
    type: str = "local_repo_test_runner"
    require_real_patch_execution: bool = True
    require_real_test_execution: bool = True
    forbid_simulated_observations: bool = True
    repo_dependency_check: bool = True
    smoke_test: list[str] = field(default_factory=list)
    max_preflight_candidates: int | None = 5


@dataclass
class RepairPilotExecutionConfig:
    use_existing_swebench_runner: bool = False
    require_real_patch_execution: bool = True
    require_real_test_execution: bool = True
    timeout_seconds: int = 900
    run_fail_to_pass: bool = True
    run_pass_to_pass: bool = True
    fresh_checkout_per_patch: bool = True
    mode: str = "local"
    allow_network: bool = False
    docker_required: bool = False
    local_setup_command: str | None = None
    local_setup_timeout_seconds: int | None = None


@dataclass
class RepairPilotRepairConfig:
    max_repair_attempts: int = 1
    skip_if_initial_resolved: bool = True
    patch_mode: str = "full_patch_against_base"
    target_repair_needed: bool = False
    file_replacement_fallback: bool = False


@dataclass
class RepairPilotSSRConfig:
    enabled: bool = True
    max_steps: int = 4
    num_resolves: int = 3
    llm_confidence: bool = False
    refine_once: bool = True
    include_environment_observation: bool = True
    include_initial_patch: bool = True


@dataclass
class RepairPilotModelConfig:
    provider: str = "mock"
    model: str = "mock-deterministic"
    api_key_env: str = "OPENAI_API_KEY"
    base_url_env: str = "OPENAI_BASE_URL"
    temperature: float = 0.0
    cache_dir: str | None = ".cache/model"
    retries: int = 3
    max_tokens_initial_patch: int = 3000
    max_tokens_repair: int = 3000
    max_tokens_resolve: int = 800
    max_tokens_confidence: int = 800
    max_tokens_ssr_refinement: int = 3000


@dataclass
class RepairPilotConfig:
    experiment: str = "repair_pilot"
    dataset: RepairPilotDatasetConfig = field(default_factory=RepairPilotDatasetConfig)
    repo: RepairPilotRepoConfig = field(default_factory=RepairPilotRepoConfig)
    environment: RepairPilotEnvironmentConfig = field(default_factory=RepairPilotEnvironmentConfig)
    execution: RepairPilotExecutionConfig = field(default_factory=RepairPilotExecutionConfig)
    repair: RepairPilotRepairConfig = field(default_factory=RepairPilotRepairConfig)
    ssr: RepairPilotSSRConfig = field(default_factory=RepairPilotSSRConfig)
    model: RepairPilotModelConfig = field(default_factory=RepairPilotModelConfig)
    output_dir: str = "outputs/repair_pilot"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepairPilotConfig":
        expanded = _expand_env(data)
        return cls(
            experiment=str(expanded.get("experiment", "repair_pilot")),
            dataset=_coerce_dataclass(RepairPilotDatasetConfig, expanded.get("dataset") or {}),
            repo=_coerce_dataclass(RepairPilotRepoConfig, expanded.get("repo") or {}),
            environment=_coerce_dataclass(RepairPilotEnvironmentConfig, expanded.get("environment") or {}),
            execution=_coerce_dataclass(RepairPilotExecutionConfig, expanded.get("execution") or {}),
            repair=_coerce_dataclass(RepairPilotRepairConfig, expanded.get("repair") or {}),
            ssr=_coerce_dataclass(RepairPilotSSRConfig, expanded.get("ssr") or {}),
            model=_coerce_dataclass(RepairPilotModelConfig, expanded.get("model") or {}),
            output_dir=str(expanded.get("output_dir", "outputs/repair_pilot")),
        )

    def to_model_config(self) -> ModelConfig:
        return ModelConfig(
            provider=self.model.provider,
            model=self.model.model,
            api_key_env=self.model.api_key_env,
            base_url_env=self.model.base_url_env,
            temperature=float(self.model.temperature),
            max_tokens=max(
                self.model.max_tokens_initial_patch,
                self.model.max_tokens_repair,
                self.model.max_tokens_resolve,
                self.model.max_tokens_confidence,
                self.model.max_tokens_ssr_refinement,
            ),
            cache_dir=self.model.cache_dir,
            retries=self.model.retries,
        )

    def to_dataset_config(self) -> DatasetConfig:
        source = self.dataset.source or _dataset_source_from_name(self.dataset.name, self.dataset.local_jsonl)
        return DatasetConfig(
            source=source,
            name=self.dataset.name,
            split=self.dataset.split,
            path=self.dataset.local_jsonl,
            include_hints=self.dataset.include_hints,
            repo_cache_dir=self.dataset.repo_cache_dir,
            hf_cache_dir=self.dataset.hf_cache_dir,
        )

    def to_execution_config(self) -> ExecutionConfig:
        return ExecutionConfig(
            mode=self.execution.mode,
            timeout_seconds=self.execution.timeout_seconds,
            allow_network=self.execution.allow_network,
            run_fail_to_pass=self.execution.run_fail_to_pass,
            run_pass_to_pass=self.execution.run_pass_to_pass,
            local_setup_command=self.execution.local_setup_command,
            local_setup_timeout_seconds=self.execution.local_setup_timeout_seconds,
        )

    def to_retrieval_config(self) -> RetrievalConfig:
        top_k = max(1, self.repo.retrieval_top_k)
        chars_per_snippet = max(1200, int(self.repo.context_budget_tokens * 4 / top_k))
        return RetrievalConfig(max_files=top_k, max_snippet_chars=chars_per_snippet)


@dataclass
class EnvironmentObservation:
    action: str
    patch_status: str
    test_status: str
    stdout_summary: str
    stderr_summary: str
    failure_summary: str
    stdout: str = ""
    stderr: str = ""
    fail_to_pass_passed: int = 0
    fail_to_pass_total: int = 0
    pass_to_pass_passed: int = 0
    pass_to_pass_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "patch_status": self.patch_status,
            "test_status": self.test_status,
            "stdout_summary": self.stdout_summary,
            "stderr_summary": self.stderr_summary,
            "failure_summary": self.failure_summary,
            "fail_to_pass_passed": self.fail_to_pass_passed,
            "fail_to_pass_total": self.fail_to_pass_total,
            "pass_to_pass_passed": self.pass_to_pass_passed,
            "pass_to_pass_total": self.pass_to_pass_total,
        }


@dataclass
class LocalPreflightResult:
    instance_id: str
    repo: str
    status: str
    runnable: bool
    tests: list[str]
    failure_summary: str = ""
    stdout_summary: str = ""
    stderr_summary: str = ""
    checkout_path: str | None = None
    patch_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairPilotSocraticStep:
    step_id: int
    sub_question: str
    sub_answer: str
    category: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepairPilotSocraticStep":
        category = str(data.get("category", "failure_interpretation"))
        if category not in VALID_STEP_CATEGORIES:
            category = "failure_interpretation"
        return cls(
            step_id=int(data.get("step_id", 0)),
            sub_question=str(data.get("sub_question", "")),
            sub_answer=str(data.get("sub_answer", "")),
            category=category,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairPilotResolveAnswer:
    sub_answer: str
    confidence: float
    patch_implication: str
    likely_failure_modes: list[str]
    supporting_evidence: list[str]
    contradicting_evidence: list[str]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepairPilotResolveAnswer":
        return cls(
            sub_answer=str(data.get("sub_answer", "")),
            confidence=_clamp_float(data.get("confidence", 0.0)),
            patch_implication=str(data.get("patch_implication", "")),
            likely_failure_modes=_list_of_str(data.get("likely_failure_modes")),
            supporting_evidence=_list_of_str(data.get("supporting_evidence")),
            contradicting_evidence=_list_of_str(data.get("contradicting_evidence")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RepairPilotConfidenceScore:
    step_id: int
    confidence: float
    agreement_count: int
    disagreement_count: int
    dominant_answer: str
    dominant_patch_implication: str
    dominant_failure_modes: list[str]
    should_refine: bool
    explanation: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepairPilotConfidenceScore":
        return cls(
            step_id=int(data.get("step_id", 0)),
            confidence=_clamp_float(data.get("confidence", 0.0)),
            agreement_count=int(data.get("agreement_count", 0)),
            disagreement_count=int(data.get("disagreement_count", 0)),
            dominant_answer=str(data.get("dominant_answer", data.get("dominant_reference_answer", ""))),
            dominant_patch_implication=str(data.get("dominant_patch_implication", "")),
            dominant_failure_modes=_list_of_str(data.get("dominant_failure_modes")),
            should_refine=bool(data.get("should_refine", False)),
            explanation=str(data.get("explanation", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_repair_pilot_config(path: str | Path) -> RepairPilotConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return RepairPilotConfig.from_dict(data)


def run_repair_pilot(config: RepairPilotConfig) -> dict[str, Any]:
    dataset_config = config.to_dataset_config()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _preflight_execution_environment(config)

    runner = _build_repair_pilot_runner(config, dataset_config, output_dir)
    all_instances = load_instances(dataset_config)
    instances, preflight_results = _select_repair_pilot_instances(
        config,
        all_instances,
        runner,
        output_dir,
    )
    _write_preflight_artifacts(output_dir, preflight_results)
    model = build_model_client(config.to_model_config())
    target_repair_needed = _targets_repair_needed_cases(config)
    selection_label = "candidate pool" if target_repair_needed else "selected"
    print(
        f"[repair-pilot] {selection_label} {len(instances)} instance(s): "
        + ", ".join(instance.instance_id for instance in instances),
        flush=True,
    )
    scope = _pilot_scope_statement(config)
    if scope:
        print(f"[repair-pilot] scope: {scope}", flush=True)

    results_path = output_dir / "results.jsonl"
    skipped_path = output_dir / "skipped_initial.jsonl"
    results: list[dict[str, Any]] = []
    skipped_initial: list[dict[str, Any]] = []
    target_count = max(0, int(config.dataset.sample_size))
    with results_path.open("w", encoding="utf-8") as fh:
        skipped_fh = skipped_path.open("w", encoding="utf-8") if target_repair_needed else None
        try:
            for index, instance in enumerate(instances, start=1):
                if target_repair_needed and len(results) >= target_count:
                    break
                print(f"[repair-pilot] starting {index}/{len(instances)} {instance.instance_id}", flush=True)
                result = run_repair_pilot_instance(config, instance, model, runner)
                print(
                    f"[repair-pilot] finished {instance.instance_id}: "
                    f"initial={result['initial']['observation']['test_status']} "
                    f"baseline={_observation_status(result['baseline_repair'].get('observation'))} "
                    f"ssr={_observation_status(result['ssr_repair'].get('observation'))}",
                    flush=True,
                )

                if target_repair_needed and not result.get("repair_needed", False):
                    skipped_initial.append(result)
                    if skipped_fh is not None:
                        skipped_fh.write(json.dumps(result, sort_keys=True) + "\n")
                        skipped_fh.flush()
                    print(
                        f"[repair-pilot] skipped {instance.instance_id} from repair-needed sample "
                        f"(initial={result['initial']['observation']['test_status']})",
                        flush=True,
                    )
                    continue

                results.append(result)
                fh.write(json.dumps(result, sort_keys=True) + "\n")
                fh.flush()
                if target_repair_needed:
                    print(
                        f"[repair-pilot] repair-needed sample count: {len(results)}/{target_count}",
                        flush=True,
                    )
        finally:
            if skipped_fh is not None:
                skipped_fh.close()

    if target_repair_needed and len(results) < target_count:
        attempted_candidates = len(results) + len(skipped_initial)
        if attempted_candidates < len(instances):
            raise RuntimeError(
                f"repair-pilot found only {len(results)} repair-needed instance(s) after trying "
                f"{attempted_candidates} runnable candidate(s), but sample_size={target_count}. "
                "Increase environment.max_preflight_candidates or lower dataset.sample_size."
            )
        print(
            f"[repair-pilot] warning: only found {len(results)} repair-needed instance(s) after "
            f"trying {attempted_candidates} candidate(s); proceeding with available cases.",
            flush=True,
        )

    summary = compute_repair_pilot_metrics(results)
    summary["preflight"] = {
        "candidate_count": len(preflight_results),
        "env_setup_error_count": sum(1 for item in preflight_results if item.status == ENV_SETUP_ERROR),
        "runnable_count": sum(1 for item in preflight_results if item.runnable),
        "repo_filter": config.dataset.repo_filter,
    }
    summary["candidate_result_count"] = len(results) + len(skipped_initial)
    summary["skipped_initial_resolved_or_non_actionable_count"] = len(skipped_initial)
    summary["target_repair_needed"] = target_repair_needed
    summary["scope"] = scope
    _write_json(output_dir / "summary.json", summary)
    write_summary_markdown(summary, results, output_dir / "summary.md")
    return {
        "output_dir": str(output_dir),
        "summary": summary,
        "results": results,
        "skipped_initial": skipped_initial,
        "preflight": [item.to_dict() for item in preflight_results],
    }


def _select_repair_pilot_instances(
    config: RepairPilotConfig,
    instances: list[SWEInstance],
    runner: Any,
    output_dir: Path,
) -> tuple[list[SWEInstance], list[LocalPreflightResult]]:
    candidates = _repo_filtered_instances(config, instances)
    if not candidates:
        repo_filter = config.dataset.repo_filter or "none"
        raise RuntimeError(f"repair-pilot found no dataset instances for repo_filter={repo_filter!r}.")

    ordered = list(candidates)
    random.Random(config.dataset.random_seed).shuffle(ordered)
    target_count = max(0, int(config.dataset.sample_size))
    if not _should_run_local_repo_preflight(config):
        selection_count = _candidate_pool_size(config, len(ordered), target_count)
        selected = ordered[:selection_count]
        if len(selected) < target_count:
            raise RuntimeError(
                f"repair-pilot found only {len(selected)} candidate instance(s) for repo_filter="
                f"{config.dataset.repo_filter!r}, but sample_size={target_count}."
            )
        return selected, []

    selected: list[SWEInstance] = []
    preflight_results: list[LocalPreflightResult] = []
    max_candidates = config.environment.max_preflight_candidates
    pool_size = _candidate_pool_size(config, len(ordered), target_count)
    if max_candidates is None:
        preflight_pool = ordered
    else:
        preflight_pool = ordered[:pool_size]
    for candidate in preflight_pool:
        if not _targets_repair_needed_cases(config) and len(selected) >= target_count:
            break
        result = _run_local_repo_preflight(config, candidate, runner)
        preflight_results.append(result)
        if result.runnable:
            selected.append(candidate)

    if len(selected) < target_count:
        _write_preflight_artifacts(output_dir, preflight_results)
        failures = [item for item in preflight_results if not item.runnable]
        examples = "; ".join(
            f"{item.instance_id}: {item.failure_summary or item.status}" for item in failures[:5]
        )
        raise RuntimeError(
            f"repair-pilot found {len(selected)} runnable instance(s) for repo_filter="
            f"{config.dataset.repo_filter!r}, but sample_size={target_count}. "
            f"Skipped {len(failures)} instance(s) as {ENV_SETUP_ERROR}. "
            "Fix the local repository test environment or lower sample_size. "
            f"Examples: {examples or 'none'}"
        )
    return selected, preflight_results


def _targets_repair_needed_cases(config: RepairPilotConfig) -> bool:
    return bool(config.repair.target_repair_needed)


def _candidate_pool_size(config: RepairPilotConfig, available_count: int, target_count: int) -> int:
    max_candidates = config.environment.max_preflight_candidates
    if max_candidates is None:
        return available_count
    configured = max(target_count, int(max_candidates))
    if _targets_repair_needed_cases(config):
        configured = max(configured, target_count * 2)
    return min(available_count, configured)


def _repo_filtered_instances(config: RepairPilotConfig, instances: list[SWEInstance]) -> list[SWEInstance]:
    repo_filter = config.dataset.repo_filter
    if not repo_filter or _is_mock_dataset(config):
        return list(instances)
    return [instance for instance in instances if instance.repo == repo_filter]


def _should_run_local_repo_preflight(config: RepairPilotConfig) -> bool:
    return (
        config.execution.mode == "local"
        and config.environment.repo_dependency_check
        and _requires_real_test_execution(config)
        and not _is_mock_dataset(config)
    )


def _requires_real_test_execution(config: RepairPilotConfig) -> bool:
    return config.environment.require_real_test_execution and config.execution.require_real_test_execution


def _requires_real_patch_execution(config: RepairPilotConfig) -> bool:
    return config.environment.require_real_patch_execution and config.execution.require_real_patch_execution


def _is_mock_dataset(config: RepairPilotConfig) -> bool:
    source = config.dataset.source or _dataset_source_from_name(config.dataset.name, config.dataset.local_jsonl)
    return source == "mock"


def _is_quixbugs_dataset(config: RepairPilotConfig) -> bool:
    source = config.dataset.source or _dataset_source_from_name(config.dataset.name, config.dataset.local_jsonl)
    return source == "quixbugs_python"


def _is_feedbackeval_dataset(config: RepairPilotConfig) -> bool:
    source = config.dataset.source or _dataset_source_from_name(config.dataset.name, config.dataset.local_jsonl)
    return bool(source and source.startswith("feedbackeval_"))


def _build_repair_pilot_runner(
    config: RepairPilotConfig,
    dataset_config: DatasetConfig,
    output_dir: Path,
) -> Any:
    if dataset_config.source == "quixbugs_python":
        return QuixBugsRunner(dataset_config, config.to_execution_config(), output_dir)
    elif dataset_config.source and dataset_config.source.startswith("feedbackeval_"):
        return FeedbackEvalRunner(dataset_config, config.to_execution_config(), output_dir)
    return SWEBenchRunner(dataset_config, config.to_execution_config(), output_dir)


def _run_local_repo_preflight(
    config: RepairPilotConfig,
    instance: SWEInstance,
    runner: Any,
) -> LocalPreflightResult:
    tests = _local_preflight_tests(config, instance)
    print(
        f"[repair-pilot] {instance.instance_id}: local preflight with {len(tests)} test target(s)",
        flush=True,
    )
    try:
        checkout = runner.checkout_base_for_preflight(instance)
        if checkout is None:
            return LocalPreflightResult(
                instance_id=instance.instance_id,
                repo=instance.repo,
                status="RESOLVED",
                runnable=True,
                tests=tests,
            )

        patch_status = None
        if instance.test_patch:
            test_patch_result = apply_patch_to_repo(checkout, instance.test_patch, allow_local_repair=True)
            patch_status = test_patch_result.status.value
            if test_patch_result.status not in {PatchStatus.APPLIED, PatchStatus.REPAIRED_AND_APPLIED}:
                stderr = f"Failed to apply SWE-bench test patch during local preflight: {test_patch_result.stderr}"
                return LocalPreflightResult(
                    instance_id=instance.instance_id,
                    repo=instance.repo,
                    status=ENV_SETUP_ERROR,
                    runnable=False,
                    tests=tests,
                    failure_summary=_summarize_text(stderr),
                    stderr_summary=_summarize_text(stderr),
                    checkout_path=str(checkout),
                    patch_status=patch_status,
                )

        setup_result = runner.run_local_setup_for_preflight(checkout)
        if setup_result and setup_result.returncode != 0:
            stdout = setup_result.stdout or ""
            stderr = setup_result.stderr or ""
            return LocalPreflightResult(
                instance_id=instance.instance_id,
                repo=instance.repo,
                status=ENV_SETUP_ERROR,
                runnable=False,
                tests=tests,
                failure_summary=_failure_summary({"status": ENV_SETUP_ERROR}, stdout, stderr),
                stdout_summary=_summarize_text(stdout),
                stderr_summary=_summarize_text(stderr),
                checkout_path=str(checkout),
                patch_status=patch_status,
            )

        test_result = runner.run_tests_for_preflight(checkout, tests)
        stdout = test_result.stdout or ""
        stderr = test_result.stderr or ""
        environment_error = _is_local_preflight_environment_error(stdout, stderr) or (
            test_result.returncode is None and not test_result.timed_out
        )
        runnable = test_result.returncode is not None and not test_result.timed_out and not environment_error
        if runnable:
            status = "RESOLVED" if test_result.returncode == 0 else "TEST_FAILED"
            failure_summary = "" if test_result.returncode == 0 else _failure_summary({"status": status}, stdout, stderr)
        else:
            status = ENV_SETUP_ERROR
            failure_summary = _failure_summary({"status": status}, stdout, stderr)
        return LocalPreflightResult(
            instance_id=instance.instance_id,
            repo=instance.repo,
            status=status,
            runnable=runnable,
            tests=tests,
            failure_summary=failure_summary,
            stdout_summary=_summarize_text(stdout),
            stderr_summary=_summarize_text(stderr),
            checkout_path=str(checkout),
            patch_status=patch_status,
        )
    except Exception as exc:
        return LocalPreflightResult(
            instance_id=instance.instance_id,
            repo=instance.repo,
            status=ENV_SETUP_ERROR,
            runnable=False,
            tests=tests,
            failure_summary=_summarize_text(str(exc)),
            stderr_summary=_summarize_text(str(exc)),
        )


def _local_preflight_tests(config: RepairPilotConfig, instance: SWEInstance) -> list[str]:
    if config.environment.smoke_test:
        return [str(item) for item in config.environment.smoke_test]
    if config.execution.run_fail_to_pass and instance.fail_to_pass:
        return list(instance.fail_to_pass[:1])
    if config.execution.run_pass_to_pass and instance.pass_to_pass:
        return list(instance.pass_to_pass[:1])
    return ["--version"]


def _is_local_preflight_environment_error(stdout: str, stderr: str) -> bool:
    text = f"{stdout}\n{stderr}".lower()
    patterns = [
        "no module named",
        "modulenotfounderror",
        "importerror while importing test module",
        "importerror while loading conftest",
        "importerror:",
        "failed to import",
        "error importing plugin",
        "dll load failed",
        "cannot import name '_c_internal_utils'",
        "requires python",
        "unsupported python",
        "python version",
        "command not found",
    ]
    return any(pattern in text for pattern in patterns)


def _write_preflight_artifacts(output_dir: Path, preflight_results: list[LocalPreflightResult]) -> None:
    rows = [item.to_dict() for item in preflight_results]
    _write_json(output_dir / "preflight.json", rows)
    errors = [item for item in rows if item.get("status") == ENV_SETUP_ERROR]
    _write_json(output_dir / "preflight_env_setup_errors.json", errors)


def _pilot_scope_statement(config: RepairPilotConfig) -> str:
    if _is_mock_dataset(config):
        return "This run uses mock instances and is intended only to validate repair-pilot plumbing."
    if _is_quixbugs_dataset(config):
        return QUIXBUGS_PILOT_SCOPE
    if _is_feedbackeval_dataset(config):
        return FEEDBACKEVAL_PILOT_SCOPE
    return _pilot_scope_statement_from_repo_filter(config.dataset.repo_filter)


def _pilot_scope_statement_from_repo_filter(repo_filter: str | None) -> str:
    if repo_filter == "matplotlib/matplotlib":
        return MATPLOTLIB_PILOT_SCOPE
    if repo_filter:
        return (
            f"This run is restricted to {repo_filter} instances only. It is intended to test whether SSR improves "
            "an environment-conditioned repair action in one repository, not to claim general SWE-bench improvement."
        )
    return REQUIRED_LIMITATION


def run_repair_pilot_instance(
    config: RepairPilotConfig,
    instance: SWEInstance,
    model: ModelClient,
    runner: Any,
) -> dict[str, Any]:
    reject_simulated_environment(config, instance)

    start_time = time.time()
    before_calls = model.model_calls
    print(f"[repair-pilot] {instance.instance_id}: preparing context checkout", flush=True)
    repo_path = runner.checkout_base_for_context(instance) if instance.source != "mock" else None
    context = build_repair_pilot_context(instance, repo_path, config)
    artifact_dir = Path(config.output_dir) / "artifacts" / _safe_path_name(instance.instance_id)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _write_json(artifact_dir / "instance.json", normalized_instance_dict(instance))

    initial_messages = initial_action_messages(instance, context)
    print(f"[repair-pilot] {instance.instance_id}: generating initial patch", flush=True)
    initial_completion = model.complete(
        initial_messages,
        temperature=config.model.temperature,
        max_tokens=config.model.max_tokens_initial_patch,
        response_format="json_object",
    )
    initial_data, initial_patch = extract_patch_from_json_response(initial_completion, ["patch"])
    _write_json(artifact_dir / "initial_action_prompt.json", {"messages": initial_messages})
    _write_json(artifact_dir / "initial_action_response.json", {"raw_completion": initial_completion, "parsed": initial_data})
    _write_text(artifact_dir / "initial_patch.diff", initial_patch)

    print(f"[repair-pilot] {instance.instance_id}: executing initial patch", flush=True)
    initial_execution = _execute_patch_with_optional_file_replacement(
        config,
        instance,
        model,
        runner,
        context,
        repo_path,
        initial_patch,
        label="initial",
        artifact_dir=artifact_dir,
    )
    initial_observation = build_environment_observation(initial_execution, instance, action="edit_code")
    _write_json(artifact_dir / "initial_environment_observation.json", initial_observation.to_dict())

    initial_resolved = initial_observation.test_status == "RESOLVED"
    initial_non_actionable = initial_observation.test_status in {"ERROR", "TIMEOUT", ENV_SETUP_ERROR}
    repair_needed = not initial_resolved and not initial_non_actionable
    repair_skipped = (config.repair.skip_if_initial_resolved and initial_resolved) or initial_non_actionable
    repair_skip_reason = (
        "initial_resolved"
        if initial_resolved
        else f"initial_{initial_observation.test_status.lower()}"
        if initial_non_actionable
        else ""
    )
    baseline_observation: EnvironmentObservation | None = None
    ssr_observation: EnvironmentObservation | None = None
    baseline_data: dict[str, Any] = {}
    ssr_initial_data: dict[str, Any] = {}
    ssr_refinement_data: dict[str, Any] = {}
    baseline_patch = ""
    ssr_revised_patch = ""
    ssr_steps: list[RepairPilotSocraticStep] = []
    ssr_resolves: dict[str, list[RepairPilotResolveAnswer]] = {}
    ssr_scores: list[RepairPilotConfidenceScore] = []
    weakest_step: RepairPilotSocraticStep | None = None
    weakest_score: RepairPilotConfidenceScore | None = None
    changed_patch = False

    if repair_skipped:
        _write_skipped_repair_artifacts(artifact_dir, repair_skip_reason)
    else:
        print(f"[repair-pilot] {instance.instance_id}: generating baseline repair", flush=True)
        baseline_messages = baseline_repair_messages(instance, context, initial_data, initial_patch, initial_observation)
        baseline_completion = model.complete(
            baseline_messages,
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens_repair,
            response_format="json_object",
        )
        baseline_data, baseline_patch = extract_patch_from_json_response(baseline_completion, ["revised_patch", "patch"])
        _write_json(artifact_dir / "baseline_repair_prompt.json", {"messages": baseline_messages})
        _write_json(artifact_dir / "baseline_repair_response.json", {"raw_completion": baseline_completion, "parsed": baseline_data})
        _write_text(artifact_dir / "baseline_repair_patch.diff", baseline_patch)

        print(f"[repair-pilot] {instance.instance_id}: executing baseline repair", flush=True)
        baseline_execution = _execute_patch_with_optional_file_replacement(
            config,
            instance,
            model,
            runner,
            context,
            repo_path,
            baseline_patch,
            label="baseline_repair",
            artifact_dir=artifact_dir,
        )
        baseline_observation = build_environment_observation(
            baseline_execution,
            instance,
            action="repair_patch",
        )
        _write_json(artifact_dir / "baseline_environment_observation.json", baseline_observation.to_dict())

        print(f"[repair-pilot] {instance.instance_id}: generating SSR repair proposal", flush=True)
        ssr_messages = ssr_repair_initial_messages(instance, context, initial_data, initial_patch, initial_observation, config)
        ssr_initial_completion = model.complete(
            ssr_messages,
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens_repair,
            response_format="json_object",
        )
        ssr_initial_data = parse_json_response(ssr_initial_completion)
        ssr_proposed_patch = extract_patch_from_data(ssr_initial_data, ["repair_proposal.proposed_patch", "proposed_patch"])
        ssr_steps = parse_socratic_steps(ssr_initial_data, max_steps=config.ssr.max_steps)
        _write_json(artifact_dir / "ssr_repair_initial_prompt.json", {"messages": ssr_messages})
        _write_json(artifact_dir / "ssr_repair_initial_response.json", {"raw_completion": ssr_initial_completion, "parsed": ssr_initial_data})
        _write_json(artifact_dir / "ssr_socratic_steps.json", [step.to_dict() for step in ssr_steps])

        resolve_artifacts: dict[str, Any] = {}
        confidence_artifacts: list[dict[str, Any]] = []
        for step_index, step in enumerate(ssr_steps):
            print(
                f"[repair-pilot] {instance.instance_id}: resolving SSR step "
                f"{step_index + 1}/{len(ssr_steps)} ({step.category})",
                flush=True,
            )
            step_resolves: list[RepairPilotResolveAnswer] = []
            step_artifacts: list[dict[str, Any]] = []
            previous_steps = ssr_steps[:step_index]
            for resolve_index in range(max(1, config.ssr.num_resolves)):
                resolve_messages = ssr_resolve_messages(
                    instance,
                    context,
                    initial_patch,
                    initial_observation,
                    previous_steps,
                    step,
                    resolve_index=resolve_index,
                )
                resolve_completion = model.complete(
                    resolve_messages,
                    temperature=config.model.temperature,
                    max_tokens=config.model.max_tokens_resolve,
                    response_format="json_object",
                )
                resolve_data = parse_json_response(resolve_completion)
                resolve_answer = RepairPilotResolveAnswer.from_dict(resolve_data)
                step_resolves.append(resolve_answer)
                step_artifacts.append(
                    {
                        "resolve_index": resolve_index,
                        "prompt": resolve_messages,
                        "raw_completion": resolve_completion,
                        "parsed": resolve_data,
                    }
                )
            ssr_resolves[str(step.step_id)] = step_resolves
            resolve_artifacts[str(step.step_id)] = {
                "step": step.to_dict(),
                "resolves": [answer.to_dict() for answer in step_resolves],
                "artifacts": step_artifacts,
            }

            if config.ssr.llm_confidence:
                score, score_artifact = score_step_with_llm(model, config, step, step_resolves)
            else:
                score = heuristic_repair_confidence(step, step_resolves)
                score_artifact = {"confidence": score.to_dict(), "mode": "heuristic"}
            ssr_scores.append(score)
            confidence_artifacts.append({"step": step.to_dict(), **score_artifact})

        _write_json(artifact_dir / "ssr_resolves.json", resolve_artifacts)
        _write_json(artifact_dir / "ssr_confidence_scores.json", [score.to_dict() for score in ssr_scores])

        if not ssr_scores:
            raise ValueError("SSR repair proposal did not produce any Socratic steps")
        weakest_score = select_weakest_repair_step(ssr_scores)
        weakest_step = next(step for step in ssr_steps if step.step_id == weakest_score.step_id)
        weakest_refs = ssr_resolves[str(weakest_step.step_id)]
        weakest_payload = {
            "weakest_step": weakest_step.to_dict(),
            "confidence": weakest_score.to_dict(),
            "reference_answers": [answer.to_dict() for answer in weakest_refs],
            "dominant_patch_implication": weakest_score.dominant_patch_implication,
            "disagreement_summary": weakest_score.explanation,
        }
        _write_json(artifact_dir / "ssr_weakest_step.json", weakest_payload)

        print(f"[repair-pilot] {instance.instance_id}: refining SSR repair", flush=True)
        refinement_messages = ssr_refinement_messages(
            instance,
            context,
            initial_patch,
            initial_observation,
            ssr_initial_data,
            ssr_steps,
            weakest_step,
            weakest_score,
            weakest_refs,
        )
        refinement_completion = model.complete(
            refinement_messages,
            temperature=config.model.temperature,
            max_tokens=config.model.max_tokens_ssr_refinement,
            response_format="json_object",
        )
        ssr_refinement_data, ssr_revised_patch = extract_patch_from_json_response(refinement_completion, ["ssr_revised_patch"])
        changed_patch = bool(
            ssr_refinement_data.get("changed_from_initial_repair", ssr_revised_patch.strip() != ssr_proposed_patch.strip())
        )
        _write_json(artifact_dir / "ssr_refinement_prompt.json", {"messages": refinement_messages})
        _write_json(
            artifact_dir / "ssr_refinement_response.json",
            {"raw_completion": refinement_completion, "parsed": ssr_refinement_data},
        )
        _write_text(artifact_dir / "ssr_revised_patch.diff", ssr_revised_patch)

        print(f"[repair-pilot] {instance.instance_id}: executing SSR repair", flush=True)
        ssr_execution = _execute_patch_with_optional_file_replacement(
            config,
            instance,
            model,
            runner,
            context,
            repo_path,
            ssr_revised_patch,
            label="ssr_repair",
            artifact_dir=artifact_dir,
        )
        ssr_observation = build_environment_observation(
            ssr_execution,
            instance,
            action="repair_patch",
        )
        _write_json(artifact_dir / "ssr_environment_observation.json", ssr_observation.to_dict())

    baseline_resolved = bool(baseline_observation and baseline_observation.test_status == "RESOLVED")
    ssr_resolved = bool(ssr_observation and ssr_observation.test_status == "RESOLVED")
    result = {
        "instance_id": instance.instance_id,
        "repo": instance.repo,
        "base_commit": instance.base_commit,
        "repair_needed": repair_needed,
        "initial": {
            "response": _without_large_patch(initial_data),
            "patch": initial_patch,
            "observation": initial_observation.to_dict(),
            "resolved": initial_resolved,
        },
        "baseline_repair": {
            "response": _without_large_patch(baseline_data),
            "patch": baseline_patch,
            "observation": baseline_observation.to_dict() if baseline_observation else None,
            "resolved": baseline_resolved,
            "skipped": repair_skipped,
        },
        "ssr_repair": {
            "initial_response": _without_large_patch(ssr_initial_data),
            "refinement_response": _without_large_patch(ssr_refinement_data),
            "patch": ssr_revised_patch,
            "observation": ssr_observation.to_dict() if ssr_observation else None,
            "resolved": ssr_resolved,
            "steps": [step.to_dict() for step in ssr_steps],
            "confidence_scores": [score.to_dict() for score in ssr_scores],
            "weakest_step": weakest_step.to_dict() if weakest_step else None,
            "weakest_confidence": weakest_score.to_dict() if weakest_score else None,
            "changed_patch": changed_patch,
            "skipped": repair_skipped,
        },
        "comparison": classify_repair_comparison(baseline_resolved, ssr_resolved, repair_needed=repair_needed),
        "model_calls": model.model_calls - before_calls,
        "runtime_seconds": time.time() - start_time,
        "artifact_dir": str(artifact_dir),
    }
    return result


def build_repair_pilot_context(
    instance: SWEInstance,
    repo_path: str | Path | None,
    config: RepairPilotConfig,
) -> dict[str, Any]:
    context = retrieve_context(instance, repo_path, config.to_retrieval_config())
    if repo_path is not None:
        root = Path(repo_path)
        _attach_line_numbered_snippets(context, root, instance, config)
        context["repo_tree"] = _repo_tree(root, max_entries=80)
    return context


def _preflight_execution_environment(config: RepairPilotConfig) -> None:
    if not _requires_real_test_execution(config):
        return
    if config.execution.mode != "docker":
        return
    if not config.execution.docker_required:
        return
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(
            "repair-pilot requires real Docker test execution, but Docker is not reachable. "
            "Start Docker Desktop or set execution.mode: local in a separate config if the target repos are "
            "installed locally."
        ) from exc
    if result.returncode != 0:
        detail = _summarize_text(result.stderr or result.stdout, max_chars=500)
        raise RuntimeError(
            "repair-pilot requires real Docker test execution, but Docker is not reachable. "
            f"Docker reported: {detail}"
        )


def reject_simulated_environment(config: RepairPilotConfig, instance: SWEInstance) -> None:
    if not config.environment.forbid_simulated_observations:
        return
    if instance.source == "mock":
        raise ValueError(
            "forbid_simulated_observations=true rejects mock instances because their patch/test feedback is simulated"
        )
    if not _requires_real_patch_execution(config):
        raise ValueError("repair-pilot requires real patch execution for non-mock instances")
    if not _requires_real_test_execution(config):
        raise ValueError("repair-pilot requires real test execution for non-mock instances")


def _execute_patch_with_optional_file_replacement(
    config: RepairPilotConfig,
    instance: SWEInstance,
    model: ModelClient,
    runner: Any,
    context: dict[str, Any],
    repo_path: str | Path | None,
    patch: str,
    *,
    label: str,
    artifact_dir: Path,
) -> CandidateExecutionResult:
    execution = runner.run_patch(instance, patch, label=label, allow_local_repair=True)
    if not _should_try_file_replacement_fallback(config, instance, execution, repo_path):
        return execution

    target_file = str(instance.extra.get("target_file") or "")
    original_path = Path(repo_path) / target_file if repo_path is not None else None
    if not target_file or original_path is None or not original_path.exists() or not original_path.is_file():
        return execution

    original_content = original_path.read_text(encoding="utf-8", errors="replace")
    raw_execution = execution.to_dict()
    messages = file_replacement_fallback_messages(
        instance,
        context,
        target_file,
        original_content,
        patch,
        raw_execution,
    )
    print(
        f"[repair-pilot] {instance.instance_id}: patch apply failed for {label}; requesting full-file replacement",
        flush=True,
    )
    try:
        completion = model.complete(
            messages,
            temperature=config.model.temperature,
            max_tokens=max(config.model.max_tokens_repair, config.model.max_tokens_ssr_refinement),
            response_format="json_object",
        )
        data = parse_json_response(completion)
    except Exception as exc:
        _write_json(
            artifact_dir / f"{label}_file_replacement_response.json",
            {"error": str(exc), "fallback_failed": True},
        )
        return execution
    replacement_content = _extract_replacement_file_content(data)
    replacement_diff = _replacement_unified_diff(target_file, original_content, replacement_content)
    _write_json(artifact_dir / f"{label}_file_replacement_prompt.json", {"messages": messages})
    _write_json(
        artifact_dir / f"{label}_file_replacement_response.json",
        {"raw_completion": completion, "parsed": _without_large_file_contents(data)},
    )
    _write_text(artifact_dir / f"{label}_file_replacement_patch.diff", replacement_diff)
    if not replacement_diff:
        return execution

    fallback_execution = runner.run_patch(
        instance,
        replacement_diff,
        label=label,
        allow_local_repair=True,
    )
    patch_result = fallback_execution.patch_result or {}
    patch_result["file_replacement_fallback"] = {
        "attempted": True,
        "target_file": target_file,
        "original_patch_status": classify_patch_status(raw_execution),
        "original_status": raw_execution.get("status"),
    }
    fallback_execution.patch_result = patch_result
    return fallback_execution


def _should_try_file_replacement_fallback(
    config: RepairPilotConfig,
    instance: SWEInstance,
    execution: CandidateExecutionResult,
    repo_path: str | Path | None,
) -> bool:
    if not config.repair.file_replacement_fallback:
        return False
    if repo_path is None:
        return False
    if instance.source == "mock":
        return False
    patch_status = classify_patch_status(execution.to_dict())
    return patch_status in {
        PatchStatus.FAILED_PARSE.value,
        PatchStatus.FAILED_APPLY.value,
        PatchStatus.REPAIR_FAILED.value,
    }


def file_replacement_fallback_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    target_file: str,
    original_content: str,
    failed_patch: str,
    execution: dict[str, Any],
) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_file_replacement

The previous unified diff failed to apply. Produce the complete replacement contents for the single target
file, not a diff. The harness will generate and apply a real unified diff locally from your replacement.

Return strict JSON:
{{
  "target_file": "{target_file}",
  "diagnosis": "brief reason the file should change",
  "file_contents": "complete replacement contents of {target_file}"
}}

Rules:
- Edit only {target_file}.
- Do not edit tests.
- Do not use or mention files under correct_python_programs/.
- Preserve imports, helper classes, docstrings, and public function names unless changing them is required by the failed tests.
- Return the entire file contents, including unchanged lines.

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Original {target_file} contents:
```python
{original_content}
```

Failed patch:
```diff
{failed_patch}
```

Patch application result:
{json.dumps(execution, indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def _extract_replacement_file_content(data: dict[str, Any]) -> str:
    for key in ["file_contents", "target_file_contents", "contents"]:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return _strip_fenced_code(value)
    return ""


def _strip_fenced_code(value: str) -> str:
    text = value.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:python|py)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.rstrip() + "\n"


def _replacement_unified_diff(target_file: str, original_content: str, replacement_content: str) -> str:
    if not replacement_content or replacement_content == original_content:
        return ""
    original_lines = original_content.splitlines()
    replacement_lines = replacement_content.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            original_lines,
            replacement_lines,
            fromfile=f"a/{target_file}",
            tofile=f"b/{target_file}",
            lineterm="",
            n=3,
        )
    )
    if not diff_lines:
        return ""
    return f"diff --git a/{target_file} b/{target_file}\n" + "\n".join(diff_lines) + "\n"


def _without_large_file_contents(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    clean = dict(data)
    for key in ["file_contents", "target_file_contents", "contents"]:
        if key in clean:
            clean[key] = "[stored separately]"
    return clean


def initial_action_messages(instance: SWEInstance, context: dict[str, Any]) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_initial_action

Generate the initial code-edit action for this constrained code-repair pilot.

Return strict JSON:
{{
  "diagnosis": "concise public diagnosis",
  "repair_plan": ["step 1", "step 2"],
  "patch": "unified diff",
  "test_plan": ["test or check to run"],
  "confidence": 0.0
}}

The action under test is edit_code(diff). Use concise public engineering claims only. Do not use or request a gold patch.

{PATCH_FORMAT_RULES}
For isolated FeedbackEval-style problems, modify the target source file (usually solution.py) only and do not change tests.
If you cannot produce a valid unified diff, return only replacement contents for the target source file and the harness will convert it.

{_instance_block(instance)}

Repository context:
{_context_block(context)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def baseline_repair_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    initial_action: dict[str, Any],
    initial_patch: str,
    observation: EnvironmentObservation,
) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_baseline_repair

The initial edit_code(diff) action was executed in the real environment and failed. Produce exactly one
environment-conditioned repair_patch(previous_patch, test_feedback) action.

Return strict JSON:
{{
  "revised_diagnosis": "concise public diagnosis",
  "why_initial_patch_failed": "brief explanation",
  "repair_plan": ["step 1", "step 2"],
  "revised_patch": "unified diff",
  "test_plan": ["test or check to run"],
  "confidence": 0.0
}}

Use only the problem statement, repository context, previous patch, and actual environment observation below.
Do not use a gold patch. Do not invent test feedback.

{PATCH_FORMAT_RULES}
For isolated FeedbackEval-style problems, modify the target source file (usually solution.py) only and do not change tests.
If you cannot produce a valid unified diff, return only replacement contents for the target source file and the harness will convert it.

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Initial action:
{json.dumps(_without_large_patch(initial_action), indent=2)}

Initial patch:
{initial_patch}

Actual environment observation:
{json.dumps(observation.to_dict(), indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def ssr_repair_initial_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    initial_action: dict[str, Any],
    initial_patch: str,
    observation: EnvironmentObservation,
    config: RepairPilotConfig,
) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_ssr_proposal

Given the same actual environment feedback as the baseline repair condition, produce one repair proposal and
up to {config.ssr.max_steps} public Socratic steps. The Socratic steps are auditable debugging claims, not
hidden chain-of-thought.

Return strict JSON:
{{
  "repair_proposal": {{
    "revised_diagnosis": "concise public diagnosis",
    "why_initial_patch_failed": "brief explanation",
    "proposed_patch": "unified diff",
    "confidence": 0.0
  }},
  "socratic_steps": [
    {{
      "step_id": 1,
      "sub_question": "What did the environment feedback reveal?",
      "sub_answer": "...",
      "category": "failure_interpretation"
    }}
  ]
}}

Valid categories: {", ".join(sorted(VALID_STEP_CATEGORIES))}.
Do not use a gold patch. Do not invent environment observations.

{PATCH_FORMAT_RULES}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Initial action:
{json.dumps(_without_large_patch(initial_action), indent=2)}

Initial patch:
{initial_patch}

Actual environment observation:
{json.dumps(observation.to_dict(), indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def ssr_resolve_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    initial_patch: str,
    observation: EnvironmentObservation,
    previous_steps: list[RepairPilotSocraticStep],
    step: RepairPilotSocraticStep,
    *,
    resolve_index: int,
) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_socratic_resolve

Independently re-solve one Socratic sub-question for the constrained repair pilot. This is resolve attempt
{resolve_index}. Use concise public engineering claims only.

Return strict JSON:
{{
  "sub_answer": "...",
  "confidence": 0.0,
  "patch_implication": "what this implies for the revised patch",
  "likely_failure_modes": ["..."],
  "supporting_evidence": ["..."],
  "contradicting_evidence": ["..."]
}}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Initial failed patch:
{initial_patch}

Actual environment observation from failed initial patch:
{json.dumps(observation.to_dict(), indent=2)}

Previous Socratic steps:
{json.dumps([item.to_dict() for item in previous_steps], indent=2)}

Current sub-question:
{step.sub_question}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def repair_pilot_confidence_messages(
    step: RepairPilotSocraticStep,
    references: list[RepairPilotResolveAnswer],
) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_confidence

Compare the original Socratic sub-answer to the independent reference answers.

Return strict JSON:
{{
  "step_id": {step.step_id},
  "confidence": 0.0,
  "agreement_count": 0,
  "disagreement_count": 0,
  "dominant_answer": "...",
  "dominant_patch_implication": "...",
  "dominant_failure_modes": ["..."],
  "should_refine": true,
  "explanation": "brief explanation"
}}

Original Socratic step:
{json.dumps(step.to_dict(), indent=2)}

Reference answers:
{json.dumps([answer.to_dict() for answer in references], indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def ssr_refinement_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    initial_patch: str,
    observation: EnvironmentObservation,
    ssr_proposal: dict[str, Any],
    steps: list[RepairPilotSocraticStep],
    weakest_step: RepairPilotSocraticStep,
    weakest_score: RepairPilotConfidenceScore,
    weakest_references: list[RepairPilotResolveAnswer],
) -> list[dict[str, str]]:
    user = f"""TASK: repair_pilot_ssr_refinement

Revise the SSR repair proposal once using targeted Socratic feedback from the lowest-confidence step.
This is the SSR-guided repair_patch(previous_patch, test_feedback, socratic_feedback) action.

Return strict JSON:
{{
  "ssr_revised_diagnosis": "...",
  "ssr_reason_initial_repair_was_weak": "...",
  "ssr_revised_patch": "unified diff",
  "test_plan": ["..."],
  "confidence": 0.0,
  "changed_from_initial_repair": true,
  "reason_for_change": "..."
}}

Use only the actual environment observation and Socratic feedback below. Do not use a gold patch. Do not
invent new test feedback.

{PATCH_FORMAT_RULES}
For isolated FeedbackEval-style problems, modify the target source file (usually solution.py) only and do not change tests.
If you cannot produce a valid unified diff, return only replacement contents for the target source file and the harness will convert it.

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Initial failed patch:
{initial_patch}

Actual environment observation:
{json.dumps(observation.to_dict(), indent=2)}

SSR repair proposal:
{json.dumps(ssr_proposal, indent=2)}

Socratic steps:
{json.dumps([step.to_dict() for step in steps], indent=2)}

Weakest step:
{json.dumps(weakest_step.to_dict(), indent=2)}

Weakest step confidence:
{json.dumps(weakest_score.to_dict(), indent=2)}

Reference answers for weakest step:
{json.dumps([answer.to_dict() for answer in weakest_references], indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def parse_json_response(text: str) -> dict[str, Any]:
    return extract_json(text)


def extract_patch_from_json_response(text: str, field_paths: list[str]) -> tuple[dict[str, Any], str]:
    data = parse_json_response(text)
    return data, extract_patch_from_data(data, field_paths)


def extract_patch_from_data(data: dict[str, Any], field_paths: list[str]) -> str:
    for field_path in field_paths:
        value = _get_path(data, field_path)
        if isinstance(value, str) and value.strip():
            return extract_unified_diff(value)
    return ""


def parse_socratic_steps(data: dict[str, Any], *, max_steps: int) -> list[RepairPilotSocraticStep]:
    raw_steps = data.get("socratic_steps", [])
    if not isinstance(raw_steps, list):
        return []
    return [RepairPilotSocraticStep.from_dict(item) for item in raw_steps[: max(0, max_steps)] if isinstance(item, dict)]


def build_environment_observation(
    execution: CandidateExecutionResult | dict[str, Any],
    instance: SWEInstance,
    *,
    action: str,
) -> EnvironmentObservation:
    raw = execution.to_dict() if isinstance(execution, CandidateExecutionResult) else dict(execution)
    patch_status = classify_patch_status(raw)
    test_status = classify_test_status(raw)
    stdout = str(raw.get("stdout", "") or "")
    stderr = str(raw.get("stderr", "") or "")
    f2p_total = int(raw.get("fail_to_pass_total", len(instance.fail_to_pass)) or 0)
    p2p_total = int(raw.get("pass_to_pass_total", len(instance.pass_to_pass)) or 0)
    f2p_passed = raw.get("fail_to_pass_passed")
    p2p_passed = raw.get("pass_to_pass_passed")
    if f2p_passed is None:
        f2p_passed = f2p_total if bool(raw.get("fail_to_pass_success", False)) else 0
    if p2p_passed is None:
        p2p_passed = p2p_total if bool(raw.get("pass_to_pass_success", False)) else 0
    return EnvironmentObservation(
        action=action,
        patch_status=patch_status,
        test_status=test_status,
        stdout_summary=_summarize_text(stdout),
        stderr_summary=_summarize_text(stderr),
        failure_summary=_failure_summary(raw, stdout, stderr),
        stdout=stdout,
        stderr=stderr,
        fail_to_pass_passed=int(f2p_passed),
        fail_to_pass_total=f2p_total,
        pass_to_pass_passed=int(p2p_passed),
        pass_to_pass_total=p2p_total,
    )


def classify_patch_status(execution: dict[str, Any]) -> str:
    status = execution.get("patch_status")
    if not status and isinstance(execution.get("patch_result"), dict):
        status = execution["patch_result"].get("status")
    status = str(status or PatchStatus.FAILED_PARSE.value)
    if status in {item.value for item in PatchStatus}:
        return status
    return PatchStatus.FAILED_APPLY.value


def classify_test_status(execution: dict[str, Any]) -> str:
    patch_status = classify_patch_status(execution)
    if patch_status not in {PatchStatus.APPLIED.value, PatchStatus.REPAIRED_AND_APPLIED.value}:
        return "PATCH_FAILED"
    status = str(execution.get("status", "ERROR"))
    if status == "RESOLVED":
        return "RESOLVED"
    if status == "TIMEOUT":
        return "TIMEOUT"
    if status == ENV_SETUP_ERROR:
        return ENV_SETUP_ERROR
    if status in {"PATCH_FAILED", "INVALID_FORMAT"}:
        return "PATCH_FAILED"
    if status == "ERROR":
        return "ERROR"
    return "TEST_FAILED"


def heuristic_repair_confidence(
    step: RepairPilotSocraticStep,
    references: list[RepairPilotResolveAnswer],
    *,
    threshold: float = 0.62,
) -> RepairPilotConfidenceScore:
    original = step.sub_answer
    answer_similarities = [_token_similarity(original, ref.sub_answer) for ref in references]
    implication_similarities = [_token_similarity(original, ref.patch_implication) for ref in references]
    composite_scores = [
        max(answer_score, implication_score)
        for answer_score, implication_score in zip(answer_similarities, implication_similarities)
    ]
    agreement_count = sum(1 for score in composite_scores if score >= 0.55)
    disagreement_count = max(0, len(references) - agreement_count)
    mean_reference_confidence = sum(ref.confidence for ref in references) / len(references) if references else 0.0
    name_agreement = _name_agreement(original, references)
    semantic = sum(composite_scores) / len(composite_scores) if composite_scores else 0.0
    confidence = 0.45 * semantic
    confidence += 0.20 * (agreement_count / len(references) if references else 0.0)
    confidence += 0.25 * mean_reference_confidence
    confidence += 0.10 * name_agreement
    confidence = _clamp_float(confidence)
    dominant_failure_modes = [
        item
        for item, _ in Counter(mode for ref in references for mode in ref.likely_failure_modes).most_common(5)
    ]
    return RepairPilotConfidenceScore(
        step_id=step.step_id,
        confidence=confidence,
        agreement_count=agreement_count,
        disagreement_count=disagreement_count,
        dominant_answer=_dominant([ref.sub_answer for ref in references]),
        dominant_patch_implication=_dominant([ref.patch_implication for ref in references]),
        dominant_failure_modes=dominant_failure_modes,
        should_refine=confidence < threshold,
        explanation=(
            f"Heuristic confidence from answer/patch-implication agreement={agreement_count}, "
            f"disagreements={disagreement_count}, mean_reference_confidence={mean_reference_confidence:.3f}, "
            f"name_agreement={name_agreement:.3f}."
        ),
    )


def score_step_with_llm(
    model: ModelClient,
    config: RepairPilotConfig,
    step: RepairPilotSocraticStep,
    references: list[RepairPilotResolveAnswer],
) -> tuple[RepairPilotConfidenceScore, dict[str, Any]]:
    messages = repair_pilot_confidence_messages(step, references)
    completion = model.complete(
        messages,
        temperature=0.0,
        max_tokens=config.model.max_tokens_confidence,
        response_format="json_object",
    )
    data = parse_json_response(completion)
    score = RepairPilotConfidenceScore.from_dict(data)
    return score, {"confidence_prompt": messages, "confidence_completion": completion, "confidence": score.to_dict()}


def select_weakest_repair_step(scores: list[RepairPilotConfidenceScore]) -> RepairPilotConfidenceScore:
    if not scores:
        raise ValueError("Cannot select weakest Socratic step from an empty score list")
    return min(scores, key=lambda item: (item.confidence, item.step_id))


def classify_repair_comparison(
    baseline_resolved: bool,
    ssr_resolved: bool,
    *,
    repair_needed: bool,
) -> str:
    if not repair_needed:
        return "not_needed"
    if ssr_resolved and not baseline_resolved:
        return "ssr_win"
    if baseline_resolved and not ssr_resolved:
        return "ssr_loss"
    if ssr_resolved and baseline_resolved:
        return "tie_resolved"
    return "tie_failed"


def compute_repair_pilot_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    sample_size = len(results)
    repair_results = [result for result in results if result.get("repair_needed", False)]
    repair_count = len(repair_results)
    baseline_success = sum(1 for result in repair_results if result["baseline_repair"]["resolved"])
    ssr_success = sum(1 for result in repair_results if result["ssr_repair"]["resolved"])
    initial_resolved = sum(1 for result in results if result["initial"]["resolved"])
    initial_env_setup_error_count = sum(
        1 for result in results if _observation_status(result["initial"]["observation"]) == ENV_SETUP_ERROR
    )
    initial_error_count = sum(1 for result in results if _observation_status(result["initial"]["observation"]) == "ERROR")
    initial_timeout_count = sum(1 for result in results if _observation_status(result["initial"]["observation"]) == "TIMEOUT")
    comparisons = Counter(result.get("comparison", "") for result in repair_results)
    lowest_confidences = [
        result["ssr_repair"]["weakest_confidence"]["confidence"]
        for result in repair_results
        if result["ssr_repair"].get("weakest_confidence")
    ]
    changed_count = sum(1 for result in repair_results if result["ssr_repair"].get("changed_patch", False))

    return {
        "sample_size": sample_size,
        "repair_needed_count": repair_count,
        "initial_env_setup_error_count": initial_env_setup_error_count,
        "initial_error_count": initial_error_count,
        "initial_timeout_count": initial_timeout_count,
        "non_actionable_initial_count": initial_env_setup_error_count + initial_error_count + initial_timeout_count,
        "initial_resolve_rate": _rate(initial_resolved, sample_size),
        "baseline_repair_resolve_rate": _rate(baseline_success, repair_count),
        "ssr_repair_resolve_rate": _rate(ssr_success, repair_count),
        "baseline_repair_success_count": baseline_success,
        "ssr_repair_success_count": ssr_success,
        "ssr_win_count": comparisons["ssr_win"],
        "ssr_loss_count": comparisons["ssr_loss"],
        "tie_resolved_count": comparisons["tie_resolved"],
        "tie_failed_count": comparisons["tie_failed"],
        "net_ssr_correction": comparisons["ssr_win"] - comparisons["ssr_loss"],
        "patch_parse_failure_rate_initial": _patch_failure_rate(results, "initial", {PatchStatus.FAILED_PARSE.value}),
        "patch_parse_failure_rate_baseline_repair": _patch_failure_rate(
            repair_results,
            "baseline_repair",
            {PatchStatus.FAILED_PARSE.value},
        ),
        "patch_parse_failure_rate_ssr_repair": _patch_failure_rate(
            repair_results,
            "ssr_repair",
            {PatchStatus.FAILED_PARSE.value},
        ),
        "patch_apply_failure_rate_initial": _patch_failure_rate(
            results,
            "initial",
            {PatchStatus.FAILED_APPLY.value, PatchStatus.REPAIR_FAILED.value},
        ),
        "patch_apply_failure_rate_baseline_repair": _patch_failure_rate(
            repair_results,
            "baseline_repair",
            {PatchStatus.FAILED_APPLY.value, PatchStatus.REPAIR_FAILED.value},
        ),
        "patch_apply_failure_rate_ssr_repair": _patch_failure_rate(
            repair_results,
            "ssr_repair",
            {PatchStatus.FAILED_APPLY.value, PatchStatus.REPAIR_FAILED.value},
        ),
        "mean_lowest_step_confidence": _mean(lowest_confidences),
        "changed_patch_rate": _rate(changed_count, repair_count),
        "mean_model_calls_per_instance": _mean([float(result.get("model_calls", 0)) for result in results]),
        "mean_runtime_per_instance": _mean([float(result.get("runtime_seconds", 0.0)) for result in results]),
        "fail_to_pass_improvement_initial_to_baseline": _mean(
            [_f2p_delta(result, "baseline_repair") for result in repair_results]
        ),
        "fail_to_pass_improvement_initial_to_ssr": _mean(
            [_f2p_delta(result, "ssr_repair") for result in repair_results]
        ),
        "pass_to_pass_regression_count_baseline_repair": _p2p_regression_count(repair_results, "baseline_repair"),
        "pass_to_pass_regression_count_ssr_repair": _p2p_regression_count(repair_results, "ssr_repair"),
        "limitation": REQUIRED_LIMITATION,
        "agentic_scope": REQUIRED_AGENTIC_SCOPE,
    }


def write_summary_markdown(summary: dict[str, Any], results: list[dict[str, Any]], path: str | Path) -> None:
    sample_ids = [result["instance_id"] for result in results]
    changed_examples = [
        result["instance_id"]
        for result in results
        if result.get("repair_needed") and result["ssr_repair"].get("changed_patch", False)
    ][:5]
    hurt_examples = [
        result["instance_id"]
        for result in results
        if result.get("comparison") in {"ssr_loss", "tie_failed"}
    ][:5]
    weakest_categories = Counter(
        (result["ssr_repair"].get("weakest_step") or {}).get("category", "none")
        for result in results
        if result.get("repair_needed")
    )
    lines = [
        "# Minimal SSR Repair Pilot Summary",
        "",
        REQUIRED_AGENTIC_SCOPE,
        "",
        str(summary.get("scope") or _pilot_scope_statement_from_repo_filter(None)),
        "",
        REQUIRED_LIMITATION,
        "",
        "## Sample IDs",
        "",
        *[f"- {instance_id}" for instance_id in sample_ids],
        "",
        "## Outcomes",
        "",
        f"- Initial resolve rate: {summary['initial_resolve_rate']:.3f}",
        f"- Baseline repair resolve rate: {summary['baseline_repair_resolve_rate']:.3f}",
        f"- SSR repair resolve rate: {summary['ssr_repair_resolve_rate']:.3f}",
        f"- Initial environment setup/errors/timeouts excluded from repair: "
        f"{summary.get('initial_env_setup_error_count', 0)} env setup, "
        f"{summary['initial_error_count']} errors, {summary['initial_timeout_count']} timeouts",
        f"- Target repair-needed sampling: {summary.get('target_repair_needed', False)}",
        f"- Runnable candidates executed but skipped from repair-needed sample: "
        f"{summary.get('skipped_initial_resolved_or_non_actionable_count', 0)}",
        f"- Local preflight skipped as ENV_SETUP_ERROR: "
        f"{(summary.get('preflight') or {}).get('env_setup_error_count', 0)}",
        f"- SSR wins/losses/ties: {summary['ssr_win_count']} wins, {summary['ssr_loss_count']} losses, "
        f"{summary['tie_resolved_count']} tie resolved, {summary['tie_failed_count']} tie failed",
        f"- Net SSR correction: {summary['net_ssr_correction']}",
        "",
        "## Per-Sample Outcomes",
        "",
    ]
    for result in results:
        baseline_status = _observation_status(result["baseline_repair"].get("observation"))
        ssr_status = _observation_status(result["ssr_repair"].get("observation"))
        lines.append(
            f"- {result['instance_id']}: initial={_observation_status(result['initial']['observation'])}, "
            f"baseline={baseline_status}, ssr={ssr_status}, comparison={result.get('comparison')}"
        )
    lines.extend(
        [
            "",
            "## Patch Application Failures",
            "",
            f"- Initial parse/apply failure rates: {summary['patch_parse_failure_rate_initial']:.3f} parse, "
            f"{summary['patch_apply_failure_rate_initial']:.3f} apply",
            f"- Baseline repair parse/apply failure rates: "
            f"{summary['patch_parse_failure_rate_baseline_repair']:.3f} parse, "
            f"{summary['patch_apply_failure_rate_baseline_repair']:.3f} apply",
            f"- SSR repair parse/apply failure rates: {summary['patch_parse_failure_rate_ssr_repair']:.3f} parse, "
            f"{summary['patch_apply_failure_rate_ssr_repair']:.3f} apply",
            "",
            "## Lowest-Confidence Socratic Step Categories",
            "",
        ]
    )
    if weakest_categories:
        lines.extend(f"- {category}: {count}" for category, count in sorted(weakest_categories.items()))
    else:
        lines.append("- none: 0")
    lines.extend(
        [
            "",
            "## Patch Changes",
            "",
            "- Examples where SSR changed the patch: "
            + (", ".join(changed_examples) if changed_examples else "none recorded"),
            "- Examples where SSR hurt or failed: " + (", ".join(hurt_examples) if hurt_examples else "none recorded"),
            "",
            "## Limitations",
            "",
            "- Sample size is 5 by default, so this is a pilot sanity check and not statistical evidence.",
            "- The gold patch is never used for generation or refinement.",
            "- Test feedback is included only after the initial patch is actually executed in the environment.",
        ]
    )
    _write_text(Path(path), "\n".join(lines) + "\n")


def normalized_instance_dict(instance: SWEInstance) -> dict[str, Any]:
    return {
        "instance_id": instance.instance_id,
        "repo": instance.repo,
        "base_commit": instance.base_commit,
        "problem_statement": instance.problem_statement,
        "hints_text": instance.hints_text,
        "test_patch": instance.test_patch,
        "fail_to_pass": instance.fail_to_pass,
        "pass_to_pass": instance.pass_to_pass,
    }


def _instance_block(instance: SWEInstance) -> str:
    parts = [
        f"Instance ID: {instance.instance_id}",
        f"Repo: {instance.repo}",
        f"Base commit: {instance.base_commit}",
        f"Problem statement:\n{instance.problem_statement}",
        f"Hints allowed by config:\n{instance.hints_text or ''}",
        f"Fail-to-pass tests: {json.dumps(instance.fail_to_pass)}",
        f"Pass-to-pass tests: {json.dumps(instance.pass_to_pass)}",
    ]
    if instance.extra.get("buggy_code"):
        parts.append(f"Buggy source:\n{instance.extra['buggy_code']}")
    if instance.extra.get("test_code"):
        parts.append(f"Test code:\n{instance.extra['test_code']}")
    return "\n".join(parts)


def _context_block(context: dict[str, Any]) -> str:
    parts: list[str] = []
    snippets = context.get("snippets", [])
    if snippets:
        for item in snippets:
            numbered = item.get("line_numbered_text")
            if numbered:
                parts.append(
                    f"FILE: {item.get('path', '')}\n"
                    "Source excerpt with 1-based line numbers. Use these line numbers to form numeric "
                    "unified-diff hunk headers, but do not include the line-number prefix in patch lines.\n"
                    f"{numbered}"
                )
            else:
                parts.append(f"FILE: {item.get('path', '')}\n{item.get('text', '')}")
    repo_tree = context.get("repo_tree")
    if repo_tree:
        parts.append("Repository tree:\n" + "\n".join(str(item) for item in repo_tree))
    if not parts:
        return "No repository snippets were retrieved."
    return "\n\n".join(parts)


def _attach_line_numbered_snippets(
    context: dict[str, Any],
    root: Path,
    instance: SWEInstance,
    config: RepairPilotConfig,
) -> None:
    max_chars = max(2500, int(config.repo.context_budget_tokens * 4 / max(1, config.repo.retrieval_top_k)))
    terms = _problem_terms_for_context(instance.problem_statement)
    for item in context.get("snippets", []):
        rel_path = item.get("path")
        if not rel_path:
            continue
        path = root / str(rel_path)
        if not path.exists() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        item["line_numbered_text"] = _line_numbered_relevant_excerpt(text, terms, max_chars=max_chars)


def _problem_terms_for_context(problem_statement: str) -> set[str]:
    terms = {
        term.lower()
        for term in re.findall(r"[A-Za-z_][A-Za-z0-9_]+", problem_statement)
        if len(term) > 2
    }
    # Common identifiers in Django migration rename bugs are crucial patch anchors.
    if {"foreignkey", "to_field", "renamefield"} & terms or "to_field" in problem_statement.lower():
        terms.update({"RenameField", "state_forwards", "to_fields", "field_name", "remote_field"})
    return {term.lower() for term in terms}


def _line_numbered_relevant_excerpt(text: str, terms: set[str], *, max_chars: int) -> str:
    lines = text.splitlines()
    numbered_full = _format_numbered_lines(lines, 0, len(lines))
    if len(numbered_full) <= max_chars:
        return numbered_full

    scored: list[tuple[int, int]] = []
    for index, line in enumerate(lines):
        lowered = line.lower()
        score = sum(1 for term in terms if term and term in lowered)
        if re.search(r"^\s*(class|def)\s+", line):
            score += 2
        if score > 0:
            scored.append((score, index))
    if not scored:
        return _format_numbered_lines(lines, 0, min(len(lines), 160))[:max_chars]

    scored.sort(key=lambda item: (-item[0], item[1]))
    windows: list[tuple[int, int]] = []
    approx_window_lines = 70
    for _score, index in scored:
        start = max(0, index - approx_window_lines // 3)
        end = min(len(lines), start + approx_window_lines)
        start = max(0, end - approx_window_lines)
        if any(not (end <= existing_start or start >= existing_end) for existing_start, existing_end in windows):
            continue
        windows.append((start, end))
        candidate = _join_numbered_windows(lines, windows)
        if len(candidate) >= max_chars * 0.85 or len(windows) >= 4:
            break
    return _join_numbered_windows(lines, sorted(windows))[:max_chars]


def _join_numbered_windows(lines: list[str], windows: list[tuple[int, int]]) -> str:
    return "\n\n# ...\n\n".join(_format_numbered_lines(lines, start, end) for start, end in windows)


def _format_numbered_lines(lines: list[str], start: int, end: int) -> str:
    width = len(str(max(1, end)))
    return "\n".join(f"{index + 1:>{width}}: {lines[index]}" for index in range(start, end))


def _repo_tree(root: Path, *, max_entries: int) -> list[str]:
    entries: list[str] = []
    for path in root.rglob("*"):
        if len(entries) >= max_entries:
            break
        rel = path.relative_to(root)
        if any(part in {".git", "__pycache__", ".tox", ".venv", "node_modules"} for part in rel.parts):
            continue
        if path.is_file():
            entries.append(str(rel).replace("\\", "/"))
    return entries


def _write_skipped_repair_artifacts(artifact_dir: Path, reason: str) -> None:
    skipped = {"skipped": True, "reason": reason}
    for filename in [
        "baseline_repair_prompt.json",
        "baseline_repair_response.json",
        "baseline_environment_observation.json",
        "ssr_repair_initial_prompt.json",
        "ssr_repair_initial_response.json",
        "ssr_socratic_steps.json",
        "ssr_resolves.json",
        "ssr_confidence_scores.json",
        "ssr_weakest_step.json",
        "ssr_refinement_prompt.json",
        "ssr_refinement_response.json",
        "ssr_environment_observation.json",
    ]:
        _write_json(artifact_dir / filename, skipped)
    _write_text(artifact_dir / "baseline_repair_patch.diff", "")
    _write_text(artifact_dir / "ssr_revised_patch.diff", "")


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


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


def _dataset_source_from_name(name: str, local_jsonl: str | None) -> str:
    if local_jsonl:
        return "local_jsonl"
    lowered = name.lower()
    if name == "mock" or lowered == "mock":
        return "mock"
    if "quixbugs" in lowered:
        return "quixbugs_python"
    if "verified" in lowered:
        return "swebench_verified"
    if "lite" in lowered:
        return "swebench_lite"
    return "swebench_lite"


def _get_path(data: dict[str, Any], field_path: str) -> Any:
    current: Any = data
    for part in field_path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _without_large_patch(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {}
    clean = {}
    for key, value in data.items():
        if key in {"patch", "revised_patch", "proposed_patch", "ssr_revised_patch"}:
            clean[key] = "[stored separately]"
        elif isinstance(value, dict):
            clean[key] = _without_large_patch(value)
        else:
            clean[key] = value
    return clean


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


def _summarize_text(text: str, *, max_chars: int = 2000) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _failure_summary(raw: dict[str, Any], stdout: str, stderr: str) -> str:
    status = str(raw.get("status", ""))
    combined = "\n".join(part for part in [stdout, stderr] if part)
    interesting = []
    for line in combined.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if any(
            token in lowered
            for token in [
                "failed",
                "invalid",
                "error",
                "assert",
                "traceback",
                "timeout",
                "no module named",
                "modulenotfounderror",
                "importerror",
                "command not found",
            ]
        ):
            interesting.append(stripped)
    if interesting:
        return _summarize_text("\n".join(interesting[-25:]))
    return status or "No failure output was captured."


def _dominant(values: list[str]) -> str:
    if not values:
        return ""
    normalized = Counter(_normalize(value) for value in values)
    winner, _ = normalized.most_common(1)[0]
    for value in values:
        if _normalize(value) == winner:
            return value
    return values[0]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def _token_similarity(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"[a-z0-9_./:+-]+", left.lower()))
    right_tokens = set(re.findall(r"[a-z0-9_./:+-]+", right.lower()))
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    precision = intersection / len(left_tokens)
    recall = intersection / len(right_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _name_agreement(original: str, references: list[RepairPilotResolveAnswer]) -> float:
    names = set(re.findall(r"\b[\w./-]+\.(?:py|js|ts|java|go|rs|c|cpp|h)\b|\b[A-Za-z_][A-Za-z0-9_]*::[A-Za-z_][A-Za-z0-9_]*\b", original))
    if not names:
        return 0.5
    evidence = " ".join(f"{ref.sub_answer} {ref.patch_implication}" for ref in references)
    hits = sum(1 for name in names if name in evidence)
    return hits / len(names)


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _patch_failure_rate(results: list[dict[str, Any]], key: str, failure_statuses: set[str]) -> float:
    if not results:
        return 0.0
    failed = 0
    for result in results:
        observation = result[key].get("observation")
        if observation and observation.get("patch_status") in failure_statuses:
            failed += 1
    return failed / len(results)


def _f2p_delta(result: dict[str, Any], repair_key: str) -> float:
    initial_obs = result["initial"]["observation"]
    repair_obs = result[repair_key].get("observation") or {}
    return float(repair_obs.get("fail_to_pass_passed", 0) - initial_obs.get("fail_to_pass_passed", 0))


def _p2p_regression_count(results: list[dict[str, Any]], repair_key: str) -> int:
    count = 0
    for result in results:
        observation = result[repair_key].get("observation") or {}
        total = observation.get("pass_to_pass_total", 0)
        if total and observation.get("pass_to_pass_passed", 0) < total:
            count += 1
    return count


def _observation_status(observation: dict[str, Any] | None) -> str:
    if not observation:
        return "not_needed"
    return str(observation.get("test_status", "unknown"))


def _safe_path_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)
