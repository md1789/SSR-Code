from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Callable

from .config import DatasetConfig, ExecutionConfig
from .patching import (
    PatchStatus,
    apply_patch_to_repo,
    extract_unified_diff,
    unified_diff_diagnostics,
    validate_unified_diff,
)
from .sandbox import CommandResult, SandboxRunner
from .ssr.schemas import SWEInstance
from .swebench_runner import CandidateExecutionResult, _is_test_environment_error


class FeedbackEvalRunner:
    """Runner for FeedbackEval datasets (HumanEval, CoderEval, etc).
    
    FeedbackEval instances are typically simpler isolated problems (not full repos)
    that require fixing buggy code and passing test cases.
    """

    def __init__(self, dataset_config: DatasetConfig, execution_config: ExecutionConfig, run_dir: str | Path):
        self.dataset_config = dataset_config
        self.execution_config = execution_config
        self.run_dir = Path(run_dir)
        self.sandbox = SandboxRunner(execution_config)

    def run_patch(
        self,
        instance: SWEInstance,
        patch: str,
        *,
        label: str,
        repair_callback: Callable[[str, str], str] | None = None,
        allow_local_repair: bool = False,
    ) -> CandidateExecutionResult:
        """Execute a patch and run tests for a FeedbackEval instance.
        
        FeedbackEval instances typically include inline test functions, so we extract
        and run the tests directly from the instance data.
        """
        patch = extract_unified_diff(patch)
        if not validate_unified_diff(patch) and repair_callback is None and not allow_local_repair:
            diagnostics = " ".join(unified_diff_diagnostics(patch))
            return CandidateExecutionResult(
                label=label,
                status="INVALID_FORMAT",
                patch_status=PatchStatus.FAILED_PARSE.value,
                fail_to_pass_success=False,
                pass_to_pass_success=False,
                stderr=f"Patch failed unified-diff parsing before git apply. {diagnostics}",
                fail_to_pass_total=len(instance.fail_to_pass),
                pass_to_pass_total=len(instance.pass_to_pass),
            )

        try:
            checkout = self._checkout_instance(instance, label)
            patch_result = apply_patch_to_repo(
                checkout,
                patch,
                repair_callback=repair_callback,
                allow_local_repair=allow_local_repair,
            )
            if patch_result.status not in {PatchStatus.APPLIED, PatchStatus.REPAIRED_AND_APPLIED}:
                status = (
                    "INVALID_FORMAT"
                    if patch_result.status == PatchStatus.REPAIR_FAILED
                    and not validate_unified_diff(patch_result.patch)
                    else "PATCH_FAILED"
                )
                return CandidateExecutionResult(
                    label=label,
                    status=status,
                    patch_status=patch_result.status.value,
                    fail_to_pass_success=False,
                    pass_to_pass_success=False,
                    stdout=patch_result.stdout,
                    stderr=patch_result.stderr,
                    patch_result=patch_result.to_dict(),
                    fail_to_pass_total=len(instance.fail_to_pass),
                    pass_to_pass_total=len(instance.pass_to_pass),
                )

            setup_result = self._run_local_setup(checkout)
            if setup_result and setup_result.returncode != 0:
                return CandidateExecutionResult(
                    label=label,
                    status="ENV_SETUP_ERROR",
                    patch_status=patch_result.status.value,
                    fail_to_pass_success=False,
                    pass_to_pass_success=False,
                    stdout=setup_result.stdout,
                    stderr=setup_result.stderr,
                    patch_result=patch_result.to_dict(),
                    fail_to_pass_total=len(instance.fail_to_pass),
                    pass_to_pass_total=len(instance.pass_to_pass),
                )

            fail_tests = instance.fail_to_pass if self.execution_config.run_fail_to_pass else []
            pass_tests = instance.pass_to_pass if self.execution_config.run_pass_to_pass else []
            fail_result = self._run_tests(checkout, fail_tests)
            pass_result = self._run_tests(checkout, pass_tests)
            timed_out = fail_result.timed_out or pass_result.timed_out
            environment_error = (
                _is_test_environment_error(fail_result.stdout, fail_result.stderr)
                or _is_test_environment_error(pass_result.stdout, pass_result.stderr)
                or (fail_result.returncode is None and not fail_result.timed_out)
                or (pass_result.returncode is None and not pass_result.timed_out)
            )
            f2p_total = len(fail_tests)
            p2p_total = len(pass_tests)
            f2p = fail_result.returncode == 0
            p2p = pass_result.returncode == 0
            fail_to_pass_passed = f2p_total if f2p else _pytest_pass_count(fail_result.stdout, fail_result.stderr)
            pass_to_pass_passed = p2p_total if p2p else _pytest_pass_count(pass_result.stdout, pass_result.stderr)
            status = (
                "TIMEOUT"
                if timed_out
                else ("ENV_SETUP_ERROR" if environment_error else ("RESOLVED" if f2p and p2p else "TEST_FAILED"))
            )
            return CandidateExecutionResult(
                label=label,
                status=status,
                patch_status=patch_result.status.value,
                fail_to_pass_success=f2p,
                pass_to_pass_success=p2p,
                stdout=fail_result.stdout + "\n" + pass_result.stdout,
                stderr=fail_result.stderr + "\n" + pass_result.stderr,
                test_runtime=fail_result.runtime_seconds + pass_result.runtime_seconds,
                patch_result=patch_result.to_dict(),
                fail_to_pass_passed=fail_to_pass_passed,
                fail_to_pass_total=f2p_total,
                pass_to_pass_passed=pass_to_pass_passed,
                pass_to_pass_total=p2p_total,
            )
        except Exception as exc:
            return CandidateExecutionResult(
                label=label,
                status="ERROR",
                patch_status=PatchStatus.FAILED_APPLY.value,
                fail_to_pass_success=False,
                pass_to_pass_success=False,
                stderr=str(exc),
                fail_to_pass_total=len(instance.fail_to_pass),
                pass_to_pass_total=len(instance.pass_to_pass),
            )

    def checkout_base_for_context(self, instance: SWEInstance) -> Path:
        return self._checkout_instance(instance, "context")

    def checkout_base_for_preflight(self, instance: SWEInstance) -> Path:
        return self._checkout_instance(instance, "preflight")

    # Methods expected by the repair_pilot preflight harness:
    def run_local_setup_for_preflight(self, checkout: Path):
        return self._run_local_setup(checkout)

    def run_tests_for_preflight(self, checkout: Path, tests: list[str]):
        return self._run_tests(checkout, tests)

    def _checkout_instance(self, instance: SWEInstance, label: str) -> Path:
        """Create a checkout directory for the instance."""
        checkout_dir = self.run_dir / f"{instance.instance_id}_{label}"
        checkout_dir.mkdir(parents=True, exist_ok=True)

        metadata_path = checkout_dir / "metadata.json"
        metadata_path.write_text(json.dumps(instance.to_dict(), indent=2), encoding="utf-8")

        test_file = checkout_dir / "test_solution.py"
        if instance.extra.get("test_code"):
            test_file.write_text(instance.extra["test_code"], encoding="utf-8")

        solution_file = checkout_dir / "solution.py"
        if "buggy_code" in instance.extra:
            solution_file.write_text(instance.extra["buggy_code"], encoding="utf-8")

        return checkout_dir

    def _run_local_setup(self, checkout: Path) -> CommandResult | None:
        """Run any local setup commands (e.g., pip install)."""
        setup_script = checkout / "setup.sh"
        if not setup_script.exists():
            return None
        return self.sandbox.run(
            ["bash", str(setup_script)],
            cwd=checkout,
            timeout_seconds=self.execution_config.local_setup_timeout_seconds,
        )

    def _run_tests(self, checkout: Path, test_specs: list[str]) -> CommandResult:
        """Run pytest tests for the given test specifications."""
        if not test_specs or not any(test_specs):
            return CommandResult(
                command=[],
                cwd=str(checkout),
                returncode=0,
                stdout="",
                stderr="",
                timed_out=False,
                runtime_seconds=0.0,
            )

        test_args = []
        for spec in test_specs:
            if spec:
                test_args.append(str(checkout / spec))

        if not test_args:
            return CommandResult(
                command=["python", "-m", "pytest"],
                cwd=str(checkout),
                returncode=0,
                stdout="",
                stderr="",
                timed_out=False,
                runtime_seconds=0.0,
            )

        return self.sandbox.run(
            ["python", "-m", "pytest", "-xvs"] + test_args,
            cwd=checkout,
            timeout_seconds=self.execution_config.timeout_seconds,
        )


def _pytest_pass_count(stdout: str, stderr: str) -> int:
    """Extract pass count from pytest output."""
    combined = stdout + stderr
    if "passed" in combined:
        import re

        match = re.search(r"(\d+) passed", combined)
        if match:
            return int(match.group(1))
    return 0
