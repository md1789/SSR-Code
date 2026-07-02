from __future__ import annotations

import os
import re
import shutil
import subprocess
import stat
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from .config import DatasetConfig, ExecutionConfig
from .patching import (
    PatchApplyResult,
    PatchStatus,
    apply_patch_to_repo,
    extract_unified_diff,
    unified_diff_diagnostics,
    validate_unified_diff,
)
from .sandbox import CommandResult, SandboxRunner
from .ssr.schemas import SWEInstance


RESULT_STATUSES = {
    "RESOLVED",
    "TEST_FAILED",
    "PATCH_FAILED",
    "TIMEOUT",
    "ENV_SETUP_ERROR",
    "ERROR",
    "INVALID_FORMAT",
    "INVALID_ACTION",
    "TASK_LIMIT_EXCEEDED",
}


@dataclass
class CandidateExecutionResult:
    label: str
    status: str
    patch_status: str
    fail_to_pass_success: bool
    pass_to_pass_success: bool
    stdout: str = ""
    stderr: str = ""
    test_runtime: float = 0.0
    patch_result: dict | None = None
    fail_to_pass_passed: int = 0
    fail_to_pass_total: int = 0
    pass_to_pass_passed: int = 0
    pass_to_pass_total: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class SWEBenchRunner:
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
        if instance.source == "mock":
            return self._run_mock(instance, patch, label=label)

        try:
            checkout = self._checkout_instance(instance, label)
            patch_result = apply_patch_to_repo(
                checkout,
                patch,
                repair_callback=repair_callback,
                allow_local_repair=allow_local_repair,
            )
            if patch_result.status not in {PatchStatus.APPLIED, PatchStatus.REPAIRED_AND_APPLIED}:
                status = "INVALID_FORMAT" if patch_result.status == PatchStatus.REPAIR_FAILED and not validate_unified_diff(patch_result.patch) else "PATCH_FAILED"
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
            if instance.test_patch:
                test_patch_result = apply_patch_to_repo(checkout, instance.test_patch, allow_local_repair=True)
                if test_patch_result.status not in {PatchStatus.APPLIED, PatchStatus.REPAIRED_AND_APPLIED}:
                    return CandidateExecutionResult(
                        label=label,
                        status="ERROR",
                        patch_status=patch_result.status.value,
                        fail_to_pass_success=False,
                        pass_to_pass_success=False,
                        stderr=f"Failed to apply SWE-bench test patch: {test_patch_result.stderr}",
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
            environment_error = _is_test_environment_error(fail_result.stdout, fail_result.stderr) or _is_test_environment_error(
                pass_result.stdout,
                pass_result.stderr,
            ) or (fail_result.returncode is None and not fail_result.timed_out) or (
                pass_result.returncode is None and not pass_result.timed_out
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

    def _run_mock(self, instance: SWEInstance, patch: str, *, label: str) -> CandidateExecutionResult:
        expected = instance.extra.get("expected_patch_contains", [])
        ok = all(fragment in patch for fragment in expected)
        invalid_gold_dependency = "gold_patch" in patch.lower()
        status = "RESOLVED" if ok and not invalid_gold_dependency else "TEST_FAILED"
        return CandidateExecutionResult(
            label=label,
            status=status,
            patch_status=PatchStatus.APPLIED.value,
            fail_to_pass_success=ok,
            pass_to_pass_success=not invalid_gold_dependency,
            stdout=f"mock tests {'passed' if status == 'RESOLVED' else 'failed'} for {instance.instance_id}",
            stderr="",
            test_runtime=0.01,
            patch_result=PatchApplyResult(status=PatchStatus.APPLIED, patch=patch).to_dict(),
            fail_to_pass_passed=len(instance.fail_to_pass) if ok else 0,
            fail_to_pass_total=len(instance.fail_to_pass),
            pass_to_pass_passed=len(instance.pass_to_pass) if not invalid_gold_dependency else 0,
            pass_to_pass_total=len(instance.pass_to_pass),
        )

    def _checkout_instance(self, instance: SWEInstance, label: str) -> Path:
        safe_id = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in f"{instance.instance_id}_{label}")
        checkouts_root = self.run_dir / "checkouts"
        checkout = checkouts_root / safe_id
        checkout = _prepare_checkout_path(checkout, checkouts_root)

        cache = Path(self.dataset_config.repo_cache_dir) / instance.repo.replace("/", "__")
        print(f"[checkout] {instance.instance_id}:{label} -> {checkout}", flush=True)
        if cache.exists():
            subprocess.run(
                ["git", "clone", str(cache), str(checkout)],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.execution_config.timeout_seconds,
            )
        else:
            subprocess.run(
                ["git", "clone", f"https://github.com/{instance.repo}.git", str(checkout)],
                check=True,
                capture_output=True,
                text=True,
                timeout=self.execution_config.timeout_seconds,
            )
        subprocess.run(
            ["git", "checkout", instance.base_commit],
            cwd=checkout,
            check=True,
            capture_output=True,
            text=True,
            timeout=self.execution_config.timeout_seconds,
        )
        return checkout

    def checkout_base_for_context(self, instance: SWEInstance) -> Path | None:
        if instance.source == "mock":
            return None
        return self._checkout_instance(instance, "context")

    def checkout_base_for_preflight(self, instance: SWEInstance) -> Path | None:
        if instance.source == "mock":
            return None
        return self._checkout_instance(instance, "preflight")

    def run_tests_for_preflight(self, checkout: Path, tests: list[str]):
        return self._run_tests(checkout, tests)

    def run_local_setup_for_preflight(self, checkout: Path):
        return self._run_local_setup(checkout)

    def _run_local_setup(self, checkout: Path):
        if self.execution_config.mode != "local" or not self.execution_config.local_setup_command:
            return None
        timeout = self.execution_config.local_setup_timeout_seconds or self.execution_config.timeout_seconds
        return self.sandbox.run(self.execution_config.local_setup_command, checkout, timeout_seconds=timeout)

    def _run_tests(self, checkout: Path, tests: list[str]):
        if not tests:
            return CommandResult(
                command=[],
                cwd=str(checkout),
                returncode=0,
                stdout="",
                stderr="",
                timed_out=False,
                runtime_seconds=0.0,
            )
        command = self.sandbox.pytest_command(tests)
        if self.execution_config.mode == "docker":
            command = self.sandbox.docker_pytest_command(tests, checkout)
        elif self.execution_config.mode != "local":
            raise ValueError(f"Unsupported execution mode: {self.execution_config.mode}")
        return self.sandbox.run(command, checkout)


def _pytest_pass_count(stdout: str, stderr: str) -> int:
    text = f"{stdout}\n{stderr}".lower()
    matches = re.findall(r"(\d+)\s+passed\b", text)
    if not matches:
        return 0
    return int(matches[-1])


def _is_test_environment_error(stdout: str, stderr: str) -> bool:
    text = f"{stdout}\n{stderr}".lower()
    patterns = [
        "docker: error during connect",
        "dockerdesktoplinuxengine",
        "cannot connect to the docker daemon",
        "is the docker daemon running",
        "the system cannot find the file specified",
        "no such file or directory: 'docker'",
        "failed to create shim task",
        "no module named pytest",
        "no module named 'pytest'",
        "no module named ",
        "modulenotfounderror: no module named pytest",
        "modulenotfounderror: no module named 'pytest'",
        "modulenotfounderror: no module named ",
        "pytest: command not found",
        "requires python",
        "unsupported python",
        "python version",
        "dll load failed",
        "failed to import",
        "error importing plugin",
        "importerror while importing test module",
        "importerror while loading conftest",
    ]
    return any(pattern in text for pattern in patterns)


def _prepare_checkout_path(checkout: Path, checkouts_root: Path) -> Path:
    checkouts_root.mkdir(parents=True, exist_ok=True)
    if not checkout.exists():
        return checkout
    if _remove_tree_with_retries(checkout, checkouts_root):
        return checkout

    suffix = f"retry_{int(time.time())}_{os.getpid()}"
    fallback = checkout.with_name(f"{checkout.name}_{suffix}")
    counter = 1
    while fallback.exists():
        fallback = checkout.with_name(f"{checkout.name}_{suffix}_{counter}")
        counter += 1
    print(
        f"[checkout] Could not remove stale checkout {checkout}; using {fallback} instead.",
        flush=True,
    )
    return fallback


def _remove_tree_with_retries(path: Path, allowed_root: Path, *, attempts: int = 5) -> bool:
    allowed = allowed_root.resolve()
    target = path.resolve()
    try:
        target.relative_to(allowed)
    except ValueError:
        raise ValueError(f"Refusing to remove checkout outside {allowed}: {target}")

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            shutil.rmtree(target, onerror=_make_writable_and_retry)
            return True
        except OSError as exc:
            last_error = exc
            time.sleep(0.25 * (attempt + 1))
    print(f"[checkout] Stale checkout removal failed after retries: {last_error}", flush=True)
    return False


def _make_writable_and_retry(function, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)
