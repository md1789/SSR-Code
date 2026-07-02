from __future__ import annotations

import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import ExecutionConfig


@dataclass
class CommandResult:
    command: list[str] | str
    cwd: str
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool
    runtime_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


class SandboxRunner:
    def __init__(self, config: ExecutionConfig):
        self.config = config

    def run(self, command: list[str] | str, cwd: str | Path, *, timeout_seconds: int | None = None) -> CommandResult:
        start = time.time()
        timeout = timeout_seconds or self.config.timeout_seconds
        try:
            completed = subprocess.run(
                command,
                cwd=cwd,
                text=True,
                shell=isinstance(command, str),
                capture_output=True,
                timeout=timeout,
            )
            return CommandResult(
                command=command,
                cwd=str(cwd),
                returncode=completed.returncode,
                stdout=completed.stdout,
                stderr=completed.stderr,
                timed_out=False,
                runtime_seconds=time.time() - start,
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                command=command,
                cwd=str(cwd),
                returncode=None,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "",
                timed_out=True,
                runtime_seconds=time.time() - start,
            )
        except OSError as exc:
            return CommandResult(
                command=command,
                cwd=str(cwd),
                returncode=None,
                stdout="",
                stderr=str(exc),
                timed_out=False,
                runtime_seconds=time.time() - start,
            )

    def pytest_command(self, tests: list[str]) -> list[str]:
        return ["python", "-m", "pytest", *tests] if tests else ["python", "-m", "pytest"]

    def docker_pytest_command(self, tests: list[str], cwd: str | Path) -> list[str]:
        test_args = " ".join(_quote(arg) for arg in tests)
        command = [
            "docker",
            "run",
            "--rm",
        ]
        if not self.config.allow_network:
            command.extend(["--network", "none"])
        command.extend(
            [
                "-v",
                f"{Path(cwd).resolve()}:/work",
                "-w",
                "/work",
                "python:3.11",
                "bash",
                "-lc",
                f"python -m pytest {test_args}".strip(),
            ]
        )
        return command


def _quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"
