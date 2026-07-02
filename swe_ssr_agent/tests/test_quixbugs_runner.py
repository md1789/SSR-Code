import json

from swe_ssr_agent.config import DatasetConfig, ExecutionConfig
from swe_ssr_agent.quixbugs_runner import QuixBugsRunner
from swe_ssr_agent.repair_pilot import (
    RepairPilotConfig,
    RepairPilotRepairConfig,
    _execute_patch_with_optional_file_replacement,
)
from swe_ssr_agent.ssr.schemas import SWEInstance


def test_quixbugs_runner_applies_patch_and_runs_pytest(tmp_path):
    source = tmp_path / "quixbugs"
    (source / "python_programs").mkdir(parents=True)
    (source / "correct_python_programs").mkdir()
    (source / "python_testcases").mkdir()
    (source / "python_programs" / "foo.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    (source / "correct_python_programs" / "foo.py").write_text("def foo():\n    return 2\n", encoding="utf-8")
    (source / "python_testcases" / "test_foo.py").write_text(
        "from python_programs.foo import foo\n\n\ndef test_foo():\n    assert foo() == 2\n",
        encoding="utf-8",
    )
    instance = SWEInstance(
        instance_id="quixbugs-python-foo",
        repo="jkoppel/QuixBugs",
        base_commit="quixbugs-local",
        problem_statement="Fix foo.",
        fail_to_pass=["python_testcases/test_foo.py"],
        pass_to_pass=[],
        source="quixbugs_python",
        extra={"quixbugs_repo_path": str(source), "context_files": ["python_programs/foo.py"]},
    )
    patch = """diff --git a/python_programs/foo.py b/python_programs/foo.py
--- a/python_programs/foo.py
+++ b/python_programs/foo.py
@@ -1,2 +1,2 @@
 def foo():
-    return 1
+    return 2
"""
    runner = QuixBugsRunner(
        DatasetConfig(source="quixbugs_python", path=str(source)),
        ExecutionConfig(mode="local", timeout_seconds=30, run_pass_to_pass=False),
        tmp_path / "run",
    )

    result = runner.run_patch(instance, patch, label="candidate", allow_local_repair=True)

    assert result.status == "RESOLVED"
    assert result.patch_status in {"APPLIED", "REPAIRED_AND_APPLIED"}
    assert result.fail_to_pass_passed == 1
    assert result.fail_to_pass_total == 1


def test_file_replacement_fallback_generates_diff_and_runs_pytest(tmp_path):
    source = tmp_path / "quixbugs"
    (source / "python_programs").mkdir(parents=True)
    (source / "correct_python_programs").mkdir()
    (source / "python_testcases").mkdir()
    (source / "python_programs" / "foo.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    (source / "correct_python_programs" / "foo.py").write_text("def foo():\n    return 2\n", encoding="utf-8")
    (source / "python_testcases" / "test_foo.py").write_text(
        "from python_programs.foo import foo\n\n\ndef test_foo():\n    assert foo() == 2\n",
        encoding="utf-8",
    )
    instance = SWEInstance(
        instance_id="quixbugs-python-foo",
        repo="jkoppel/QuixBugs",
        base_commit="quixbugs-local",
        problem_statement="Fix foo.",
        fail_to_pass=["python_testcases/test_foo.py"],
        pass_to_pass=[],
        source="quixbugs_python",
        extra={
            "quixbugs_repo_path": str(source),
            "target_file": "python_programs/foo.py",
            "context_files": ["python_programs/foo.py", "python_testcases/test_foo.py"],
        },
    )
    runner = QuixBugsRunner(
        DatasetConfig(source="quixbugs_python", path=str(source)),
        ExecutionConfig(mode="local", timeout_seconds=30, run_pass_to_pass=False),
        tmp_path / "run",
    )
    config = RepairPilotConfig(
        repair=RepairPilotRepairConfig(file_replacement_fallback=True),
        output_dir=str(tmp_path / "out"),
    )
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    model = _ReplacementModel("python_programs/foo.py", "def foo():\n    return 2\n")

    result = _execute_patch_with_optional_file_replacement(
        config,
        instance,
        model,
        runner,
        {"snippets": []},
        source,
        "not a valid unified diff",
        label="candidate",
        artifact_dir=artifact_dir,
    )

    assert result.status == "RESOLVED"
    assert result.fail_to_pass_passed == 1
    assert model.model_calls == 1
    assert (artifact_dir / "candidate_file_replacement_patch.diff").exists()


class _ReplacementModel:
    input_tokens = 0
    output_tokens = 0

    def __init__(self, target_file, file_contents):
        self.target_file = target_file
        self.file_contents = file_contents
        self.model_calls = 0

    def complete(self, messages, *, temperature, max_tokens, response_format=None):
        self.model_calls += 1
        return json.dumps(
            {
                "target_file": self.target_file,
                "diagnosis": "replace the buggy return value",
                "file_contents": self.file_contents,
            }
        )
