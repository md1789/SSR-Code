import json
from pathlib import Path

from swe_ssr_agent.config import DatasetConfig, ExecutionConfig
from swe_ssr_agent.dataset import load_instances
from swe_ssr_agent.feedbackeval_runner import FeedbackEvalRunner
from swe_ssr_agent.ssr.schemas import SWEInstance


def test_checkout_instance_rewrites_existing_files(tmp_path):
    dataset_config = DatasetConfig(source="feedbackeval_humaneval")
    execution_config = ExecutionConfig(mode="local")
    runner = FeedbackEvalRunner(dataset_config, execution_config, tmp_path)

    instance = SWEInstance(
        instance_id="feedbackeval_humaneval-HumanEval/0",
        repo="feedbackeval",
        base_commit="0",
        problem_statement="Fix the code.",
        hints_text=None,
        test_patch=None,
        fail_to_pass=["test_solution.py::test_solution"],
        pass_to_pass=[],
        source="feedbackeval_humaneval",
        extra={
            "buggy_code": "def solution():\n    return 1\n",
            "test_code": "def test_solution():\n    assert solution() == 1\n",
        },
    )

    checkout = tmp_path / "feedbackeval_humaneval-HumanEval/0_initial"
    checkout.mkdir(parents=True)
    # Create existing metadata and stale solution file.
    (checkout / "metadata.json").write_text("{}", encoding="utf-8")
    (checkout / "solution.py").write_text("def solution():\n    return 0\n", encoding="utf-8")

    new_checkout = runner._checkout_instance(instance, "initial")

    assert new_checkout == checkout
    assert (checkout / "test_solution.py").read_text(encoding="utf-8") == instance.extra["test_code"]
    assert (checkout / "solution.py").read_text(encoding="utf-8") == instance.extra["buggy_code"]
    assert "instance_id" in (checkout / "metadata.json").read_text(encoding="utf-8")


def test_feedbackeval_runner_executes_normalized_humaneval_test(tmp_path):
    data = {
        "_id": "HumanEval/2",
        "false_results": [
            {
                "generate_code": "def truncate_number(number):\n    return number\n",
            }
        ],
        "test": "def check(candidate):\n    assert candidate(3.5) == 0.5\n\ncheck(truncate_number)\n",
    }
    data_path = tmp_path / "feedbackeval.jsonl"
    data_path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    instance = load_instances(DatasetConfig(source="feedbackeval_humaneval", path=str(data_path)))[0]

    runner = FeedbackEvalRunner(DatasetConfig(source="feedbackeval_humaneval"), ExecutionConfig(mode="local"), tmp_path)
    patch = """diff --git a/solution.py b/solution.py
--- a/solution.py
+++ b/solution.py
@@ -1,2 +1,2 @@
 def truncate_number(number):
-    return number
+    return number % 1
"""

    result = runner.run_patch(instance, patch, label="repair")

    assert result.status == "RESOLVED"
    assert result.fail_to_pass_success is True
    assert result.fail_to_pass_passed == 1
