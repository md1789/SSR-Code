import json

from swe_ssr_agent.dataset import load_instances, select_instances
from swe_ssr_agent.config import DatasetConfig
from swe_ssr_agent.ssr.schemas import SWEInstance


def _instances(count: int) -> list[SWEInstance]:
    return [
        SWEInstance(
            instance_id=f"i-{idx}",
            repo="mock/repo",
            base_commit="base",
            problem_statement="problem",
        )
        for idx in range(count)
    ]


def test_select_instances_is_seeded_and_random_ordered():
    instances = _instances(10)

    first = select_instances(instances, 4, seed=123)
    second = select_instances(instances, 4, seed=123)
    different = select_instances(instances, 4, seed=124)

    assert [item.instance_id for item in first] == [item.instance_id for item in second]
    assert [item.instance_id for item in first] != [item.instance_id for item in different]
    assert len(first) == 4


def test_select_instances_caps_at_dataset_size():
    instances = _instances(3)

    sampled = select_instances(instances, 10, seed=0)

    assert len(sampled) == 3
    assert {item.instance_id for item in sampled} == {"i-0", "i-1", "i-2"}


def test_load_instances_supports_sample_and_max_instances():
    instances = load_instances(DatasetConfig(source="mock"), sample_instances=2, max_instances=1, seed=7)

    assert len(instances) == 1


def test_load_instances_feedbackeval_extracts_buggy_and_test_code(tmp_path):
    data = {
        "_id": "HumanEval/0",
        "false_results": [
            {
                "source": "llm-based",
                "generate_code": "def truncate_number(number):\n    return number\n",
            }
        ],
        "test": "def check(candidate):\n    assert candidate(3.5) == 0.5\n\ncheck(truncate_number)\n",
    }
    jsonl_file = tmp_path / "HumanEval_feedback_test.jsonl"
    jsonl_file.write_text(json.dumps(data) + "\n", encoding="utf-8")

    instances = load_instances(DatasetConfig(source="feedbackeval_humaneval", path=str(tmp_path)))

    assert len(instances) == 1
    instance = instances[0]
    assert instance.instance_id == "feedbackeval_humaneval-HumanEval/0"
    assert instance.extra["buggy_code"].startswith("def truncate_number")
    assert instance.extra["entry_point"] == "truncate_number"
    assert "from solution import truncate_number" in instance.extra["test_code"]
    assert "def check(candidate)" in instance.extra["test_code"]
    assert "def test_solution()" in instance.extra["test_code"]
    assert "    check(truncate_number)" in instance.extra["test_code"]
    assert "\ncheck(truncate_number)\n" not in instance.extra["test_code"]
    assert instance.fail_to_pass == ["test_solution.py::test_solution"]
    assert instance.extra["target_file"] == "solution.py"
    assert instance.extra["context_files"] == ["solution.py", "test_solution.py"]


def test_load_instances_supports_quixbugs_python(tmp_path):
    root = tmp_path / "quixbugs"
    (root / "python_programs").mkdir(parents=True)
    (root / "correct_python_programs").mkdir()
    (root / "python_testcases").mkdir()
    (root / "python_programs" / "foo.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
    (root / "correct_python_programs" / "foo.py").write_text("def foo():\n    return 2\n", encoding="utf-8")
    (root / "python_testcases" / "test_foo.py").write_text(
        "from python_programs.foo import foo\n\n\ndef test_foo():\n    assert foo() == 2\n",
        encoding="utf-8",
    )

    instances = load_instances(DatasetConfig(source="quixbugs_python", path=str(root)))

    assert len(instances) == 1
    assert instances[0].instance_id == "quixbugs-python-foo"
    assert instances[0].repo == "jkoppel/QuixBugs"
    assert instances[0].fail_to_pass == ["python_testcases/test_foo.py"]
    assert instances[0].extra["context_files"] == ["python_programs/foo.py", "python_testcases/test_foo.py"]
    assert instances[0].extra["quixbugs_repo_path"] == str(root)


def test_swe_instance_normalizes_uppercase_json_test_lists():
    instance = SWEInstance.from_dict(
        {
            "instance_id": "django__example",
            "repo": "django/django",
            "base_commit": "abc123",
            "problem_statement": "problem",
            "FAIL_TO_PASS": '["test_a (pkg.tests.Case)", "test_b (pkg.tests.Case)"]',
            "PASS_TO_PASS": '["test_existing (pkg.tests.Case)"]',
        },
        source="swebench_lite",
    )

    assert instance.fail_to_pass == ["test_a (pkg.tests.Case)", "test_b (pkg.tests.Case)"]
    assert instance.pass_to_pass == ["test_existing (pkg.tests.Case)"]
    assert "FAIL_TO_PASS" not in instance.extra
    assert "PASS_TO_PASS" not in instance.extra
