from swe_ssr_agent.swebench_runner import _is_test_environment_error


def test_missing_pytest_is_environment_error():
    assert _is_test_environment_error("", "/usr/local/bin/python: No module named pytest")

