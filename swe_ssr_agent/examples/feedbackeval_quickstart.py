#!/usr/bin/env python3
"""
Quick start example for FeedbackEval repair pilot.

This script demonstrates how to:
1. Create a minimal FeedbackEval dataset
2. Run repair pilot on it
3. Analyze the results

Usage:
    python examples/feedbackeval_quickstart.py
"""

import json
import tempfile
from pathlib import Path

from swe_ssr_agent.dataset import load_instances
from swe_ssr_agent.repair_pilot import FeedbackEvalRunner, load_repair_pilot_config, run_repair_pilot
from swe_ssr_agent.config import DatasetConfig


def create_sample_feedbackeval_data(output_file: Path) -> None:
    """Create a minimal FeedbackEval dataset for testing."""
    samples = [
        {
            "task_id": "sample/0",
            "prompt": "Write a function that returns the maximum of two numbers.",
            "entry_point": "max_two",
            "buggy_code": "def max_two(a, b):\n    return a if a < b else b",
            "test_code": (
                "def test_max_two():\n"
                "    assert max_two(3, 5) == 5\n"
                "    assert max_two(10, 2) == 10\n"
                "    assert max_two(-1, -5) == -1\n"
            ),
            "canonical_solution": "def max_two(a, b):\n    return a if a > b else b",
            "description": "The comparison operator is wrong (< instead of >)",
        },
        {
            "task_id": "sample/1",
            "prompt": "Write a function that checks if a string is a palindrome.",
            "entry_point": "is_palindrome",
            "buggy_code": (
                "def is_palindrome(s):\n"
                "    s = s.replace(' ', '').lower()\n"
                "    return s == s  # Always returns True!"
            ),
            "test_code": (
                "def test_is_palindrome():\n"
                "    assert is_palindrome('racecar') == True\n"
                "    assert is_palindrome('hello') == False\n"
                "    assert is_palindrome('a man a plan a canal panama') == True\n"
            ),
            "canonical_solution": (
                "def is_palindrome(s):\n"
                "    s = s.replace(' ', '').lower()\n"
                "    return s == s[::-1]\n"
            ),
            "description": "Missing string reversal with [::-1]",
        },
    ]

    with output_file.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")
    
    print(f"Created sample FeedbackEval data at: {output_file}")


def test_loader() -> None:
    """Test that FeedbackEval datasets load correctly."""
    print("\n=== Testing FeedbackEval Dataset Loader ===")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        data_file = tmppath / "feedbackeval_sample.jsonl"
        create_sample_feedbackeval_data(data_file)
        
        config = DatasetConfig(
            source="feedbackeval_humaneval",
            path=str(data_file),
            include_hints=True,
        )
        
        instances = load_instances(config)
        
        print(f"✓ Loaded {len(instances)} instances")
        for instance in instances:
            print(f"  - {instance.instance_id}")
            print(f"    Problem: {instance.problem_statement[:60]}...")
            print(f"    Entry point: {instance.extra['entry_point']}")
            print(f"    Tests: {instance.fail_to_pass}")
            print()


def test_config_loading() -> None:
    """Test that FeedbackEval config loads correctly."""
    print("\n=== Testing Config Loading ===")
    
    config = load_repair_pilot_config("configs/feedbackeval_repair_pilot.yaml")
    
    print(f"✓ Config loaded successfully")
    print(f"  Dataset source: {config.dataset.source}")
    print(f"  Sample size: {config.dataset.sample_size}")
    print(f"  Output dir: {config.output_dir}")
    print(f"  Target repair-needed: {config.repair.target_repair_needed}")
    print(f"  SSR enabled: {config.ssr.enabled}")
    print()


def create_config_for_testing(data_file: Path, output_dir: Path) -> Path:
    """Create a minimal config for testing."""
    config_content = f"""
experiment: repair_pilot_feedbackeval_test

dataset:
  source: feedbackeval_humaneval
  local_jsonl: {data_file}
  sample_size: 1
  random_seed: 42

environment:
  forbid_simulated_observations: false
  max_preflight_candidates: 5

execution:
  mode: local
  timeout_seconds: 30
  run_fail_to_pass: true
  run_pass_to_pass: false

repair:
  target_repair_needed: false

ssr:
  enabled: false

model:
  provider: mock
  model: mock-deterministic

output_dir: {output_dir}
"""
    config_file = Path(output_dir) / "test_config.yaml"
    config_file.write_text(config_content, encoding="utf-8")
    return config_file


def main() -> None:
    """Run quick start examples."""
    print("FeedbackEval Repair Pilot Quick Start")
    print("=" * 50)
    
    # Test loader
    test_loader()
    
    # Test config
    try:
        test_config_loading()
    except FileNotFoundError:
        print("\n⚠ Config file not found (expected if running from different directory)")
        print("  To use the config, ensure you're in the project root directory")
    
    print("\n=== Next Steps ===")
    print("1. Download FeedbackEval data from: https://github.com/SYSUSELab/FeedbackEval")
    print("2. Create a config file using configs/feedbackeval_repair_pilot.yaml as template")
    print("3. Update dataset.local_jsonl to point to your data file")
    print("4. Run: python -m swe_ssr_agent repair-pilot --config your_config.yaml")
    print("\nFor more details, see FEEDBACKEVAL_INTEGRATION.md")


if __name__ == "__main__":
    main()
