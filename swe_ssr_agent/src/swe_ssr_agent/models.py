from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Protocol

from .config import ModelConfig


class ModelClient(Protocol):
    model_calls: int
    input_tokens: int
    output_tokens: int

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None = None,
    ) -> str:
        ...


class BaseModelClient:
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_dir = Path(config.cache_dir) if config.cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, messages: list[dict], temperature: float, max_tokens: int, response_format: str | None) -> str:
        payload = {
            "provider": self.config.provider,
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _read_cache(self, key: str) -> str | None:
        if not self.cache_dir:
            return None
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))["content"]

    def _write_cache(self, key: str, content: str) -> None:
        if not self.cache_dir:
            return
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps({"content": content}, indent=2), encoding="utf-8")

    def _record_usage(self, messages: list[dict], content: str) -> None:
        self.model_calls += 1
        self.input_tokens += sum(len(str(message.get("content", "")).split()) for message in messages)
        self.output_tokens += len(content.split())


class OpenAICompatibleClient(BaseModelClient):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.api_key = os.environ.get(config.api_key_env, "")
        self.base_url = os.environ.get(config.base_url_env, "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise RuntimeError(f"Missing API key environment variable: {config.api_key_env}")

    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None = None,
    ) -> str:
        key = self._cache_key(messages, temperature, max_tokens, response_format)
        cached = self._read_cache(key)
        if cached is not None:
            return cached

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format == "json_object":
            body["response_format"] = {"type": "json_object"}

        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_error: Exception | None = None
        for attempt in range(max(1, self.config.retries)):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                content = payload["choices"][0]["message"]["content"]
                self._write_cache(key, content)
                self._record_usage(messages, content)
                return content
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
                last_error = exc
                time.sleep(min(2**attempt, 16))
        raise RuntimeError(f"Model request failed after retries: {last_error}")


class MockModelClient(BaseModelClient):
    def complete(
        self,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        response_format: str | None = None,
    ) -> str:
        key = self._cache_key(messages, temperature, max_tokens, response_format)
        cached = self._read_cache(key)
        if cached is not None:
            return cached
        prompt = "\n".join(str(message.get("content", "")) for message in messages)
        content = self._mock_response(prompt)
        self._write_cache(key, content)
        self._record_usage(messages, content)
        return content

    def _mock_response(self, prompt: str) -> str:
        if "TASK: repair_pilot_initial_action" in prompt:
            solution = _mock_initial_solution(prompt)
            return _json(
                {
                    "diagnosis": solution["diagnosis"],
                    "repair_plan": solution["repair_plan"],
                    "patch": solution["patch"],
                    "test_plan": solution["test_plan"],
                    "confidence": 0.82,
                }
            )
        if "TASK: repair_pilot_baseline_repair" in prompt:
            solution = _mock_initial_solution(prompt)
            return _json(
                {
                    "revised_diagnosis": solution["diagnosis"],
                    "why_initial_patch_failed": "The prior patch did not satisfy the observed failing test feedback.",
                    "repair_plan": solution["repair_plan"],
                    "revised_patch": solution["patch"],
                    "test_plan": solution["test_plan"],
                    "confidence": 0.84,
                }
            )
        if "TASK: repair_pilot_ssr_proposal" in prompt:
            return _json(_mock_repair_pilot_ssr_proposal(prompt))
        if "TASK: repair_pilot_socratic_resolve" in prompt:
            return _json(_mock_repair_pilot_resolve(prompt))
        if "TASK: repair_pilot_confidence" in prompt:
            return _json(
                {
                    "step_id": 1,
                    "confidence": 0.82,
                    "agreement_count": 3,
                    "disagreement_count": 0,
                    "dominant_answer": "The references agree with the public repair claim.",
                    "dominant_patch_implication": "Keep the localized patch implied by the environment feedback.",
                    "dominant_failure_modes": ["Patch touches unrelated behavior."],
                    "should_refine": False,
                    "explanation": "Mock confidence agrees across re-solves.",
                }
            )
        if "TASK: repair_pilot_ssr_refinement" in prompt:
            solution = _mock_initial_solution(prompt)
            return _json(
                {
                    "ssr_revised_diagnosis": solution["diagnosis"],
                    "ssr_reason_initial_repair_was_weak": "The weakest Socratic step needed a more direct patch implication.",
                    "ssr_revised_patch": solution["patch"],
                    "test_plan": solution["test_plan"],
                    "confidence": 0.86,
                    "changed_from_initial_repair": False,
                    "reason_for_change": "The mock proposal was already aligned with the re-solved evidence.",
                }
            )
        if "TASK: json_repair_pilot_initial" in prompt:
            return _mock_json_repair_response(prompt, "initial")
        if "TASK: json_repair_pilot_baseline_repair" in prompt:
            return _mock_json_repair_response(prompt, "baseline")
        if "TASK: json_repair_pilot_ssr_analysis" in prompt:
            return _mock_json_repair_response(prompt, "ssr_analysis")
        if "TASK: json_repair_pilot_ssr_repair" in prompt:
            return _mock_json_repair_response(prompt, "ssr_repair")
        if "TASK: initial_solution" in prompt or "TASK: self_refine_revise" in prompt or "TASK: plan_regeneration" in prompt:
            return _json(_mock_initial_solution(prompt))
        if "TASK: self_refine_critique" in prompt:
            return _json(
                {
                    "clear_critical_error": False,
                    "confidence": 1.0,
                    "critique": "No clear pre-test critical error found in the public diagnosis and patch.",
                    "suggested_fix": "",
                    "risk_notes": ["Run the focused regression tests."],
                }
            )
        if "TASK: socratic_decomposition" in prompt:
            return _json(_mock_decomposition(prompt))
        if "TASK: socratic_resolve_step" in prompt:
            return _json(_mock_resolve(prompt))
        if "TASK: socratic_confidence" in prompt:
            return _json(_mock_confidence(prompt))
        if "TASK: socratic_refinement" in prompt:
            solution = _mock_initial_solution(prompt)
            return _json(
                {
                    "revised_diagnosis": solution["diagnosis"],
                    "revised_socratic_trace": solution["socratic_trace"],
                    "refined_patch": solution["patch"],
                    "test_plan": solution["test_plan"],
                    "why_refinement_should_help": "The refined patch follows the best-supported step answer.",
                    "risk_assessment": "Low risk for the mock task because the edit is localized.",
                }
            )
        if "TASK: patch_comparator" in prompt:
            return _json(
                {
                    "preferred_patch_before_tests": "refined",
                    "reason": "The refined patch is at least as specific as the original and addresses the weakest step.",
                    "expected_correctness_delta": 0.05,
                    "expected_regression_risk_delta": 0.0,
                    "patch_size_delta": 0,
                    "files_changed_delta": 0,
                    "confidence_delta": 0.05,
                    "error_detection_notes": ["Mock comparator prefers the SSR-refined candidate."],
                }
            )
        if "TASK: patch_repair" in prompt:
            return _json({"patch": _mock_initial_solution(prompt)["patch"]})
        if "TASK: plan_evaluation" in prompt:
            return _json({"plan_adequate": True, "confidence": 0.9, "problems": [], "revised_plan": []})
        return _json({"message": "mock response"})


def build_model_client(config: ModelConfig) -> ModelClient:
    if config.provider == "mock":
        return MockModelClient(config)
    if config.provider == "openai_compatible":
        return OpenAICompatibleClient(config)
    raise ValueError(f"Unsupported model provider: {config.provider}")


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2)


def _mock_initial_solution(prompt: str) -> dict[str, Any]:
    if "mock-slug-whitespace" in prompt or "slugify" in prompt:
        patch = """diff --git a/slugify.py b/slugify.py
--- a/slugify.py
+++ b/slugify.py
@@ -1,4 +1,4 @@
 def slugify(value):
     value = value.strip().lower()
-    return value.replace(" ", "_")
+    return "-".join(value.split())
"""
        return {
            "diagnosis": "slugify only replaces literal spaces with underscores, so mixed whitespace is not normalized to hyphens.",
            "repair_plan": ["Localize the defect to slugify.py::slugify.", "Use split() to collapse whitespace.", "Join tokens with hyphens."],
            "socratic_trace": [
                _trace(0, "What is the user-visible bug?", "Whitespace runs are not collapsed to a single hyphen.", ["slugify.py"], "Normalize whitespace before joining.", "May affect existing underscore output."),
                _trace(1, "Which function likely contains the defect?", "slugify.py::slugify contains the string replacement logic.", ["slugify.py"], "Edit only slugify.", "Low localization risk."),
                _trace(2, "What concrete edit should fix the bug?", "Replace literal-space replacement with '-'.join(value.split()).", ["slugify.py"], "Whitespace collapses and hyphen separator is used.", "Preserve lowercasing and trimming."),
            ],
            "patch": patch,
            "test_plan": ["Run the slugify fail-to-pass test.", "Run existing lowercase preservation tests."],
        }
    patch = """diff --git a/calculator.py b/calculator.py
--- a/calculator.py
+++ b/calculator.py
@@ -1,2 +1,2 @@
 def add(a, b):
-    return a - b
+    return a + b
"""
    return {
        "diagnosis": "add(a, b) subtracts the second operand instead of adding it.",
        "repair_plan": ["Localize the defect to calculator.py::add.", "Change subtraction to addition.", "Run focused addition tests."],
        "socratic_trace": [
            _trace(0, "What is the user-visible bug?", "The add helper returns subtraction results for positive integers.", ["calculator.py"], "The function should add both operands.", "None beyond arithmetic behavior."),
            _trace(1, "Which file/function likely contains the defect?", "calculator.py::add contains the incorrect operator.", ["calculator.py"], "Edit only add.", "Low localization risk."),
            _trace(2, "What concrete edit should fix the bug?", "Change return a - b to return a + b.", ["calculator.py"], "Positive integer addition works.", "Preserve function signature."),
        ],
        "patch": patch,
        "test_plan": ["Run the add positive integer regression test.", "Run pass-to-pass zero test."],
    }


def _trace(step_id: int, question: str, answer: str, files: list[str], effect: str, risk: str) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "sub_question": question,
        "sub_answer": answer,
        "files_referenced": files,
        "assumptions": ["Repository context matches the problem statement."],
        "expected_code_effect": effect,
        "risk": risk,
    }


def _mock_decomposition(prompt: str) -> dict[str, Any]:
    solution = _mock_initial_solution(prompt)
    steps = []
    for step in solution["socratic_trace"]:
        relevance = "diagnosis"
        if "file/function" in step["sub_question"]:
            relevance = "localization"
        if "concrete edit" in step["sub_question"]:
            relevance = "edit"
        steps.append(
            {
                "step_id": step["step_id"],
                "sub_question": step["sub_question"],
                "sub_answer": step["sub_answer"],
                "depends_on": [] if step["step_id"] == 0 else [step["step_id"] - 1],
                "files_referenced": step["files_referenced"],
                "symbols_referenced": ["slugify" if "slugify" in prompt else "add"],
                "assumptions": step["assumptions"],
                "patch_relevance": relevance,
            }
        )
    return {"steps": steps}


def _mock_resolve(prompt: str) -> dict[str, Any]:
    if "slugify" in prompt:
        answer = "Replace literal-space replacement with '-'.join(value.split())."
        evidence = "split() collapses whitespace and join inserts a single hyphen."
    elif "concrete edit" in prompt:
        answer = "Change return a - b to return a + b."
        evidence = "The add helper should sum both operands."
    elif "file/function" in prompt:
        answer = "calculator.py::add contains the incorrect operator."
        evidence = "The problem names add(a, b), and the retrieved snippet contains the implementation."
    else:
        answer = "The add helper returns subtraction results for positive integers."
        evidence = "Returning a - b contradicts the add function contract."
    return {
        "sub_answer": answer,
        "confidence": 0.88,
        "supporting_evidence": [evidence],
        "contradicting_evidence": [],
        "recommended_file_checks": ["Inspect the referenced function body."],
        "recommended_test_checks": ["Run the fail-to-pass regression."],
        "likely_failure_modes": ["Patch touches unrelated behavior."],
    }


def _mock_confidence(prompt: str) -> dict[str, Any]:
    match = re.search(r'"step_id"\s*:\s*(\d+)', prompt)
    step_id = int(match.group(1)) if match else 0
    return {
        "step_id": step_id,
        "confidence": 0.82,
        "agreement_count": 3,
        "disagreement_count": 0,
        "mean_reference_confidence": 0.88,
        "dominant_reference_answer": "The reference answers agree with the original public repair claim.",
        "dominant_failure_modes": ["No dominant failure mode in mock references."],
        "should_refine": False,
        "explanation": "All mock re-solves agree at the repair-claim level.",
    }


def _mock_repair_pilot_ssr_proposal(prompt: str) -> dict[str, Any]:
    solution = _mock_initial_solution(prompt)
    return {
        "repair_proposal": {
            "revised_diagnosis": solution["diagnosis"],
            "why_initial_patch_failed": "The environment feedback shows the previous edit did not satisfy the focused regression.",
            "proposed_patch": solution["patch"],
            "confidence": 0.84,
        },
        "socratic_steps": [
            {
                "step_id": 1,
                "sub_question": "What did the environment feedback reveal?",
                "sub_answer": "The focused fail-to-pass behavior is still not repaired by the previous patch.",
                "category": "failure_interpretation",
            },
            {
                "step_id": 2,
                "sub_question": "Which assumption in the initial patch was wrong?",
                "sub_answer": "The initial patch did not directly implement the behavior required by the failing test.",
                "category": "bad_assumption",
            },
            {
                "step_id": 3,
                "sub_question": "What code behavior must be changed now?",
                "sub_answer": solution["repair_plan"][-1],
                "category": "edit_decision",
            },
            {
                "step_id": 4,
                "sub_question": "What regression risk could this edit introduce?",
                "sub_answer": "The edit should remain localized to avoid changing unrelated behavior.",
                "category": "regression_risk",
            },
        ],
    }


def _mock_repair_pilot_resolve(prompt: str) -> dict[str, Any]:
    if "slugify" in prompt:
        return {
            "sub_answer": "Whitespace should be collapsed with split() and joined with one hyphen.",
            "confidence": 0.88,
            "patch_implication": "Use '-'.join(value.split()) in slugify.py while preserving strip and lower.",
            "likely_failure_modes": ["Changing lowercasing or trimming would regress pass-to-pass behavior."],
            "supporting_evidence": ["The failing behavior concerns tabs, spaces, and the hyphen separator."],
            "contradicting_evidence": [],
        }
    return {
        "sub_answer": "The add helper must return the sum of both operands.",
        "confidence": 0.88,
        "patch_implication": "Change calculator.py::add from return a - b to return a + b.",
        "likely_failure_modes": ["Changing the function signature would regress callers."],
        "supporting_evidence": ["The observed failure concerns positive integer addition."],
        "contradicting_evidence": [],
    }


def _mock_json_repair_response(prompt: str, stage: str) -> str:
    from .json_repair_pilot import mock_json_repair_response

    return mock_json_repair_response(prompt, stage)
