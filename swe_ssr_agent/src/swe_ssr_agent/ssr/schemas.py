from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


PATCH_RELEVANCE = {"diagnosis", "localization", "edit", "test", "risk", "other"}


@dataclass
class SWEInstance:
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str | None = None
    test_patch: str | None = None
    fail_to_pass: list[str] = field(default_factory=list)
    pass_to_pass: list[str] = field(default_factory=list)
    source: str = "unknown"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "unknown") -> "SWEInstance":
        return cls(
            instance_id=str(data.get("instance_id") or data.get("id")),
            repo=str(data.get("repo", "")),
            base_commit=str(data.get("base_commit", "")),
            problem_statement=str(data.get("problem_statement", data.get("problem", ""))),
            hints_text=data.get("hints_text"),
            test_patch=data.get("test_patch"),
            fail_to_pass=_list_field(data.get("fail_to_pass", data.get("FAIL_TO_PASS"))),
            pass_to_pass=_list_field(data.get("pass_to_pass", data.get("PASS_TO_PASS"))),
            source=source,
            extra={key: val for key, val in data.items() if key not in _INSTANCE_KEYS},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_INSTANCE_KEYS = {
    "instance_id",
    "id",
    "repo",
    "base_commit",
    "problem_statement",
    "problem",
    "hints_text",
    "test_patch",
    "fail_to_pass",
    "pass_to_pass",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
}


@dataclass
class InitialTraceStep:
    step_id: int
    sub_question: str
    sub_answer: str
    files_referenced: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    expected_code_effect: str = ""
    risk: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InitialTraceStep":
        return cls(
            step_id=int(data.get("step_id", 0)),
            sub_question=str(data.get("sub_question", "")),
            sub_answer=str(data.get("sub_answer", "")),
            files_referenced=_list_of_str(data.get("files_referenced")),
            assumptions=_list_of_str(data.get("assumptions")),
            expected_code_effect=str(data.get("expected_code_effect", "")),
            risk=str(data.get("risk", "")),
        )


@dataclass
class InitialSolution:
    diagnosis: str
    repair_plan: list[str]
    socratic_trace: list[InitialTraceStep]
    patch: str
    test_plan: list[str]
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json_text(cls, text: str) -> "InitialSolution":
        data = extract_json(text)
        return cls(
            diagnosis=str(data.get("diagnosis", "")),
            repair_plan=_list_of_str(data.get("repair_plan")),
            socratic_trace=[InitialTraceStep.from_dict(item) for item in data.get("socratic_trace", [])],
            patch=str(data.get("patch", "")),
            test_plan=_list_of_str(data.get("test_plan")),
            raw=data,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "diagnosis": self.diagnosis,
            "repair_plan": self.repair_plan,
            "socratic_trace": [asdict(step) for step in self.socratic_trace],
            "patch": self.patch,
            "test_plan": self.test_plan,
        }


@dataclass
class SocraticStep:
    step_id: int
    sub_question: str
    sub_answer: str
    depends_on: list[int] = field(default_factory=list)
    files_referenced: list[str] = field(default_factory=list)
    symbols_referenced: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    patch_relevance: str = "other"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SocraticStep":
        relevance = str(data.get("patch_relevance", "other"))
        if relevance not in PATCH_RELEVANCE:
            relevance = "other"
        return cls(
            step_id=int(data.get("step_id", 0)),
            sub_question=str(data.get("sub_question", "")),
            sub_answer=str(data.get("sub_answer", "")),
            depends_on=[int(item) for item in data.get("depends_on", [])],
            files_referenced=_list_of_str(data.get("files_referenced")),
            symbols_referenced=_list_of_str(data.get("symbols_referenced")),
            assumptions=_list_of_str(data.get("assumptions")),
            patch_relevance=relevance,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Decomposition:
    steps: list[SocraticStep]
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json_text(cls, text: str) -> "Decomposition":
        data = extract_json(text)
        steps = [SocraticStep.from_dict(item) for item in data.get("steps", [])]
        return cls(steps=steps, raw=data)

    def to_dict(self) -> dict[str, Any]:
        return {"steps": [step.to_dict() for step in self.steps]}


@dataclass
class ResolveAnswer:
    sub_answer: str
    confidence: float
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    recommended_file_checks: list[str] = field(default_factory=list)
    recommended_test_checks: list[str] = field(default_factory=list)
    likely_failure_modes: list[str] = field(default_factory=list)

    @classmethod
    def from_json_text(cls, text: str) -> "ResolveAnswer":
        data = extract_json(text)
        return cls(
            sub_answer=str(data.get("sub_answer", "")),
            confidence=float(data.get("confidence", 0.0)),
            supporting_evidence=_list_of_str(data.get("supporting_evidence")),
            contradicting_evidence=_list_of_str(data.get("contradicting_evidence")),
            recommended_file_checks=_list_of_str(data.get("recommended_file_checks")),
            recommended_test_checks=_list_of_str(data.get("recommended_test_checks")),
            likely_failure_modes=_list_of_str(data.get("likely_failure_modes")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ConfidenceScore:
    step_id: int
    confidence: float
    agreement_count: int
    disagreement_count: int
    mean_reference_confidence: float
    dominant_reference_answer: str
    dominant_failure_modes: list[str]
    should_refine: bool
    explanation: str

    @classmethod
    def from_json_text(cls, text: str) -> "ConfidenceScore":
        data = extract_json(text)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfidenceScore":
        return cls(
            step_id=int(data.get("step_id", 0)),
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
            agreement_count=int(data.get("agreement_count", 0)),
            disagreement_count=int(data.get("disagreement_count", 0)),
            mean_reference_confidence=float(data.get("mean_reference_confidence", 0.0)),
            dominant_reference_answer=str(data.get("dominant_reference_answer", "")),
            dominant_failure_modes=_list_of_str(data.get("dominant_failure_modes")),
            should_refine=bool(data.get("should_refine", False)),
            explanation=str(data.get("explanation", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefinementOutput:
    revised_diagnosis: str
    revised_socratic_trace: list[dict[str, Any]]
    refined_patch: str
    test_plan: list[str]
    why_refinement_should_help: str
    risk_assessment: str
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json_text(cls, text: str) -> "RefinementOutput":
        data = extract_json(text)
        return cls(
            revised_diagnosis=str(data.get("revised_diagnosis", "")),
            revised_socratic_trace=list(data.get("revised_socratic_trace", []) or []),
            refined_patch=str(data.get("refined_patch", "")),
            test_plan=_list_of_str(data.get("test_plan")),
            why_refinement_should_help=str(data.get("why_refinement_should_help", "")),
            risk_assessment=str(data.get("risk_assessment", "")),
            raw=data,
        )

    def to_initial_solution(self, previous: InitialSolution) -> InitialSolution:
        trace = []
        for idx, item in enumerate(self.revised_socratic_trace):
            if isinstance(item, dict):
                trace.append(
                    InitialTraceStep.from_dict(
                        {
                            "step_id": item.get("step_id", idx),
                            "sub_question": item.get("sub_question", ""),
                            "sub_answer": item.get("sub_answer", ""),
                            "files_referenced": item.get("files_referenced", []),
                            "assumptions": item.get("assumptions", []),
                            "expected_code_effect": item.get("expected_code_effect", ""),
                            "risk": item.get("risk", ""),
                        }
                    )
                )
        return InitialSolution(
            diagnosis=self.revised_diagnosis or previous.diagnosis,
            repair_plan=previous.repair_plan,
            socratic_trace=trace or previous.socratic_trace,
            patch=self.refined_patch or previous.patch,
            test_plan=self.test_plan or previous.test_plan,
            raw=self.raw,
        )


@dataclass
class PatchComparatorOutput:
    preferred_patch_before_tests: str
    reason: str
    expected_correctness_delta: float
    expected_regression_risk_delta: float
    patch_size_delta: int
    files_changed_delta: int
    confidence_delta: float
    error_detection_notes: list[str]

    @classmethod
    def from_json_text(cls, text: str) -> "PatchComparatorOutput":
        data = extract_json(text)
        preferred = str(data.get("preferred_patch_before_tests", "refined"))
        if preferred not in {"original", "refined"}:
            preferred = "refined"
        return cls(
            preferred_patch_before_tests=preferred,
            reason=str(data.get("reason", "")),
            expected_correctness_delta=float(data.get("expected_correctness_delta", 0.0)),
            expected_regression_risk_delta=float(data.get("expected_regression_risk_delta", 0.0)),
            patch_size_delta=int(data.get("patch_size_delta", 0)),
            files_changed_delta=int(data.get("files_changed_delta", 0)),
            confidence_delta=float(data.get("confidence_delta", 0.0)),
            error_detection_notes=_list_of_str(data.get("error_detection_notes")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Response did not contain a JSON object: {text[:200]}")
        return json.loads(match.group(0))


def _list_of_str(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def _list_field(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return [stripped]
            return _list_of_str(parsed)
        return [stripped]
    return _list_of_str(value)
