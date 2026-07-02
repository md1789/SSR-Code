from __future__ import annotations

import json
from typing import Any

from .ssr.schemas import ConfidenceScore, InitialSolution, ResolveAnswer, SWEInstance, SocraticStep


SYSTEM_CODE_REPAIR = (
    "You are an expert code repair agent. Use concise public engineering rationales only. "
    "Do not reveal hidden chain-of-thought. Return strict JSON matching the requested schema."
)

PATCH_FORMAT_RULES = """Patch format requirements:
- The patch string must be a valid unified diff accepted by git apply.
- The patch must apply to the original base checkout, not to a tree that already has a previous patch applied.
- For repair/refinement, return a complete revised patch against the base checkout; do not return an incremental diff from the previous patch.
- Include file headers: diff --git a/path b/path, --- a/path, +++ b/path.
- Every hunk header must use numeric ranges, for example @@ -12,7 +12,9 @@ optional context.
- Do not use function-only hunk headers such as @@ def name(...):.
- Include enough unchanged context lines for git apply to locate the edit.
- For isolated tasks such as FeedbackEval, the patch should modify the actual source file (usually solution.py) and not test files.
- If you cannot produce a valid unified diff, return only replacement contents for solution.py and the harness will convert it into a unified diff.
- If repository context shows source lines prefixed like "123: code", use the number only to calculate hunk headers; never include "123:" prefixes in patch lines.
- Do not include Markdown fences inside the JSON string."""


def _context_block(context: dict[str, Any]) -> str:
    snippets = context.get("snippets", [])
    if not snippets:
        return "No repository snippets were retrieved."
    parts = []
    for item in snippets:
        path = item.get("path", "")
        text = item.get("text", "")
        parts.append(f"FILE: {path}\n{text}")
    return "\n\n".join(parts)


def _instance_block(instance: SWEInstance) -> str:
    hints = instance.hints_text or ""
    return (
        f"Instance ID: {instance.instance_id}\n"
        f"Repo: {instance.repo}\n"
        f"Base commit: {instance.base_commit}\n"
        f"Problem statement:\n{instance.problem_statement}\n"
        f"Hints allowed by config:\n{hints}\n"
        f"Fail-to-pass tests: {json.dumps(instance.fail_to_pass)}\n"
        f"Pass-to-pass tests: {json.dumps(instance.pass_to_pass)}"
    )


def initial_solution_messages(instance: SWEInstance, context: dict[str, Any]) -> list[dict[str, str]]:
    user = f"""TASK: initial_solution

Generate a SWE-bench code repair solution. Return strict JSON:
{{
  "diagnosis": "concise public diagnosis",
  "repair_plan": ["ordered engineering actions"],
  "socratic_trace": [
    {{
      "step_id": 0,
      "sub_question": "explicit repair-relevant question",
      "sub_answer": "auditable public answer",
      "files_referenced": ["path.py"],
      "assumptions": ["assumption"],
      "expected_code_effect": "effect",
      "risk": "risk"
    }}
  ],
  "patch": "unified diff",
  "test_plan": ["tests or checks"]
}}

Use public engineering claims as Socratic steps. Do not include gold patches, hidden tests, or hidden reasoning.

{PATCH_FORMAT_RULES}

{_instance_block(instance)}

Repository context:
{_context_block(context)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def self_refine_critique_messages(instance: SWEInstance, context: dict[str, Any], solution: InitialSolution) -> list[dict[str, str]]:
    user = f"""TASK: self_refine_critique

Critique the whole proposed solution before tests. Return strict JSON:
{{
  "clear_critical_error": true,
  "confidence": 0.0,
  "critique": "specific issue or no clear issue",
  "suggested_fix": "revision direction",
  "risk_notes": ["risk"]
}}

Only use the problem statement and repository context. Do not use gold patches or hidden tests.

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Proposed solution:
{json.dumps(solution.to_dict(), indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def self_refine_revise_messages(
    instance: SWEInstance, context: dict[str, Any], solution: InitialSolution, critique: dict[str, Any]
) -> list[dict[str, str]]:
    user = f"""TASK: self_refine_revise

Revise the proposed solution using the holistic critique. Return the same strict JSON schema as initial_solution.

{PATCH_FORMAT_RULES}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Original solution:
{json.dumps(solution.to_dict(), indent=2)}

Critique:
{json.dumps(critique, indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def decomposition_messages(instance: SWEInstance, context: dict[str, Any], solution: InitialSolution) -> list[dict[str, str]]:
    user = f"""TASK: socratic_decomposition

Decompose the proposed repair response into explicit, auditable Socratic steps. Favor units for bug diagnosis, fault localization, API behavior, edge cases, proposed edits, regression risk, and test strategy.

Return strict JSON:
{{
  "steps": [
    {{
      "step_id": 0,
      "sub_question": "clear interrogative question",
      "sub_answer": "concise public engineering answer",
      "depends_on": [],
      "files_referenced": ["path.py"],
      "symbols_referenced": ["function_name"],
      "assumptions": ["assumption"],
      "patch_relevance": "diagnosis|localization|edit|test|risk|other"
    }}
  ]
}}

Do not create hidden chain-of-thought. Convert the visible diagnosis, plan, patch, and test plan into public repair claims.

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Current solution:
{json.dumps(solution.to_dict(), indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def resolve_step_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    previous_steps: list[SocraticStep],
    step: SocraticStep,
    *,
    current_patch: str | None,
) -> list[dict[str, str]]:
    patch_text = current_patch if current_patch is not None else "[patch withheld by config]"
    user = f"""TASK: socratic_resolve_step

Independently re-solve only the current sub-question under controlled context. Assume previous Socratic steps are the only prior claims available. Do not solve downstream steps.

Return strict JSON:
{{
  "sub_answer": "answer to current sub-question",
  "confidence": 0.0,
  "supporting_evidence": ["evidence"],
  "contradicting_evidence": ["evidence"],
  "recommended_file_checks": ["check"],
  "recommended_test_checks": ["check"],
  "likely_failure_modes": ["failure mode"]
}}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Previous Socratic steps:
{json.dumps([step_item.to_dict() for step_item in previous_steps], indent=2)}

Current sub-question:
{step.sub_question}

Current patch context:
{patch_text}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def confidence_messages(step: SocraticStep, references: list[ResolveAnswer]) -> list[dict[str, str]]:
    # The SSR paper emphasizes strict context control for confidence estimation.
    user = f"""TASK: socratic_confidence

Compare the original sub-answer to the independently re-solved reference answers. Use only this candidate answer and reference set.

Return strict JSON:
{{
  "step_id": {step.step_id},
  "confidence": 0.0,
  "agreement_count": 0,
  "disagreement_count": 0,
  "mean_reference_confidence": 0.0,
  "dominant_reference_answer": "majority or best-supported answer",
  "dominant_failure_modes": ["failure mode"],
  "should_refine": true,
  "explanation": "brief comparison"
}}

Original sub-answer:
{step.sub_answer}

Reference answers:
{json.dumps([ref.to_dict() for ref in references], indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def refinement_messages(
    instance: SWEInstance,
    solution: InitialSolution,
    decomposition_steps: list[SocraticStep],
    weakest_step: SocraticStep,
    confidence: ConfidenceScore,
    references: list[ResolveAnswer],
) -> list[dict[str, str]]:
    socratic_feedback = (
        f"In the public repair step '{weakest_step.sub_question}', the original answer was "
        f"'{weakest_step.sub_answer}'. Independent re-solving better supports "
        f"'{confidence.dominant_reference_answer}'. Revise the diagnosis and patch so this "
        "specific issue is addressed without broad unrelated changes."
    )
    user = f"""TASK: socratic_refinement

Use the Socratic feedback below as targeted natural-language feedback. Return strict JSON:
{{
  "revised_diagnosis": "diagnosis",
  "revised_socratic_trace": [
    {{
      "step_id": 0,
      "sub_question": "question",
      "sub_answer": "answer",
      "files_referenced": ["path.py"],
      "assumptions": ["assumption"],
      "expected_code_effect": "effect",
      "risk": "risk"
    }}
  ],
  "refined_patch": "unified diff",
  "test_plan": ["test"],
  "why_refinement_should_help": "brief reason",
  "risk_assessment": "brief risk"
}}

{PATCH_FORMAT_RULES}

{_instance_block(instance)}

Original diagnosis:
{solution.diagnosis}

Original patch:
{solution.patch}

Original public Socratic trace:
{json.dumps([step.to_dict() for step in decomposition_steps], indent=2)}

Socratic feedback:
{socratic_feedback}

Evidence and likely failure modes from re-solving:
{json.dumps([ref.to_dict() for ref in references], indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def comparator_messages(
    instance: SWEInstance,
    original_patch: str,
    refined_patch: str,
    confidence: ConfidenceScore | None,
) -> list[dict[str, str]]:
    user = f"""TASK: patch_comparator

Compare the original and refined patches before tests. Do not assume the comparator is authoritative; it is only an auditable pre-test preference.

Return strict JSON:
{{
  "preferred_patch_before_tests": "original|refined",
  "reason": "brief reason",
  "expected_correctness_delta": 0.0,
  "expected_regression_risk_delta": 0.0,
  "patch_size_delta": 0,
  "files_changed_delta": 0,
  "confidence_delta": 0.0,
  "error_detection_notes": ["note"]
}}

{_instance_block(instance)}

Original patch:
{original_patch}

Refined patch:
{refined_patch}

Weakest-step confidence summary:
{json.dumps(confidence.to_dict() if confidence else {}, indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def plan_evaluation_messages(instance: SWEInstance, context: dict[str, Any], solution: InitialSolution) -> list[dict[str, str]]:
    user = f"""TASK: plan_evaluation

Evaluate whether the high-level repair plan is adequate before step-level refinement. Return strict JSON:
{{
  "plan_adequate": true,
  "confidence": 0.0,
  "problems": ["problem"],
  "revised_plan": ["plan step"]
}}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Current repair plan:
{json.dumps(solution.repair_plan, indent=2)}

Current diagnosis and patch:
{solution.diagnosis}
{solution.patch}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def plan_regeneration_messages(
    instance: SWEInstance, context: dict[str, Any], solution: InitialSolution, plan_feedback: dict[str, Any]
) -> list[dict[str, str]]:
    user = f"""TASK: plan_regeneration

The high-level repair plan was judged inadequate. Regenerate the solution once using the revised plan. Return the same strict JSON schema as initial_solution.

{PATCH_FORMAT_RULES}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Previous solution:
{json.dumps(solution.to_dict(), indent=2)}

Plan feedback:
{json.dumps(plan_feedback, indent=2)}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]


def patch_repair_messages(
    instance: SWEInstance,
    context: dict[str, Any],
    patch: str,
    error: str,
) -> list[dict[str, str]]:
    user = f"""TASK: patch_repair

Repair the proposed patch so it is a valid unified diff accepted by git apply. Preserve the intended code change as narrowly as possible.

Return strict JSON:
{{
  "patch": "valid unified diff"
}}

{PATCH_FORMAT_RULES}

{_instance_block(instance)}

Repository context:
{_context_block(context)}

Malformed patch:
{patch}

Parser/apply error:
{error}
"""
    return [{"role": "system", "content": SYSTEM_CODE_REPAIR}, {"role": "user", "content": user}]
