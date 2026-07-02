from __future__ import annotations

import random
from typing import Any

from ..baselines.direct_agent import DirectAgent
from ..baselines.self_refine import SelfRefineAgent
from ..config import ModelConfig, SSRConfig
from ..models import ModelClient
from .confidence import ConfidenceEstimator, select_weakest_step
from .decomposition import SocraticDecomposer
from .plan_refinement import PlanRefiner
from .refinement import SocraticRefiner
from .schemas import ConfidenceScore, InitialSolution, SWEInstance
from .verification import StepVerifier


SSR_METHODS = {
    "ssr_lin",
    "ssr_ada",
    "ssr_plan",
    "ssr_no_confidence_selection",
    "ssr_no_multi_resolve",
    "ssr_refine_all_low_confidence",
    "ssr_no_plan_refinement",
    "ssr_patch_context_off",
    "ssr_oracle_test_feedback",
}


class SSRController:
    def __init__(self, model: ModelClient, model_config: ModelConfig, ssr_config: SSRConfig):
        self.model = model
        self.model_config = model_config
        self.ssr_config = ssr_config
        self.direct = DirectAgent(model, model_config)
        self.self_refine = SelfRefineAgent(model, model_config)
        self.plan_refiner = PlanRefiner(model, model_config)
        self.decomposer = SocraticDecomposer(model, model_config)
        self.verifier = StepVerifier(model, model_config, ssr_config)
        self.confidence = ConfidenceEstimator(model, model_config, ssr_config)
        self.refiner = SocraticRefiner(model, model_config)
        self.random = random.Random(ssr_config.random_seed)

    def run(self, method: str, instance: SWEInstance, context: dict[str, Any]) -> dict[str, Any]:
        if method not in SSR_METHODS:
            raise ValueError(f"Unsupported SSR method: {method}")
        initial, artifacts = self.direct.generate_solution(instance, context)
        current = initial
        plan_refined = False

        if method == "ssr_plan":
            current, plan_artifacts, plan_refined = self.plan_refiner.maybe_refine_plan(instance, context, current)
            artifacts |= plan_artifacts

        self_refine_route_used = False
        if method in {"ssr_ada", "ssr_plan", "ssr_no_plan_refinement", "ssr_patch_context_off", "ssr_oracle_test_feedback"}:
            critique, critique_artifacts = self.self_refine.critique(instance, context, current)
            artifacts |= critique_artifacts | {"self_refine_gate": critique}
            if bool(critique.get("clear_critical_error", False)) and float(critique.get("confidence", 0.0)) < 1.0:
                current, revise_artifacts = self.self_refine.revise(instance, context, current, critique)
                artifacts |= revise_artifacts
                self_refine_route_used = True

        confidence_scores: list[ConfidenceScore] = []
        selected_confidence: ConfidenceScore | None = None
        selected_label = "refined"
        comparator = None

        if not self_refine_route_used:
            iterations = max(1, self.ssr_config.k_iterations)
            if method not in {"ssr_lin"}:
                iterations = 1
            for idx in range(iterations):
                current, iteration_artifacts, selected_confidence = self._socratic_iteration(
                    method, instance, context, current, iteration_index=idx
                )
                artifacts[f"ssr_iteration_{idx}"] = iteration_artifacts
                confidence_scores.extend(iteration_artifacts.get("confidence_scores", []))
            comparator = artifacts[f"ssr_iteration_{iterations - 1}"].get("comparator")
            selected_label = comparator.get("preferred_patch_before_tests", "refined") if comparator else "refined"

        selected_patch = initial.patch if selected_label == "original" else current.patch
        if self_refine_route_used:
            selected_label = "self_refine"
            selected_patch = current.patch

        candidate_patches = {"original": initial.patch}
        if current.patch != initial.patch or not self_refine_route_used:
            candidate_patches["refined"] = current.patch
        candidate_patches["selected"] = selected_patch

        total_resolves = sum(
            len(value.get("resolve_outputs_flat", []))
            for key, value in artifacts.items()
            if key.startswith("ssr_iteration_") and isinstance(value, dict)
        )
        ssr_metrics = {
            "plan_refined": plan_refined,
            "self_refine_route_used": self_refine_route_used,
            "number_of_steps": len(confidence_scores),
            "number_of_re_solves": total_resolves,
            "mean_step_confidence": _mean([score["confidence"] for score in confidence_scores]),
            "min_step_confidence": min([score["confidence"] for score in confidence_scores], default=None),
            "weakest_step_category": artifacts.get("ssr_iteration_0", {}).get("weakest_step", {}).get("patch_relevance"),
            "refinement_triggered": not self_refine_route_used,
            "refinement_kept": selected_label in {"refined", "selected"},
            "oracle_test_feedback": method == "ssr_oracle_test_feedback",
            "selected_step_confidence": selected_confidence.confidence if selected_confidence else None,
        }

        return {
            "method": method,
            "diagnosis": current.diagnosis,
            "patch": selected_patch,
            "test_plan": current.test_plan,
            "candidate_patches": candidate_patches,
            "selected_patch_label": "selected",
            "artifacts": artifacts
            | {
                "initial_solution": initial.to_dict(),
                "final_solution": current.to_dict(),
                "selected_patch_label": selected_label,
            },
            "ssr_metrics": ssr_metrics,
        }

    def _socratic_iteration(
        self,
        method: str,
        instance: SWEInstance,
        context: dict[str, Any],
        solution: InitialSolution,
        *,
        iteration_index: int,
    ) -> tuple[InitialSolution, dict[str, Any], ConfidenceScore | None]:
        decomposition, artifacts = self.decomposer.decompose(instance, context, solution)
        scores = []
        all_resolves = {}
        flat_resolves = []
        for idx, step in enumerate(decomposition.steps):
            previous_steps = decomposition.steps[:idx]
            m_resolves = 1 if method == "ssr_no_multi_resolve" else self.ssr_config.m_resolves
            include_patch = False if method == "ssr_patch_context_off" else self.ssr_config.include_patch_in_resolve_context
            references, resolve_artifacts = self.verifier.resolve_step(
                instance,
                context,
                previous_steps,
                step,
                current_patch=solution.patch,
                m_resolves=m_resolves,
                include_patch=include_patch,
            )
            score, confidence_artifacts = self.confidence.score(step, references)
            scores.append(score)
            all_resolves[str(step.step_id)] = {
                "step": step.to_dict(),
                "references": [ref.to_dict() for ref in references],
                "confidence": score.to_dict(),
                "resolve_artifacts": resolve_artifacts,
                "confidence_artifacts": confidence_artifacts,
            }
            flat_resolves.extend(ref.to_dict() for ref in references)

        random_index = self.random.randrange(len(scores)) if method == "ssr_no_confidence_selection" and scores else None
        weakest_score = select_weakest_step(scores, random_index=random_index)
        step_by_id = {step.step_id: step for step in decomposition.steps}
        weakest_step = step_by_id[weakest_score.step_id]
        references = [
            ref
            for ref_dict in all_resolves[str(weakest_step.step_id)]["references"]
            for ref in []
        ]
        # Rehydrate only the selected references from stored dicts to keep artifact serialization simple.
        from .schemas import ResolveAnswer

        references = [ResolveAnswer(**ref_dict) for ref_dict in all_resolves[str(weakest_step.step_id)]["references"]]

        refinement, refinement_artifacts = self.refiner.refine(
            instance,
            solution,
            decomposition.steps,
            weakest_step,
            weakest_score,
            references,
        )
        refined_solution = refinement.to_initial_solution(solution)
        comparator, comparator_artifacts = self.refiner.compare(instance, solution.patch, refined_solution.patch, weakest_score)

        artifacts |= refinement_artifacts | comparator_artifacts
        artifacts |= {
            "iteration_index": iteration_index,
            "resolve_outputs_by_step": all_resolves,
            "resolve_outputs_flat": flat_resolves,
            "confidence_scores": [score.to_dict() for score in scores],
            "weakest_step": weakest_step.to_dict(),
            "weakest_confidence": weakest_score.to_dict(),
            "random_step_selection": random_index is not None,
            "refine_all_low_confidence": method == "ssr_refine_all_low_confidence",
            "low_confidence_steps": [
                score.to_dict() for score in scores if score.confidence < self.ssr_config.confidence_threshold
            ],
        }
        return refined_solution, artifacts, weakest_score


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
