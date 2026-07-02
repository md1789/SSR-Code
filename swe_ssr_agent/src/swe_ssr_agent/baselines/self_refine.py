from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from ..models import ModelClient
from ..prompts import self_refine_critique_messages, self_refine_revise_messages
from ..ssr.schemas import InitialSolution, SWEInstance, extract_json
from .direct_agent import DirectAgent


class SelfRefineAgent:
    def __init__(self, model: ModelClient, model_config: ModelConfig):
        self.model = model
        self.model_config = model_config
        self.direct = DirectAgent(model, model_config)

    def critique(self, instance: SWEInstance, context: dict[str, Any], solution: InitialSolution) -> tuple[dict[str, Any], dict[str, Any]]:
        messages = self_refine_critique_messages(instance, context, solution)
        completion = self.model.complete(
            messages,
            temperature=self.model_config.temperature,
            max_tokens=self.model_config.max_tokens,
            response_format="json_object",
        )
        return extract_json(completion), {"self_refine_critique_prompt": messages, "self_refine_critique_completion": completion}

    def revise(
        self, instance: SWEInstance, context: dict[str, Any], solution: InitialSolution, critique: dict[str, Any]
    ) -> tuple[InitialSolution, dict[str, Any]]:
        messages = self_refine_revise_messages(instance, context, solution, critique)
        completion = self.model.complete(
            messages,
            temperature=self.model_config.temperature,
            max_tokens=self.model_config.max_tokens,
            response_format="json_object",
        )
        return InitialSolution.from_json_text(completion), {"self_refine_revise_prompt": messages, "self_refine_revise_completion": completion}

    def run(self, instance: SWEInstance, context: dict[str, Any]) -> dict[str, Any]:
        initial, artifacts = self.direct.generate_solution(instance, context)
        critique, critique_artifacts = self.critique(instance, context, initial)
        revised, revise_artifacts = self.revise(instance, context, initial, critique)
        artifacts |= critique_artifacts | revise_artifacts
        return {
            "method": "self_refine",
            "diagnosis": revised.diagnosis,
            "patch": revised.patch,
            "test_plan": revised.test_plan,
            "candidate_patches": {"initial": initial.patch, "final": revised.patch},
            "selected_patch_label": "final",
            "artifacts": artifacts
            | {
                "initial_solution": initial.to_dict(),
                "self_refine_critique": critique,
                "revised_solution": revised.to_dict(),
            },
            "ssr_metrics": {},
        }

