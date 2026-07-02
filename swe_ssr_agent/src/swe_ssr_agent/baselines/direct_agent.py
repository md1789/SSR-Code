from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from ..models import ModelClient
from ..prompts import initial_solution_messages
from ..ssr.schemas import InitialSolution, SWEInstance


class DirectAgent:
    def __init__(self, model: ModelClient, model_config: ModelConfig):
        self.model = model
        self.model_config = model_config

    def generate_solution(self, instance: SWEInstance, context: dict[str, Any]) -> tuple[InitialSolution, dict[str, Any]]:
        messages = initial_solution_messages(instance, context)
        completion = self.model.complete(
            messages,
            temperature=self.model_config.temperature,
            max_tokens=self.model_config.max_tokens,
            response_format="json_object",
        )
        solution = InitialSolution.from_json_text(completion)
        return solution, {"initial_solution_prompt": messages, "initial_solution_completion": completion}

    def run(self, instance: SWEInstance, context: dict[str, Any]) -> dict[str, Any]:
        solution, artifacts = self.generate_solution(instance, context)
        return {
            "method": "direct",
            "diagnosis": solution.diagnosis,
            "patch": solution.patch,
            "test_plan": solution.test_plan,
            "candidate_patches": {"final": solution.patch},
            "selected_patch_label": "final",
            "artifacts": artifacts | {"initial_solution": solution.to_dict()},
            "ssr_metrics": {},
        }

