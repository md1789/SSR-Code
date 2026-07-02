from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from ..models import ModelClient
from ..prompts import plan_evaluation_messages, plan_regeneration_messages
from .schemas import InitialSolution, SWEInstance, extract_json


class PlanRefiner:
    def __init__(self, model: ModelClient, model_config: ModelConfig):
        self.model = model
        self.model_config = model_config

    def maybe_refine_plan(
        self, instance: SWEInstance, context: dict[str, Any], solution: InitialSolution
    ) -> tuple[InitialSolution, dict[str, Any], bool]:
        eval_messages = plan_evaluation_messages(instance, context, solution)
        eval_completion = self.model.complete(
            eval_messages,
            temperature=0.0,
            max_tokens=min(self.model_config.max_tokens, 2048),
            response_format="json_object",
        )
        feedback = extract_json(eval_completion)
        artifacts: dict[str, Any] = {
            "plan_evaluation_prompt": eval_messages,
            "plan_evaluation_completion": eval_completion,
            "plan_evaluation": feedback,
        }
        if bool(feedback.get("plan_adequate", False)):
            return solution, artifacts, False
        regen_messages = plan_regeneration_messages(instance, context, solution, feedback)
        regen_completion = self.model.complete(
            regen_messages,
            temperature=self.model_config.temperature,
            max_tokens=self.model_config.max_tokens,
            response_format="json_object",
        )
        regenerated = InitialSolution.from_json_text(regen_completion)
        artifacts |= {"plan_regeneration_prompt": regen_messages, "plan_regeneration_completion": regen_completion}
        return regenerated, artifacts, True

