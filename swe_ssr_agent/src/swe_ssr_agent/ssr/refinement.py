from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from ..models import ModelClient
from ..prompts import comparator_messages, refinement_messages
from .schemas import (
    ConfidenceScore,
    InitialSolution,
    PatchComparatorOutput,
    RefinementOutput,
    ResolveAnswer,
    SWEInstance,
    SocraticStep,
)


class SocraticRefiner:
    def __init__(self, model: ModelClient, model_config: ModelConfig):
        self.model = model
        self.model_config = model_config

    def refine(
        self,
        instance: SWEInstance,
        solution: InitialSolution,
        decomposition_steps: list[SocraticStep],
        weakest_step: SocraticStep,
        confidence: ConfidenceScore,
        references: list[ResolveAnswer],
    ) -> tuple[RefinementOutput, dict[str, Any]]:
        messages = refinement_messages(instance, solution, decomposition_steps, weakest_step, confidence, references)
        completion = self.model.complete(
            messages,
            temperature=self.model_config.temperature,
            max_tokens=self.model_config.max_tokens,
            response_format="json_object",
        )
        output = RefinementOutput.from_json_text(completion)
        return output, {"refinement_prompt": messages, "refinement_completion": completion, "refinement": output.raw}

    def compare(
        self,
        instance: SWEInstance,
        original_patch: str,
        refined_patch: str,
        confidence: ConfidenceScore | None,
    ) -> tuple[PatchComparatorOutput, dict[str, Any]]:
        messages = comparator_messages(instance, original_patch, refined_patch, confidence)
        completion = self.model.complete(
            messages,
            temperature=0.0,
            max_tokens=min(self.model_config.max_tokens, 2048),
            response_format="json_object",
        )
        output = PatchComparatorOutput.from_json_text(completion)
        return output, {"comparator_prompt": messages, "comparator_completion": completion, "comparator": output.to_dict()}

