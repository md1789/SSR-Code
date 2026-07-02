from __future__ import annotations

from typing import Any

from ..config import ModelConfig
from ..models import ModelClient
from ..prompts import decomposition_messages
from .schemas import Decomposition, InitialSolution, SWEInstance


class SocraticDecomposer:
    def __init__(self, model: ModelClient, model_config: ModelConfig):
        self.model = model
        self.model_config = model_config

    def decompose(self, instance: SWEInstance, context: dict[str, Any], solution: InitialSolution) -> tuple[Decomposition, dict[str, Any]]:
        messages = decomposition_messages(instance, context, solution)
        completion = self.model.complete(
            messages,
            temperature=self.model_config.temperature,
            max_tokens=self.model_config.max_tokens,
            response_format="json_object",
        )
        decomposition = Decomposition.from_json_text(completion)
        return decomposition, {"decomposition_prompt": messages, "decomposition_completion": completion, "decomposition": decomposition.to_dict()}

