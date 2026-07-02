from __future__ import annotations

from typing import Any

from ..config import ModelConfig, SSRConfig
from ..models import ModelClient
from ..prompts import resolve_step_messages
from .schemas import ResolveAnswer, SWEInstance, SocraticStep


class StepVerifier:
    def __init__(self, model: ModelClient, model_config: ModelConfig, ssr_config: SSRConfig):
        self.model = model
        self.model_config = model_config
        self.ssr_config = ssr_config

    def resolve_step(
        self,
        instance: SWEInstance,
        context: dict[str, Any],
        previous_steps: list[SocraticStep],
        step: SocraticStep,
        *,
        current_patch: str,
        m_resolves: int | None = None,
        include_patch: bool | None = None,
    ) -> tuple[list[ResolveAnswer], dict[str, Any]]:
        m = m_resolves if m_resolves is not None else self.ssr_config.m_resolves
        include = self.ssr_config.include_patch_in_resolve_context if include_patch is None else include_patch
        references = []
        artifacts: dict[str, Any] = {"resolve_prompts": [], "resolve_completions": []}
        for sample_idx in range(max(1, m)):
            messages = resolve_step_messages(
                instance,
                context,
                previous_steps,
                step,
                current_patch=current_patch if include else None,
            )
            messages = [
                dict(message)
                for message in messages
            ]
            messages[-1]["content"] += f"\nIndependent re-solve sample index: {sample_idx}\n"
            completion = self.model.complete(
                messages,
                temperature=self.model_config.temperature,
                max_tokens=self.model_config.max_tokens,
                response_format="json_object",
            )
            references.append(ResolveAnswer.from_json_text(completion))
            artifacts["resolve_prompts"].append(messages)
            artifacts["resolve_completions"].append(completion)
        artifacts["resolve_outputs"] = [ref.to_dict() for ref in references]
        return references, artifacts
