from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from ..config import ModelConfig, SSRConfig
from ..models import ModelClient
from ..prompts import confidence_messages
from .schemas import ConfidenceScore, ResolveAnswer, SocraticStep


class ConfidenceEstimator:
    def __init__(self, model: ModelClient, model_config: ModelConfig, ssr_config: SSRConfig):
        self.model = model
        self.model_config = model_config
        self.ssr_config = ssr_config

    def score(self, step: SocraticStep, references: list[ResolveAnswer]) -> tuple[ConfidenceScore, dict[str, Any]]:
        if self.ssr_config.confidence_mode == "llm":
            messages = confidence_messages(step, references)
            completion = self.model.complete(
                messages,
                temperature=0.0,
                max_tokens=min(self.model_config.max_tokens, 2048),
                response_format="json_object",
            )
            score = ConfidenceScore.from_json_text(completion)
            return score, {"confidence_prompt": messages, "confidence_completion": completion, "confidence": score.to_dict()}
        score = heuristic_confidence(step, references, threshold=self.ssr_config.confidence_threshold)
        return score, {"confidence": score.to_dict()}


def heuristic_confidence(step: SocraticStep, references: list[ResolveAnswer], *, threshold: float = 0.62) -> ConfidenceScore:
    original = _normalize(step.sub_answer)
    reference_answers = [_normalize(ref.sub_answer) for ref in references]
    agreement_count = sum(1 for answer in reference_answers if _token_similarity(original, answer) >= 0.62)
    disagreement_count = max(0, len(reference_answers) - agreement_count)
    mean_reference_confidence = sum(ref.confidence for ref in references) / len(references) if references else 0.0

    file_agreement = 0.0
    original_files = {file.lower() for file in step.files_referenced}
    if original_files:
        evidence_text = " ".join(ref.sub_answer for ref in references).lower()
        file_agreement = sum(1 for file in original_files if file.lower() in evidence_text) / len(original_files)

    symbol_agreement = 0.0
    original_symbols = {symbol.lower() for symbol in step.symbols_referenced}
    if original_symbols:
        evidence_text = " ".join(ref.sub_answer for ref in references).lower()
        symbol_agreement = sum(1 for symbol in original_symbols if symbol.lower() in evidence_text) / len(original_symbols)

    semantic = sum(_token_similarity(original, answer) for answer in reference_answers) / len(reference_answers) if references else 0.0
    confidence = 0.55 * semantic + 0.2 * (agreement_count / len(references) if references else 0.0) + 0.15 * mean_reference_confidence
    if original_files:
        confidence += 0.05 * file_agreement
    if original_symbols:
        confidence += 0.05 * symbol_agreement
    confidence = max(0.0, min(1.0, confidence))

    dominant = _dominant_answer(references)
    failure_modes = []
    for ref in references:
        failure_modes.extend(ref.likely_failure_modes)
    dominant_failure_modes = [item for item, _ in Counter(failure_modes).most_common(5)]
    return ConfidenceScore(
        step_id=step.step_id,
        confidence=confidence,
        agreement_count=agreement_count,
        disagreement_count=disagreement_count,
        mean_reference_confidence=mean_reference_confidence,
        dominant_reference_answer=dominant,
        dominant_failure_modes=dominant_failure_modes,
        should_refine=confidence < threshold,
        explanation=(
            f"Heuristic score from token similarity={semantic:.3f}, agreements={agreement_count}, "
            f"disagreements={disagreement_count}, mean_reference_confidence={mean_reference_confidence:.3f}."
        ),
    )


def select_weakest_step(scores: list[ConfidenceScore], *, random_index: int | None = None) -> ConfidenceScore:
    if not scores:
        raise ValueError("Cannot select weakest step from an empty score list")
    if random_index is not None:
        return scores[random_index % len(scores)]
    return min(scores, key=lambda score: (score.confidence, score.step_id))


def _dominant_answer(references: list[ResolveAnswer]) -> str:
    if not references:
        return ""
    normalized = Counter(_normalize(ref.sub_answer) for ref in references)
    winner, _ = normalized.most_common(1)[0]
    for ref in references:
        if _normalize(ref.sub_answer) == winner:
            return ref.sub_answer
    return references[0].sub_answer


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _token_similarity(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"[a-z0-9_./:+-]+", left.lower()))
    right_tokens = set(re.findall(r"[a-z0-9_./:+-]+", right.lower()))
    if not left_tokens and not right_tokens:
        return 1.0
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = len(left_tokens & right_tokens)
    precision = intersection / len(left_tokens)
    recall = intersection / len(right_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

