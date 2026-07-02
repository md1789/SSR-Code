from __future__ import annotations

from ..config import RunConfig
from ..cli import run_experiment


def run_ablations(config: RunConfig) -> list[dict]:
    methods = config.methods or [
        "direct",
        "self_refine",
        "ssr_lin",
        "ssr_ada",
        "ssr_plan",
        "ssr_no_confidence_selection",
        "ssr_no_multi_resolve",
        "ssr_refine_all_low_confidence",
        "ssr_no_plan_refinement",
        "ssr_patch_context_off",
        "ssr_oracle_test_feedback",
    ]
    return run_experiment(config, methods=methods)

