from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_method[result["method"]].append(result)

    metrics: dict[str, Any] = {"num_results": len(results), "methods": sorted(by_method)}
    for method, rows in sorted(by_method.items()):
        prefix = _sanitize(method)
        resolved = [row.get("status") == "RESOLVED" for row in rows]
        patch_status = [row.get("patch_status") for row in rows]
        metrics[f"resolve_rate_{prefix}"] = _rate(resolved)
        metrics[f"fail_to_pass_success_rate_{prefix}"] = _rate([row.get("fail_to_pass_success", False) for row in rows])
        metrics[f"pass_to_pass_preservation_rate_{prefix}"] = _rate([row.get("pass_to_pass_success", False) for row in rows])
        metrics[f"valid_patch_rate_{prefix}"] = _rate([status not in {"FAILED_PARSE", None} for status in patch_status])
        metrics[f"patch_apply_rate_{prefix}"] = _rate([status in {"APPLIED", "REPAIRED_AND_APPLIED"} for status in patch_status])
        metrics[f"mean_model_calls_{prefix}"] = _mean([row.get("model_calls", 0) for row in rows])
        metrics[f"mean_input_tokens_{prefix}"] = _mean([row.get("input_tokens", 0) for row in rows])
        metrics[f"mean_output_tokens_{prefix}"] = _mean([row.get("output_tokens", 0) for row in rows])
        metrics[f"mean_wall_clock_time_{prefix}"] = _mean([row.get("wall_clock_time", 0.0) for row in rows])
        metrics[f"mean_test_runtime_{prefix}"] = _mean([row.get("test_runtime", 0.0) for row in rows])
        metrics[f"mean_patch_size_lines_{prefix}"] = _mean([row.get("patch_size_lines", 0) for row in rows])
        metrics[f"mean_files_modified_count_{prefix}"] = _mean([row.get("files_modified_count", 0) for row in rows])
        metrics[f"mean_refinement_iterations_{prefix}"] = _mean([row.get("refinement_iterations", 0) for row in rows])
        metrics[f"mean_number_of_steps_{prefix}"] = _mean([row.get("number_of_steps", 0) for row in rows])
        metrics[f"mean_number_of_re_solves_{prefix}"] = _mean([row.get("number_of_re_solves", 0) for row in rows])
        metrics[f"regression_count_{prefix}"] = sum(row.get("regression_count", 0) or 0 for row in rows)

        ssr_rows = [row for row in rows if row.get("ssr_metrics")]
        if ssr_rows:
            metrics[f"mean_step_confidence_{prefix}"] = _mean(
                [row["ssr_metrics"].get("mean_step_confidence") for row in ssr_rows if row["ssr_metrics"].get("mean_step_confidence") is not None]
            )
            metrics[f"min_step_confidence_{prefix}"] = _mean(
                [row["ssr_metrics"].get("min_step_confidence") for row in ssr_rows if row["ssr_metrics"].get("min_step_confidence") is not None]
            )
            metrics[f"percentage_refinements_triggered_{prefix}"] = _rate(
                [row["ssr_metrics"].get("refinement_triggered", False) for row in ssr_rows]
            )
            metrics[f"percentage_refinements_kept_{prefix}"] = _rate(
                [row["ssr_metrics"].get("refinement_kept", False) for row in ssr_rows]
            )
            metrics[f"percentage_refinements_rejected_{prefix}"] = _rate(
                [not row["ssr_metrics"].get("refinement_kept", False) for row in ssr_rows]
            )
            categories = Counter(row["ssr_metrics"].get("weakest_step_category") for row in ssr_rows)
            categories.pop(None, None)
            metrics[f"weakest_step_category_distribution_{prefix}"] = dict(categories)
            metrics[f"number_of_re_solves_{prefix}"] = sum(row["ssr_metrics"].get("number_of_re_solves", 0) or 0 for row in ssr_rows)

    if "direct" in by_method:
        direct_rate = metrics.get("resolve_rate_direct", 0.0)
        for method in by_method:
            if method == "direct":
                continue
            prefix = _sanitize(method)
            rate = metrics.get(f"resolve_rate_{prefix}", 0.0)
            metrics[f"absolute_delta_vs_direct_{prefix}"] = rate - direct_rate
            metrics[f"relative_delta_vs_direct_{prefix}"] = _relative_delta(rate, direct_rate)
    if "self_refine" in by_method:
        sr_rate = metrics.get("resolve_rate_self_refine", 0.0)
        for method in by_method:
            if method == "self_refine":
                continue
            prefix = _sanitize(method)
            rate = metrics.get(f"resolve_rate_{prefix}", 0.0)
            metrics[f"absolute_delta_vs_self_refine_{prefix}"] = rate - sr_rate
            metrics[f"relative_delta_vs_self_refine_{prefix}"] = _relative_delta(rate, sr_rate)

    metrics["win_tie_loss_vs_direct"] = {
        method: win_tie_loss(results, baseline="direct", contender=method)
        for method in by_method
        if method != "direct"
    }
    metrics["win_tie_loss_vs_self_refine"] = {
        method: win_tie_loss(results, baseline="self_refine", contender=method)
        for method in by_method
        if method != "self_refine"
    }
    metrics["error_catching"] = error_catching_metrics(results)
    return metrics


def comparison_rows(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        rows.append(
            {
                "instance_id": result.get("instance_id"),
                "repo": result.get("repo"),
                "method": result.get("method"),
                "status": result.get("status"),
                "resolved": result.get("status") == "RESOLVED",
                "patch_status": result.get("patch_status"),
                "fail_to_pass_success": result.get("fail_to_pass_success"),
                "pass_to_pass_success": result.get("pass_to_pass_success"),
                "model_calls": result.get("model_calls"),
                "input_tokens": result.get("input_tokens"),
                "output_tokens": result.get("output_tokens"),
                "test_runtime": result.get("test_runtime"),
                "patch_size_lines": result.get("patch_size_lines"),
                "files_modified_count": result.get("files_modified_count"),
                "regression_count": result.get("regression_count"),
            }
        )
    return rows


def win_tie_loss(results: list[dict[str, Any]], *, baseline: str, contender: str) -> dict[str, int]:
    by_pair = {(row.get("instance_id"), row.get("method")): row.get("status") == "RESOLVED" for row in results}
    instance_ids = sorted({row.get("instance_id") for row in results})
    wins = losses = ties_resolved = ties_failed = 0
    for instance_id in instance_ids:
        if (instance_id, baseline) not in by_pair or (instance_id, contender) not in by_pair:
            continue
        base = by_pair[(instance_id, baseline)]
        cont = by_pair[(instance_id, contender)]
        if cont and not base:
            wins += 1
        elif base and not cont:
            losses += 1
        elif cont and base:
            ties_resolved += 1
        else:
            ties_failed += 1
    return {"wins": wins, "losses": losses, "ties_resolved": ties_resolved, "ties_failed": ties_failed}


def error_catching_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    ssr_rows = [row for row in results if str(row.get("method", "")).startswith("ssr")]
    caught = 0
    regressions = 0
    for row in ssr_rows:
        candidates = row.get("candidate_results", {})
        original = candidates.get("original", {})
        refined = candidates.get("refined", {})
        if original.get("status") != "RESOLVED" and refined.get("status") == "RESOLVED":
            caught += 1
        if original.get("status") == "RESOLVED" and refined.get("status") != "RESOLVED":
            regressions += 1
    return {
        "number_of_baseline_failures_caught_by_SSR": caught,
        "number_of_SSR_regressions": regressions,
        "pre_test_error_detection_rate": _rate([row.get("ssr_metrics", {}).get("refinement_triggered", False) for row in ssr_rows]),
        "patch_apply_failure_reduction": None,
        "test_failure_reduction": None,
        "localization_disagreement_rate": None,
        "edit_disagreement_rate": None,
        "risk_detection_rate": None,
    }


def _rate(values: list[bool]) -> float:
    if not values:
        return 0.0
    return sum(1 for value in values if value) / len(values)


def _mean(values: list[float | int | None]) -> float | None:
    filtered = [float(value) for value in values if value is not None]
    if not filtered:
        return None
    return sum(filtered) / len(filtered)


def _relative_delta(rate: float, baseline_rate: float) -> float | None:
    if baseline_rate == 0:
        return None
    return (rate - baseline_rate) / baseline_rate


def _sanitize(method: str) -> str:
    return method.replace("-", "_")
