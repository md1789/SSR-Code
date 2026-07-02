from swe_ssr_agent.evaluation.metrics import compute_metrics, win_tie_loss


def test_metrics_resolve_rates_and_wins():
    results = [
        {"instance_id": "a", "method": "direct", "status": "TEST_FAILED", "patch_status": "APPLIED", "fail_to_pass_success": False, "pass_to_pass_success": True},
        {"instance_id": "a", "method": "ssr_lin", "status": "RESOLVED", "patch_status": "APPLIED", "fail_to_pass_success": True, "pass_to_pass_success": True, "ssr_metrics": {"refinement_triggered": True, "refinement_kept": True, "mean_step_confidence": 0.5, "min_step_confidence": 0.2, "weakest_step_category": "edit"}},
        {"instance_id": "b", "method": "direct", "status": "RESOLVED", "patch_status": "APPLIED", "fail_to_pass_success": True, "pass_to_pass_success": True},
        {"instance_id": "b", "method": "ssr_lin", "status": "RESOLVED", "patch_status": "APPLIED", "fail_to_pass_success": True, "pass_to_pass_success": True, "ssr_metrics": {"refinement_triggered": True, "refinement_kept": False, "mean_step_confidence": 0.7, "min_step_confidence": 0.4, "weakest_step_category": "risk"}},
    ]

    metrics = compute_metrics(results)

    assert metrics["resolve_rate_direct"] == 0.5
    assert metrics["resolve_rate_ssr_lin"] == 1.0
    assert metrics["absolute_delta_vs_direct_ssr_lin"] == 0.5
    assert win_tie_loss(results, baseline="direct", contender="ssr_lin")["wins"] == 1

