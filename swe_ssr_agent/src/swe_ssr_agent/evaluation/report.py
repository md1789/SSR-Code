from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .metrics import comparison_rows, compute_metrics
from .plots import generate_plots
from .statistics import bootstrap_delta_ci, mcnemar_test


def load_results(path: str | Path) -> list[dict[str, Any]]:
    results = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                results.append(json.loads(line))
    return results


def generate_report(results: list[dict[str, Any]], run_dir: str | Path, *, seed: int = 0) -> dict[str, Any]:
    output = Path(run_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(results)

    methods = metrics.get("methods", [])
    stats = {}
    for baseline in ["direct", "self_refine"]:
        for method in methods:
            if method == baseline:
                continue
            stats[f"{method}_vs_{baseline}"] = {
                "bootstrap_delta_ci": bootstrap_delta_ci(results, baseline=baseline, contender=method, seed=seed),
                "mcnemar": mcnemar_test(results, baseline=baseline, contender=method),
            }
    metrics["paired_statistics"] = stats

    (output / "summary_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    rows = comparison_rows(results)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["instance_id", "method", "status"])
        writer.writeheader()
        writer.writerows(rows)
    plot_paths = generate_plots(results, metrics, output)
    _write_summary_md(output / "summary.md", metrics, plot_paths)
    return metrics


def _write_summary_md(path: Path, metrics: dict[str, Any], plot_paths: list[str]) -> None:
    lines = [
        "# SWE SSR Agent Summary",
        "",
        "## Methods",
        "",
        ", ".join(metrics.get("methods", [])) or "No methods recorded.",
        "",
        "## Primary Resolve Rates",
        "",
    ]
    for method in metrics.get("methods", []):
        lines.append(f"- `{method}`: {metrics.get(f'resolve_rate_{method}', 0.0):.3f}")
    lines.extend(
        [
            "",
            "## Paired Evaluation",
            "",
            "Do not claim SSR improves SWE-bench performance unless paired per-instance comparisons and statistical intervals support that claim.",
            "",
            "## Limitations",
            "",
            "- Mock smoke tests validate plumbing, not real SWE-bench repair ability.",
            "- Docker execution uses a generic Python image unless a project-specific SWE-bench harness is configured.",
            "- LLM confidence is an estimate and must be interpreted with patch/test outcomes.",
            "- Oracle test feedback ablations are non-comparable unless all methods receive the same feedback.",
        ]
    )
    if plot_paths:
        lines.extend(["", "## Plots", ""])
        for plot in plot_paths:
            lines.append(f"- `{Path(plot).name}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

