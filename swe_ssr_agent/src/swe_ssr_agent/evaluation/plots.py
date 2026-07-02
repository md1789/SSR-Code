from __future__ import annotations

from pathlib import Path
from typing import Any


def generate_plots(results: list[dict[str, Any]], metrics: dict[str, Any], output_dir: str | Path) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    output = Path(output_dir)
    paths: list[str] = []

    methods = metrics.get("methods", [])
    rates = [metrics.get(f"resolve_rate_{method}", 0.0) for method in methods]
    plt.figure(figsize=(8, 4))
    plt.bar(methods, rates)
    plt.ylabel("Resolve rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    path = output / "resolve_rate_bar.png"
    plt.savefig(path)
    plt.close()
    paths.append(str(path))

    calls = []
    for method in methods:
        calls.append(metrics.get(f"mean_model_calls_{method}", 0.0) or 0.0)
    plt.figure(figsize=(8, 4))
    plt.scatter(calls, rates)
    for method, x, y in zip(methods, calls, rates):
        plt.annotate(method, (x, y))
    plt.xlabel("Mean model calls")
    plt.ylabel("Resolve rate")
    plt.tight_layout()
    path = output / "cost_vs_resolve_rate.png"
    plt.savefig(path)
    plt.close()
    paths.append(str(path))

    categories: dict[str, int] = {}
    for key, value in metrics.items():
        if key.startswith("weakest_step_category_distribution_") and isinstance(value, dict):
            for category, count in value.items():
                categories[category] = categories.get(category, 0) + count
    if categories:
        plt.figure(figsize=(8, 4))
        plt.bar(list(categories), list(categories.values()))
        plt.ylabel("Count")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        path = output / "weakest_step_category_histogram.png"
        plt.savefig(path)
        plt.close()
        paths.append(str(path))

    return paths

