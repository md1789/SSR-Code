from __future__ import annotations

import random
from typing import Any


def bootstrap_delta_ci(
    results: list[dict[str, Any]],
    *,
    baseline: str,
    contender: str,
    iterations: int = 1000,
    seed: int = 0,
) -> dict[str, float] | None:
    by_instance: dict[str, dict[str, bool]] = {}
    for row in results:
        by_instance.setdefault(row["instance_id"], {})[row["method"]] = row.get("status") == "RESOLVED"
    pairs = [(vals[baseline], vals[contender]) for vals in by_instance.values() if baseline in vals and contender in vals]
    if not pairs:
        return None
    rng = random.Random(seed)
    deltas = []
    for _ in range(iterations):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        base_rate = sum(base for base, _ in sample) / len(sample)
        cont_rate = sum(cont for _, cont in sample) / len(sample)
        deltas.append(cont_rate - base_rate)
    deltas.sort()
    return {"low": deltas[int(0.025 * iterations)], "high": deltas[int(0.975 * iterations)], "mean": sum(deltas) / len(deltas)}


def mcnemar_test(results: list[dict[str, Any]], *, baseline: str, contender: str) -> dict[str, float] | None:
    by_instance: dict[str, dict[str, bool]] = {}
    for row in results:
        by_instance.setdefault(row["instance_id"], {})[row["method"]] = row.get("status") == "RESOLVED"
    pairs = [vals for vals in by_instance.values() if baseline in vals and contender in vals]
    b = sum(1 for vals in pairs if vals[baseline] and not vals[contender])
    c = sum(1 for vals in pairs if vals[contender] and not vals[baseline])
    if b + c == 0:
        return {"b": b, "c": c, "pvalue": 1.0}
    try:
        from statsmodels.stats.contingency_tables import mcnemar
    except ImportError:
        statistic = (abs(b - c) - 1) ** 2 / (b + c)
        return {"b": b, "c": c, "chi_square_continuity": statistic, "pvalue": None}
    table = [[0, b], [c, 0]]
    result = mcnemar(table, exact=True)
    return {"b": b, "c": c, "statistic": float(result.statistic), "pvalue": float(result.pvalue)}

