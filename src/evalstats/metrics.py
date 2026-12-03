"""Metrics for evaluating stochastic agents.

Inputs are per-task lists of boolean outcomes, one per independent attempt:
    results = {"task-a": [True, False, True], "task-b": [False, False, False]}
"""

from __future__ import annotations

import math
import random
from math import comb
from typing import Mapping, Sequence

Results = Mapping[str, Sequence[bool]]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021): P(at least one of k samples drawn from n is correct)."""
    if not (0 <= c <= n) or k < 1 or k > n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n (got n={n}, c={c}, k={k})")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k: P(all k samples drawn from n are correct). Measures reliability, not best-of-k."""
    if not (0 <= c <= n) or k < 1 or k > n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n (got n={n}, c={c}, k={k})")
    return comb(c, k) / comb(n, k)


def per_task_rates(results: Results) -> dict[str, float]:
    return {t: sum(map(bool, r)) / len(r) for t, r in results.items() if len(r)}


def _mean_over_tasks(results: Results, k: int, fn) -> float:
    vals = [fn(len(r), sum(map(bool, r)), k) for r in results.values() if len(r) >= k]
    if not vals:
        raise ValueError(f"no task has at least k={k} attempts")
    return sum(vals) / len(vals)


def mean_pass_at_k(results: Results, k: int) -> float:
    return _mean_over_tasks(results, k, pass_at_k)


def mean_pass_hat_k(results: Results, k: int) -> float:
    return _mean_over_tasks(results, k, pass_hat_k)


def bootstrap_ci(values: Sequence[float], alpha: float = 0.05, n_boot: int = 2000,
                 seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap CI for the mean. Returns (mean, low, high). Resamples tasks."""
    if not values:
        raise ValueError("values is empty")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if any(not math.isfinite(float(value)) for value in values):
        raise ValueError("values must all be finite numbers")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(values) / n, lo, hi


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 5000,
                     seed: int = 0) -> dict[str, float]:
    """Paired bootstrap over tasks for model A vs model B (per-task scores in the same order).

    Returns the mean difference (A-B), a 95% CI, and a two-sided p-value for H0: no difference.
    """
    if len(a) != len(b) or not a:
        raise ValueError("a and b must be the same non-zero length")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if any(not math.isfinite(float(x)) for x in list(a) + list(b)):
        raise ValueError("scores must all be finite numbers")
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(sum(d[rng.randrange(n)] for _ in range(n)) / n)
    boots.sort()
    le0 = sum(1 for x in boots if x <= 0) / n_boot
    ge0 = sum(1 for x in boots if x >= 0) / n_boot
    p = min(1.0, 2 * min(le0, ge0))
    return {"diff": sum(d) / n, "ci_low": boots[int(0.025 * n_boot)],
            "ci_high": boots[min(n_boot - 1, int(0.975 * n_boot))], "p_value": p}


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> dict[str, float]:
    """Exact McNemar test on paired pass/fail outcomes (one outcome per task per model)."""
    if len(a_correct) != len(b_correct):
        raise ValueError("outcomes must be paired")
    only_a = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    only_b = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p_value": 1.0}
    tail = sum(comb(n, i) for i in range(0, min(only_a, only_b) + 1)) / 2 ** n
    return {"only_a": only_a, "only_b": only_b, "p_value": min(1.0, 2 * tail)}


def difficulty_bands(results: Results, easy: float = 0.8, hard: float = 0.2) -> dict[str, list[str]]:
    """Bucket tasks by observed solve rate: 'solved' (>=easy), 'unsolved' (<=hard), 'frontier' (between).

    For a benchmark meant to separate strong from weak models, tasks in 'frontier' carry the signal;
    'solved' tasks are saturated and 'unsolved' tasks may be broken, so inspect those by hand.
    """
    bands: dict[str, list[str]] = {"solved": [], "frontier": [], "unsolved": []}
    for t, rate in per_task_rates(results).items():
        key = "solved" if rate >= easy else "unsolved" if rate <= hard else "frontier"
        bands[key].append(t)
    return {k: sorted(v) for k, v in bands.items()}


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a single pass rate."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    if not math.isfinite(float(z)) or z <= 0:
        raise ValueError("z must be a positive finite number")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
