"""How sure a benchmark number is: bootstrap confidence intervals.

Benchmarks here are small (30 to 300 documents), so "97.4%" alone hides how much it would move
on other documents. Every report gets a 95% interval, resampled by document: the fields of one
document are read together and fail together, so resampling fields one by one would make the
interval look narrower than it is.
"""

from __future__ import annotations

import random

ROUNDS = 2000


def _quantiles(values: list[float], level: float) -> dict:
    values = sorted(values)
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return {"low": round(lo, 4), "high": round(hi, 4)}  # a dict: MLflow logs both ends


def ratio_ci(right: list[int], total: list[int], level: float = 0.95, rounds: int = ROUNDS,
             seed: int = 0) -> dict | None:  # fmt: skip
    """Interval of sum(right) / sum(total), one (right, total) pair per document."""
    n = len(right)
    if n < 2 or sum(total) == 0:
        return None
    rng = random.Random(seed)
    out = []
    for _ in range(rounds):
        pick = [rng.randrange(n) for _ in range(n)]
        t = sum(total[i] for i in pick)
        out.append(sum(right[i] for i in pick) / t if t else 0.0)
    return _quantiles(out, level)


def share_ci(hits: list[bool], level: float = 0.95, rounds: int = ROUNDS, seed: int = 0):
    """Interval of the share of True values (documents fully right, errors flagged...)."""
    return ratio_ci([int(h) for h in hits], [1] * len(hits), level, rounds, seed)


def paired_difference(a: list[float], b: list[float], level: float = 0.95,
                      rounds: int = ROUNDS, seed: int = 0) -> dict | None:  # fmt: skip
    """b minus a on the same documents (one score per document each), with its interval.

    "real" is true when the interval does not contain 0: on these documents, the difference
    is unlikely to be luck.
    """
    if len(a) != len(b) or len(a) < 2:
        return None
    n = len(a)
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means = []
    for _ in range(rounds):
        pick = [rng.randrange(n) for _ in range(n)]
        means.append(sum(diffs[i] for i in pick) / n)
    ci = _quantiles(means, level)
    real = ci["low"] > 0 or ci["high"] < 0
    return {"difference": round(sum(diffs) / n, 4), "ci95": ci, "real": real}


def fmt(value: float | None, ci: dict | None) -> str:
    """97.4% (95% CI 96.2-98.4)"""
    if value is None:
        return "-"
    if not ci:
        return f"{value:.1%}"
    return f"{value:.1%} (95% CI {ci['low']:.1%}-{ci['high']:.1%})"
