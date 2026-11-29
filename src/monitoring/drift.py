"""Feature drift distance, shared by drift_analysis.py, the baseline builder
and the drift Lambda (pure Python, standard library only).

The distance is the one SageMaker Model Monitor's data-quality check used
(Deequ), so the numbers in docs/monitoring.md still apply:

    linf   = max over x of |CDF_baseline(x) - CDF_current(x)|
             (the two-sample Kolmogorov-Smirnov statistic)
    robust = max(0, linf - 1.8 * sqrt((n + m) / (n * m)))
             (minus a sampling allowance; 1.8 is Deequ's default c(alpha),
             alpha ~ 0.003, so small samples aren't flagged for noise)

    drift if robust >= 0.1

A distribution is kept as its exact CDF: the sorted distinct values and the
cumulative count up to each. That is compact (the August baseline is about
18,600 points for all 7 features) and gives exactly the same distance as
comparing the raw values.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

THRESHOLD = 0.1
C_ALPHA = 1.8


@dataclass(frozen=True)
class Cdf:
    values: tuple[float, ...]       # sorted distinct values
    cumulative: tuple[int, ...]     # number of observations <= values[i]

    @property
    def n(self) -> int:
        return self.cumulative[-1] if self.cumulative else 0

    @classmethod
    def of(cls, observations: Iterable[float]) -> "Cdf":
        counts = sorted(Counter(float(x) for x in observations).items())
        values, cumulative, running = [], [], 0
        for value, count in counts:
            running += count
            values.append(value)
            cumulative.append(running)
        return cls(tuple(values), tuple(cumulative))

    def mean(self) -> float:
        total, previous = 0.0, 0
        for value, cum in zip(self.values, self.cumulative):
            total += value * (cum - previous)
            previous = cum
        return total / self.n if self.n else float("nan")

    def to_json(self) -> dict:
        return {"values": list(self.values), "cumulative": list(self.cumulative)}

    @classmethod
    def from_json(cls, data: dict) -> "Cdf":
        return cls(tuple(float(v) for v in data["values"]), tuple(int(c) for c in data["cumulative"]))


def linf(a: Cdf, b: Cdf) -> float:
    """Largest gap between the two CDFs, checked at every value either has.

    Walks both sorted value lists once (a merge); at each value, each CDF is
    the share of its observations <= that value.
    """
    if not a.n or not b.n:
        return float("nan")
    i = j = 0
    fa = fb = 0.0
    gap = 0.0
    while i < len(a.values) or j < len(b.values):
        x = min(
            a.values[i] if i < len(a.values) else math.inf,
            b.values[j] if j < len(b.values) else math.inf,
        )
        while i < len(a.values) and a.values[i] <= x:
            fa = a.cumulative[i] / a.n
            i += 1
        while j < len(b.values) and b.values[j] <= x:
            fb = b.cumulative[j] / b.n
            j += 1
        gap = max(gap, abs(fa - fb))
    return gap


def robust(distance: float, n: int, m: int) -> float:
    """linf minus the sampling allowance, floored at 0."""
    if not n or not m or math.isnan(distance):
        return float("nan")
    return max(0.0, distance - C_ALPHA * math.sqrt((n + m) / (n * m)))


def compare(baseline: dict[str, Cdf], current: dict[str, Sequence[float]], features: Sequence[str],
            threshold: float = THRESHOLD) -> list[dict]:
    """Per feature: linf, robust distance, violation, means. Order = features."""
    rows = []
    for column, feature in enumerate(features):
        base, cur = baseline[feature], Cdf.of(current[feature])
        d = linf(base, cur)
        r = robust(d, base.n, cur.n)
        rows.append({
            "column": f"_c{column}",
            "feature": feature,
            "linf": d,
            "robust": r,
            "threshold": threshold,
            "violation": bool(r >= threshold),
            "mean_current": cur.mean(),
            "mean_baseline": base.mean(),
        })
    return rows
