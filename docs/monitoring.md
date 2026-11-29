# Data drift: analysis behind the monitoring setup

Reproduce with `python scripts/drift_analysis.py` (reads `processed/zone_hourly/`
from S3) or `--processed-dir <local copy>`. Numbers below are from
2026-11-29, on the processed data in S3. A local copy of the Glue output gives
identical numbers.

## Method: the same distance Model Monitor uses

Model Monitor's data-quality analyzer (built on Deequ) checks each numerical
feature for **baseline drift**. It compares the cumulative distribution of the
feature in the current traffic with the one in the baseline and takes the
largest gap between the two curves. That's the L∞ distance, also known as the
two-sample Kolmogorov–Smirnov statistic.

- **linf_simple** = max over x of |CDF_baseline(x) − CDF_current(x)|
- **linf_robust** = max(0, linf_simple − 1.8·√((n + m)/(n·m))), where n is the
  baseline row count and m the current row count. The subtracted term is a
  sampling allowance (Deequ's default c(α) = 1.8, α ≈ 0.003), so a small
  sample isn't flagged just because it's noisy.
- A violation is raised when the distance reaches **0.1** (default
  `comparison_threshold`).

`setup_monitoring.py` writes these settings (robust, 0.1) explicitly into the
baseline's `constraints.json`. Model Monitor builds the distributions from
KLL sketches, so its distances can differ slightly from the exact ones below.

All 7 features are numeric. Baseline: the pipeline's August **training +
validation** rows, 143,780 rows. No data was altered.

## Results

| Column | Feature | Aug vs Sep (L∞) | Aug vs Jan (L∞) | Jan robust, all rows | Jan robust, 1,000 rows | Jan robust, 2,000 rows |
|---|---|---|---|---|---|---|
| _c0 | hour_of_day | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 |
| _c1 | day_of_week | 0.040 | 0.043 | 0.037 | 0.000 | 0.003 |
| _c2 | is_weekend | 0.039 | 0.002 | 0.000 | 0.000 | 0.000 |
| _c3 | PULocationID | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| _c4 | lag_24h | 0.025 | **0.125** | **0.118** | 0.068 | 0.085 |
| _c5 | lag_168h | 0.028 | **0.125** | **0.119** | 0.068 | 0.085 |
| _c6 | rolling_mean_7d | 0.066 | **0.237** | **0.230** | **0.179** | **0.196** |

- **September** (187,200 rows): no feature reaches 0.1. The largest is 0.066,
  on `rolling_mean_7d`.
- **January** (143,780 rows): the three demand features drift. `rolling_mean_7d`
  is at more than twice the threshold. The calendar and zone features don't
  drift, as expected: every month has every zone and every hour.

**The default threshold flags January; no change is proposed.**

### Why January drifts

The lag features describe recent demand per zone and hour, and winter demand
is spread differently from late summer's:

| | Aug | Sep | Jan |
|---|---|---|---|
| zone-hours with 0 trips 24 h earlier (`lag_24h` = 0) | 50.2% | 47.7% | 37.7% |
| median `rolling_mean_7d` (trips/hour) | 0.62 | 0.84 | 1.55 |
| 90th percentile `lag_24h` | 52 | 62 | 53 |

In January far fewer zone-hours are empty, and the typical zone's recent level
is about 2.5 times August's. Demand reaches more of the city in winter. The
busiest zones look similar (90th percentile), but the quiet half of the
distribution has shifted, and that's exactly where a CDF distance looks.

## What a monitoring run will see

A monitoring run compares the **captured requests in its window** with the
baseline, so m is the number of requests, not the month. With the robust
allowance, small samples need a larger shift to count. This was simulated by
drawing random rows (30 draws each):

| Requests in the window | September traffic | January traffic |
|---|---|---|
| 500 | 0% of runs flag anything (max 0.062) | 100% flag `rolling_mean_7d` (≈0.22) |
| 1,000 | 0% (max 0.042) | 100% flag `rolling_mean_7d` |
| 2,000 | 0% (max 0.042) | 100% flag `rolling_mean_7d`; lag features in 10–20% |

The lag features alone would need about 5,000+ January requests in one window
to cross 0.1.

**Mixed windows.** Capture files are bucketed by hour, and a one-time run
analyses the last hour(s). If normal and drift traffic land in the same window,
the drift run sees a mixture:

| Same window | `rolling_mean_7d` robust distance | Runs flagged |
|---|---|---|
| 1,000 Sep + 1,000 Jan | 0.096–0.130 | 95% |
| 1,000 Sep + 2,000 Jan | 0.128–0.157 | 100% |

Hence the demo defaults: 1,000 normal requests, 2,000 drift requests, and drift
traffic preferably in a later clock hour.
