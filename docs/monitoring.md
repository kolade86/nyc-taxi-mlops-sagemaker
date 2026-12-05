# Data drift monitoring

## Why we built our own instead of using Model Monitor

Stage 6 first set up SageMaker Model Monitor. In the sandbox the baselining job
ran (143,780 rows), but creating the monitoring job definition failed:

```
CreateDataQualityJobDefinition: This operation is in maintenance mode and is
not available to new customers.
```

AWS closed Model Monitor to new customers on 30 July 2026, and every fresh
sandbox account counts as a new customer. So we followed AWS's recommended
replacement, managed services plus our own drift logic:

```
EventBridge Scheduler (hourly, 5 min past)
  -> Lambda src/monitoring/drift_lambda.py
       which version is deployed?        endpoint -> config -> model <endpoint>-vN
       its baseline                      s3://<artifacts>/monitoring/baseline/vN/baseline.json
       the last hour of captured requests s3://<artifacts>/datacapture/<endpoint>/AllTraffic/YYYY/MM/DD/HH/
       per feature: drift distance       src/monitoring/drift.py (same code as drift_analysis.py)
  -> CloudWatch metrics  <project>/drift: FeatureDrift (per feature), MaxFeatureDrift, RowsAnalysed
  -> JSON report         s3://<artifacts>/monitoring/reports/YYYY/MM/DD/<time>-<ok|drift|skipped>.json
CloudWatch alarm: MaxFeatureDrift >= 0.1 -> <project>-dev-alerts (email)

Endpoint reaches InService (EventBridge "SageMaker Endpoint State Change")
  -> Lambda src/monitoring/baseline_lambda.py
       which version is served?          endpoint -> config -> model <endpoint>-vN
                                         -> model package (version N of our group) -> pipeline run
       baseline exists?                  yes: nothing to do
       no: build it from that run's      s3://<artifacts>/pipeline/<name>/<execution>/features/{train,validation}/
  -> s3://<artifacts>/monitoring/baseline/vN/baseline.json
CloudWatch alarm: baseline Lambda errors -> <project>-dev-alerts (email)
```

The check keeps Model Monitor's method (below), so the analysis in this
document applies unchanged.
- **Baseline:** built automatically from the deployed version's own training
  rows when the endpoint reaches InService (`src/monitoring/baseline.py`,
  shared with the manual fallback `scripts/setup_drift_baseline.py`).
- **On demand:** `scripts/run_drift_check.py` runs the check for any window.

**Why pure Python and no numpy layer:** the distance only needs sorting and
one pass over two sorted lists. Each baseline feature is stored as its exact
CDF (distinct values and cumulative counts: about 18,600 points, 0.5 MB for
all 7 features), and checking a window takes well under a second. The
AWS-managed "AWS SDK for pandas" layer would also work, but it adds about 45 MB
and its own numpy/pandas versions for no gain. Pure Python keeps the Lambdas a few
small files, and lets the same `drift.py` run unchanged in the Lambda, in
`drift_analysis.py` and in the tests.

**Minimum rows (500):** a window with fewer captured rows is skipped. Only
`RowsAnalysed` is published, so the alarm stays quiet.
- Below about 325 rows, the sampling allowance (1.8·√(1/m)) alone exceeds the
  0.1 threshold, so nothing could be flagged anyway.
- At 500 rows, January-level drift was flagged in 100% of simulated runs and
  September in none (table below).

**Metric timestamps.** All drift metrics are stamped with the time the check
**runs** (UTC). The window it analysed is in the JSON report (`window`,
`checked_at`), in the report's file name, and in the log line. The alarm uses
5-minute periods and 1 evaluation period, so a point stamped with an earlier
window time would never be evaluated. Stamping with the check time means a
manual check of an older window alarms within a minute or two, just like an
hourly one. A unit test guards this.

Reading the times when checking an alarm:
- **The time in the alarm's state reason** (e.g. "… (29/11/26 18:32:00) was
  greater than or equal to the threshold") is the **start of the 5-minute
  evaluation period** that contains the datapoint, not the datapoint's own
  timestamp.
- **The CLI and console** may show alarm history in local time, so
  `13:37:57` there can be `18:37:57` UTC.

For example, in the first AWS demo the January check ran at 18:36:26 UTC
(datapoint 0.19 stamped 18:36). The alarm reason named the period starting
18:32:00, the alarm went OK → ALARM at 18:37:57 UTC, and the SNS action ran at
the same moment.

Reproduce the analysis with `python scripts/drift_analysis.py` (reads
`processed/zone_hourly/` from S3) or `--processed-dir <local copy>`. Numbers
below are from 2026-11-29, on the processed data in S3. A local copy of the Glue
output gives identical numbers.

## Method: the same distance Model Monitor used

Model Monitor's data-quality analyzer (built on Deequ) checks each numerical
feature for **baseline drift**. It compares the cumulative distribution of the
feature in the current traffic with the one in the baseline and takes the
largest gap between the two curves. That's the L∞ distance, also known as the
two-sample Kolmogorov–Smirnov statistic. `src/monitoring/drift.py` implements
exactly this.

- **linf_simple** = max over x of |CDF_baseline(x) − CDF_current(x)|
- **linf_robust** = max(0, linf_simple − 1.8·√((n + m)/(n·m))), where n is the
  baseline row count and m the current row count. The subtracted term is a
  sampling allowance (Deequ's default c(α) = 1.8, α ≈ 0.003), so a small
  sample isn't flagged just because it's noisy.
- A violation is raised when the distance reaches **0.1** (default
  `comparison_threshold`).

Our check computes the distances exactly. Model Monitor approximated the
distributions with KLL sketches, so its numbers could differ slightly.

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

## What a drift check will see

A drift check compares the **captured requests in its window** with the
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

**Mixed windows.** The check analyses a time window, by default the last hour.
If normal and drift traffic land in the same window, the check sees a mixture.
`run_drift_check.py --start/--end` can pick exact windows to avoid it.

| Same window | `rolling_mean_7d` robust distance | Runs flagged |
|---|---|---|
| 1,000 Sep + 1,000 Jan | 0.096–0.130 | 95% |
| 1,000 Sep + 2,000 Jan | 0.128–0.157 | 100% |

Hence the demo defaults: 1,000 normal requests, 2,000 drift requests, and a
drift check over each batch's own window.

## The drift Lambda on real data

The actual Lambda handler (`drift_lambda.handler`), run locally against fake S3
holding the real August baseline (0.48 MB) and capture files built from real
rows: 1,000 September requests in one hour, then 2,000 January requests in the
next. Each check took under 0.1 s.

| Feature | September hour | January hour |
|---|---|---|
| hour_of_day, PULocationID | 0.000 | 0.000 |
| day_of_week, is_weekend | ≤ 0.005 | ≤ 0.001 |
| lag_24h | 0.000 | 0.081 |
| lag_168h | 0.003 | 0.086 |
| rolling_mean_7d | 0.046 | **0.201 DRIFT** |
| Result | ok | drift → alarm |

The means tell a different, misleading story. September's lag means are
further from August's (21 vs 16) than January's are (19 vs 16), yet September
doesn't drift and January does. The check compares the *shape* of each
distribution, mainly how many zone-hours are quiet or empty, which is what
changes in winter.
