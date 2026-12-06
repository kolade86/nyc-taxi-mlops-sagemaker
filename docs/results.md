# Results in detail

The [README](../README.md) summarises these; every row links to the raw evidence in
[results/](results/).

**The model.** Tested on September 2026: 187,200 zone-hours (260 zones ×
720 hours), trained on August.

| Metric | Model (XGBoost, `count:poisson`) | Baseline: same hour last week | Model vs baseline |
|---|---|---|---|
| MAE (trips per zone-hour) | **4.65** | 5.14 | 9.5% lower |
| RMSE | **15.07** | 16.41 | 8.2% lower |
| WAPE | **23.4%** | 25.9% | 9.5% lower |

**Same result everywhere.** The three AWS runs, in three different sandbox
accounts, produced identical metrics (MAE 4.6486, RMSE 15.0705, WAPE 0.2344),
matching the laptop run:

| Run | Where | Started by | Result |
|---|---|---|---|
| Laptop | `sagemaker-xgboost:3.2-0` container, locally ([#4](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/pull/4)) | me | MAE 4.65 |
| [Run 1](results/2026-11-28-run1/evaluation.json), 28 Nov | sandbox account 1 | `run_pipeline.py` from the laptop | registered v1 |
| [Run 2](results/2026-11-29-run2/evaluation.json), 29 Nov | sandbox account 2 | `run_pipeline.py`, MLflow-tracked | registered v1 |
| [Run 3](results/2026-11-29-run3/evaluation.json), 29 Nov | sandbox account 3 | GitHub Actions ([Run Pipeline #3](https://github.com/kolade86/nyc-taxi-mlops-sagemaker/actions/runs/46307692782), manual dispatch) | registered v1 |

**Timing and drift:**

| | |
|---|---|
| Pipeline run (features → train → evaluate → gate → register) | about 10 min, measured twice: 10 min 9 s (run 2), 10 min 21 s (run 3) |
| Drift: 1,000 September requests | largest distance 0.046: no drift ([report](results/2026-11-29-run2/drift-september.txt)) |
| Drift: 1,790 January requests | `rolling_mean_7d` 0.190 ≥ 0.1: **drift** ([report](results/2026-11-29-run2/drift-january.txt)) |
| Alarm | OK → ALARM about 90 s after the check, email sent through SNS ([details](monitoring.md)) |

**Added and proven live on 5 Dec 2026** (two sandbox accounts):

| Improvement | What happened | Evidence |
|---|---|---|
| Drift baseline follows the deployment | Approving v2 updated the endpoint; its InService event built v2's baseline (143,780 rows, 0.48 MB) in 4 s, with no manual step. A duplicate event a second later was skipped | [Lambda log](results/2026-12-05-auto-baseline/part-b-lambda-log.txt) |
| Model quality against actual trips | 2,000 September requests: MAE 4.530 vs 4.649 at evaluation (0.975×). 2,000 January requests: MAE 4.606 (0.991×) while `rolling_mean_7d` drifted (0.201) and the drift alarm fired; the quality alarm stayed OK, because drift isn't always degradation | [quality](results/2026-12-05-model-quality/4-january-quality.txt), [drift](results/2026-12-05-model-quality/4-january-drift.txt), [alarms](results/2026-12-05-model-quality/5-alarms.txt) |
| Champion-challenger gate | `MaxDepth=1`: rejected by the baseline gate (MAE 4.9579, 3.48% better than the baseline, 5% needed). `MaxDepth=3`: rejected by the champion gate (4.7758 vs champion v2's 4.6486, 2.74% worse). Normal retrain: a tie at 4.6486, registered as v3 with `champion_gate=tie` | [pipeline steps](results/2026-12-05-champion-challenger/1-all-three-runs.txt), [v3 metadata](results/2026-12-05-champion-challenger/2-v3-metadata.json) |
| Continuous training | Fresh account, no models. Uploading July, August and January started three flows by themselves; the run testing on August was rejected by the baseline gate (MAE 3.7732, 0.63% better). Releasing September started its flow, which trained on August and registered v1 for approval: MAE 4.6486, "champion gate not applied" (no champion yet). Uploading September again started nothing | [flows](results/2026-12-05-continuous-training/6-flows.txt), [September run](results/2026-12-05-continuous-training/4-month-2026-09-output.json), [v1 at approval](results/2026-12-05-continuous-training/5-approve.txt), [duplicate ignored](results/2026-12-05-continuous-training/6-router-log.txt) |

Run 3's pipeline graph (29 Nov 2026), started from GitHub Actions. It predates the champion gate:
today the single QualityGate step is two, BaselineGate and ChampionGate.

![Run 3 (29 Nov 2026): Features, Train, Evaluate, QualityGate, Register; before the champion gate](results/2026-11-29-run3/pipeline-graph.png)
