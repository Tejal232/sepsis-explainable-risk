# Architecture

Decision-support system for ICU sepsis-onset risk. Not a diagnosis engine, not a medical device.
Every component below runs locally in Docker by default; the AWS components are optional and each is
paired with a $0 substitute and an upgrade path.

## 1. Logical layers

```
ingest -> cohort -> labels -> features -> train -> calibrate -> evaluate -> package -> serve
                                    |                                  |
                                    +-- shap_explain                   +-- fairness / utility
```

### 1.1 Ingest

- Reads Parquet or CSV extracts of the MIMIC-IV schema (`hosp/patients`, `hosp/admissions`,
  `hosp/emergency`, `hosp/icustays`, `icu/chartdata`, `icu/output`, `icu/ingredientevents`,
  `icu/inputevents`, `hosp.microbiologytest`, `hosp.pharmacy`, `hosp.patients`, `hosp.diagnoses_icd`).
- Also accepts an equivalent `SyntheticStays` frame produced by `src/sepsis_risk/cohort.py:synthetic_stays`
  so the whole graph is executable without credentialed data (CI depends on this).
- The MIMIC-IV Clinical Database Demo (https://physionet.org/content/mimic-iv-demo/) is the drop-in
  open dataset for this layer; the full MIMIC-IV (https://physionet.org/content/mimiciv/) requires
  credentialed PhysioNet access plus the CITI "Data or Specimens Only Research" course.

### 1.2 Cohort

`cohort.build_cohort` filters to adult, first eligible ICU stays of at least `min_los_hours`, and emits
one row per `stay_id` with `icu_in`, `icu_out`, `death_time`, demographics, and the protected attributes
used **only** for fairness reporting (never features).

### 1.3 Labels

`labels.build_sepsis3_labels` implements Sepsis-3: hourly SOFA from chartdata plus vasopressor and urine
output, baseline SOFA from the 24 h before ICU admission, an increase of at least 2 points, AND suspicion
of infection (blood culture within +/-72 h, or antibiotic administration in the same window). Output is
`t_sep` per stay. `labels.make_patient_hour_matrix` then expands each stay into `(stay_id, hour, y)` rows
restricted to the at-risk window `[1, min(t_sep, los) - lead_buffer)` with horizon `H`.

Design notes:
- Rows after onset are removed. Retaining them turns the task into detection and inflates AUROC.
- SOFA is computed with the same component ordering as the MIT-LCP `sepsis3.sql` concept, so results are
  comparable to published work rather than to a private redefinition.
- Urine-output SOFA uses 6-hour rolling sums; missing labs carry forward for at most 24 h and then become
  an explicit missingness indicator rather than an imputed zero.

### 1.4 Features

`features.build_features` produces one row per patient-hour:

| Group | Examples | Leakage policy |
|---|---|---|
| Static | age, sex, admission category, Charlson/Elixhauser flags | known before ICU admission |
| Vitals | HR, MAP, SpO2, RR, temperature at `t` | point-in-time only |
| Trends | 6/12/24 h min, max, mean, slope, delta-to-baseline | strictly backward-looking windows |
| Labs | lactate, creatinine, bilirubin, platelets, WBC, INR, PaO2/FiO2 | last value before `t` |
| Support | ventilation flag, vasopressor-equivalent dose, fluids | **excluded by default** (treatment proxies); enabled only in the ablation profile |
| SOFA | per-component and total, plus delta from baseline | always in |
| Missingness | per-group indicator columns | always in |

`LEAKAGE_BLACKLIST` in `config.py` names columns that must never reach the feature matrix
(`suspected_infection_time`, `antibiotic_start`, `culture_order_time`, post-onset labs) and
`tests/test_split_leakage.py` asserts the blacklist holds and that no `subject_id` crosses splits.

### 1.5 Train, calibrate, evaluate

- `model.py`: `TabularBaseline` (logistic), `GRUModel` (bidirectional GRU with additive attention over a
  24-hour sequence plus static MLP branch), `FitResult` carrying the in-memory predictor and metadata.
  LightGBM is wrapped as an optional booster; the sklearn/PyTorch paths exist so CI has no heavy optional
  dependency.
- `calibration.py`: `TemperatureScaler` (single parameter fitted by NLL on the calibration split),
  `PlattScaler` (logistic on logit(p)), `IsotonicScaler` (sklearn isotonic), and
  `select_calibrator` which chooses by held-out Brier with calibration slope as a tie-break, plus
  `expected_calibration_error`, `calibration_slope_intercept`, and `reliability_curve`.
- Evaluation lives in `utility.py` (decision curve, alert burden, lead-time distribution) and
  `fairness.py` (per-subgroup AUROC/AUPRC/Brier/slope and gap tables).

### 1.6 Explain and package

- `shap_explain.py`: TreeSHAP when the booster is a tree model and the `shap` package is installed;
  otherwise an integrated-gradients implementation for the PyTorch path; otherwise a deterministic
  permutation-importance attribution of the same shape, so the API always returns reason codes.
  `REASON_LABELS` maps internal column names to clinician-readable strings with units.
- Packaging: joblib for the scikit path, ONNX export for the PyTorch path with an ONNX Runtime fallback to
  the native module. Artifacts land in `artifacts/<version>/` with `model.json` metadata (git hash,
  training window, horizon, calibration parameters, fairness report reference).

### 1.7 Serve

- `api.py` exposes FastAPI routes (`/healthz`, `/meta`, `/predict`, `/predict/batch`, `/explain`) and a
  `lambda_handler` with the identical contract for AWS Lambda. The Pydantic request model validates vital
  ranges and rejects physiologically impossible payloads with 422 rather than scoring them silently.
- Response fields: `risk`, `calibrated_risk`, `risk_band`, `threshold`, `action`, `role`,
  `disclaimer`, `top_reasons`, `lead_time_hours`, `model_version`, `audit_id`.
- Alert writes go to SQS (locally: a JSONL file) so alert burden can be recomputed from the log, which is
  the only honest way to measure it after deployment.

## 2. Process and data flow

Request path: `patient context + hourly observations -> feature assembly -> model -> calibration map ->
threshold decision -> reason codes -> response + async alert log`.

Batch path: nightly job scores all currently-admitted patients, writes ranked worklists, and never writes
back into the chart.

## 3. Deployment topology

| Concern | Local (default, $0) | AWS | Free-tier ceiling | Upgrade path |
|---|---|---|---|---|
| Cohort SQL | DuckDB file | optional RDS Postgres | 750 h/month, expires month 12 | keep DuckDB; only move if multi-writer |
| Training | `docker compose --profile train` | optional SageMaker | small, partly expiring | spot EC2 once credits are granted |
| Model store | `./artifacts` bind mount | S3 | 5 GB standard | S3 with lifecycle to Glacier |
| Inference | `api` container | Lambda + API Gateway | 1M req + 400k GB-s; 1M API calls | ECS service when sustained RPS > ~5 |
| Alert log | `data/alerts.jsonl` | SQS + DynamoDB | 1M SQS req; 25 GB DynamoDB | Kinesis if > 100 events/s |
| Metrics/alarms | stdout + pytest report | CloudWatch | 5 GB logs, 10 alarms | CloudWatch Logs Insights queries |
| Scheduling | `make` invocation | EventBridge | free event allowance | Step Functions for multi-step DAGs |

No always-on component is required for the portfolio demo. `make teardown` removes the CloudFormation
stack, and nothing accrues cost while idle.

## 4. Failure and safety boundaries

- Cold start: ONNX load is under ~200 ms at 512 MB; provisioned concurrency is deliberately not enabled
  because it is not free. Documented p95 target includes cold start.
- Missing data: `assemble_features` returns `degraded: true` when more than the configured fraction of
  vitals are missing, and the response then withholds a numeric recommendation.
- Refusal path: out-of-range physiologic values, non-adult ages, and stays shorter than the minimum
  observation window produce an explicit refusal rather than a score.
- Versioning: responses echo `model_version`; the alert log stores it, so a rollback can be audited and
  any subgroup regression can be traced to the artifact that caused it.
- Feedback-loop guard: the retraining job can only read cohorts whose `exposure_flag` says alerts were not
  displayed, so the shadow arm is the only source of post-deployment labels.

## 5. Reproducibility

`make pipeline` runs ingest through evaluation deterministically with a fixed seed and writes
`artifacts/<version>/evaluation.json`. Container image digests are pinned in `docker-compose.yml`, the
training window is stored as literal date bounds in the artifact metadata, and every reported number in
`docs/evaluation-plan.md` is keyed to a metric name emitted by `evaluate.py`.
