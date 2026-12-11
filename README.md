# Sepsis Explainable Risk (SER)

**One-line pitch:** A calibrated, subgroup-fair, SHAP-explained ICU sepsis-onset risk model shipped as a clinician-facing decision-support API with decision-curve and alert-burden evidence, not just an AUC number.

**Scope disclaimer, enforced in code:** SER is *clinical decision support*. It never diagnoses sepsis and is not a medical device. Every API response carries `"role": "decision_support"` plus a `disclaimer`, and the UI shows risk only beside a prompt to apply Sepsis-3 criteria at the bedside.

## Problem statement, target user, business impact

Target user: the **intensivist or bedside charge nurse on a 12-24 bed ICU**, secondarily the **clinical informatics team** that must justify any alert it switches on.

Each hour of delayed antibiotics in sepsis measurably worsens outcomes, yet ICUs drown in alarms. The failure mode is not "no prediction" but "unusable prediction": raw deep-model scores are uncalibrated (0.34 means nothing clinically), silent about which populations they serve badly, and at 20 percent of bed-days they are muted within a week. The deliverable is a risk number actionable at a stated threshold: "6-hour risk 12 percent, above the 10 percent level where a bundle review is worthwhile." Buyer value: fewer non-actionable alerts, an auditable fairness report, and scores that slot into existing early-warning workflows.

## Why this is L4-level

Portfolio sepsis projects usually stop at AUROC on MIMIC. These five axes co-occur only in production-grade thinking.

1. **Calibration is the deliverable**, fitted on a held-out split and reported as slope and intercept per subgroup; AUROC 0.85 with slope 0.6 loses to 0.82 with slope 0.97.
2. **Clinical utility measured against treat-all and treat-none** by decision curve, with alert burden per 100 bed-days constraining the operating point.
3. **Label engineering as a first-class module**: Sepsis-3 onset from SOFA trajectory plus suspicion of infection, temporally split to remove leakage.
4. **Fairness measured, not asserted** - per race, sex, and age band, with gaps versus the majority subgroup.
5. **Medicolegal and feedback-loop risk designed around**, with every free-tier ceiling and upgrade path named.

## Datasets

| Dataset | Access | URL | Role |
|---|---|---|---|
| MIMIC-IV v3.1 | Credentialed | https://physionet.org/content/mimiciv/ | Primary: ED and ICU stays (`hosp`, `icu`). |
| MIMIC-IV Clinical Database Demo v2.2 | Open | https://physionet.org/content/mimic-iv-demo/ | Fallback; same schema, ~100 patients; unblocks weeks 1-3. |
| eICU Collaborative Research Database v2.0 | Credentialed | https://physionet.org/content/eicu-crd/ | External multi-centre validation. |
| eICU-CRD demo | Open | https://physionet.org/content/eicu-crd-demo/ | Schema exploration, no credentials. |
| CMS Hospital Readmissions Reduction Program | Open | https://data.cms.gov/provider-data/dataset/9n3s-kdb3 | Alternate readmission framing; hospital-level. |

**Credentialing (submit day 1 - it is the critical path).** PhysioNet account with institutional e-mail, then the CITI Program "Data or Specimens Only Research" course (keep the completion report), then a credentialed-data application naming MIMIC-IV with a short research-purpose statement. Approval takes days to a couple of weeks; then accept the data use agreement and download with `wget --user <username> --ask-password`. Raw data never enters git.

**Build unblocking.** The pipeline runs end-to-end on the open demo now; when credentials land, repoint `MIMIC_DATABASE` and no code changes. Targets are stated at both demo scale (sanity checks) and full scale (n sufficient for subgroups).

## Labeling plan

**Positive class: incident ICU sepsis onset, Sepsis-3.** Per Singer et al., JAMA 2016, sepsis is life-threatening organ dysfunction from a dysregulated host response to infection. Following the MIMIC concept SQL (`mimic-iv/concepts_postgres/sepsis/sepsis3.sql` in MIT-LCP/mimic-code), onset `t_sep` is the earliest ICU hour where **both** hold:

- **SOFA increase >= 2** from the pre-ICU baseline within a 24-hour lookback, from `pao2_fio2` (or an SpO2/FiO2 surrogate), bilirubin, platelets, MAP or vasopressor dose, creatinine and urine output, and GCS; **and**
- **Suspicion of infection**: a blood-culture order within +/-72 h of that SOFA event, or an antibiotic administration from the ICU pharmacy table in the same window.

**Prediction, not detection.** For each patient-hour `t`, `y_t = 1` iff an incident `t_sep` satisfies `t < t_sep <= t + H`. `H = 6` h is primary; 12 and 24 h are ablations, and every number states its `H`.

**At-risk window, which is what stops trivial negatives.** Rows only for `t` in `[icu_admit + 1h, min(t_sep, icu_discharge) - 1h]`: the first hour is dropped because rolling features are undefined, and rows at or after `t_sep` are dropped because predicting a past event is not a task.

**Exclusions.** Stays under 6 h; patients under 18; readmissions collapsed to the first eligible stay per patient; baseline `SOFA >= 2` handled by requiring an *increase*, not an absolute value.

**Splitting.** Patient-disjoint and **temporal** by ICU admission year: earliest ~70 percent train, next ~10 percent calibration, most recent ~20 percent test. Never a random row split - repeated measures from one stay leak identity and treatment context.

**Label noise.** Cultures are ordered on suspicion, so "no culture, no antibiotics" is not proof of infection. Report a SOFA-only versus suspicion-required sensitivity analysis rather than hiding the ambiguity.

## System architecture

```mermaid
flowchart TD
    subgraph LOCAL["Local Docker: heavy compute, $0"]
        RAW[(raw MIMIC-IV parquet)] --> COH[cohort.py stay filters]
        COH --> LAB[labels.py Sepsis-3 + lead window]
        LAB --> FEAT[features.py SOFA, vitals, trends]
        FEAT --> TR[model.py GRU + LightGBM]
        TR --> CAL[calibration.py temperature / isotonic / Platt]
        CAL --> SHAP[shap_explain.py TreeSHAP]
        CAL --> FAIR[fairness.py subgroup gaps]
        CAL --> UTIL[utility.py DCA + alert burden]
        FAIR --> REG[(artifact registry)]
        UTIL --> REG
        SHAP --> REG
    end
    REG --> PKG[ONNX export]
    PKG --> LAMBDA[Lambda 512 MB, api.py handler]
    LAMBDA --> AGW[API Gateway]
    AGW --> DASH[Clinician dashboard: risk, top-5 SHAP, trend]
    LAMBDA --> SQS[(SQS alert log)]
    SQS --> CW[CloudWatch alarms]
```

## Tech stack

Python 3.11, PyTorch, pandas, scikit-learn, LightGBM, SHAP, FastAPI with Pydantic v2, DuckDB for cohort SQL, pytest, Docker and docker-compose, ONNX Runtime. AWS: Lambda, API Gateway, SQS, DynamoDB, CloudWatch, S3, IAM, Budgets.

## Models, baselines, and rationale for each

| Model | Rationale |
|---|---|
| B0: logistic regression, 8 summary features | Sanity floor; a model that cannot beat a transparent LR has not earned its complexity. |
| B1: SOFA at time `t` alone | Published clinical baseline; must be beaten in AUROC and net benefit. |
| B2: LightGBM on hourly tabular features | Best cost/performance on tabular clinical series; exact cheap TreeSHAP. Production candidate. |
| M3: PyTorch bidirectional GRU, 24 h attention | Captures trajectory shape (lactate slope, MAP drift) that summaries miss. |
| M4: M3 plus demographic side input | Ablation auditing whether demographics do harmful work. |
| Calibration layer, all models | Temperature, isotonic, and Platt, selected by held-out Brier and slope, never in-sample fit. |

## Evaluation metrics, error analysis, success targets

Every number is a **TARGET**, never an achieved result. Full-MIMIC scale, `H = 6` h.

| Metric | Target | Why |
|---|---|---|
| AUROC | >= 0.85 | Discrimination only |
| AUPRC | >= 0.40 | Low prevalence: PR dominates ROC |
| Brier | <= 0.06 | Sharpness plus calibration |
| Calibration slope | 0.9-1.1 | Risk-scale honesty gate |
| Calibration intercept | within 0.05 of 0 | Systematic risk bias |
| ECE, 15 bins | <= 0.03 | Clinician-readable miscalibration |
| DCA net benefit | beats treat-all and treat-none | The utility claim |
| Alert burden | <= 8 per 100 bed-days | Above this alerts get muted |
| Sensitivity at threshold | >= 0.60 with >= 2 h lead | Lead time is the value |
| Subgroup AUROC gap | <= 0.05 vs. majority | Fairness gate |
| Subgroup mean-risk gap | <= 0.03 | Per-group risk drift |

**Error analysis:** lead-time histogram of true positives; false-positive taxonomy (culture-negative organ dysfunction, post-operative SOFA elevation, end-of-life trajectories); reliability plots by decile *per subgroup*; threshold sweep pairing net benefit with alert burden; SHAP review of the top 20 false positives for reliance on length-of-stay or treatment proxies.

## Deployment design

**Local-first.** Feature building, training, and evaluation run under `docker compose --profile train`. A full-MIMIC 24-hour feature build fits in 32 GB of laptop RAM, and GRU training over a few hundred thousand patient-hours is CPU-feasible, so no GPU is required.

**AWS services, ceilings named.** AWS restructured the free tier for accounts created on or after 2025-07-15 (credits rather than per-service ceilings); confirm at https://aws.amazon.com/free/. Legacy ceilings: **Lambda** 1M requests and 400k GB-seconds per month (a 5,000-request demo at 512 MB and ~120 ms is roughly 3 GB-seconds); **API Gateway** 1M calls per month; **SQS** 1M requests; **CloudWatch** 5 GB logs and 10 alarms; **S3** 5 GB; **DynamoDB** 25 GB.

**Exceeding free tier, with substitutes:** RDS Postgres (750 hours per month, expiring at month 12) becomes DuckDB or a `postgres:15` container; SageMaker becomes the local `train` profile; ECS/Fargate becomes per-request Lambda or a start-and-stop EC2 spot instance for nightly batch; GPU instances have no free tier, so M3 trains on CPU or in a $0 Colab/Kaggle notebook from this image.

**Latency, scaling, monitoring.** p50 target 80 ms and p95 target 200 ms, with vitals supplied in the request payload so there is no cold database round-trip; scaling is Lambda-concurrency-bound. Log per request: model version, missingness counts, score, threshold decision, input hash. A weekly manually triggered job (no always-on compute) recomputes per-feature stability index, live calibration slope against arrived labels, alert burden, and subgroup gaps. Alarms on p95 latency, error rate, mean score shifting more than 0.05, and subgroup AUROC below target.

## Risks, failure modes, mitigations

- **Label leakage through treatment proxies.** Vasopressors, lactate, and antibiotics are ordered *because* sepsis was suspected, so the model learns "someone called sepsis". Mitigation: exclude post-suspicion administrations, ablate them, and report the AUROC drop as evidence of honest evaluation.
- **Feedback loops and self-fulfilling labels.** Alerts raise culture and antibiotic rates in alerted patients and suppress them elsewhere, so retraining on post-deployment data entrenches the model's own decisions. Mitigation: a shadow-scoring period where alerts are logged but not displayed, labels estimated on that arm, and no auto-retraining on the alerted arm.
- **Cross-site distribution shift.** MIMIC is one academic centre with one practice pattern. Mitigation: report MIMIC-to-eICU AUROC and calibration-slope degradation as a headline number, with per-site recalibration as the remedy.
- **Medicolegal.** A missed alert is a liability surface; an over-firing one gets muted, which is also a liability. Mitigation: documented decision-support framing with a mandatory human in the loop, immutable model-version and input-hash audit records, a published failure-subgroup report, and no claim of FDA clearance. This repository is a research artefact, not a cleared device.
- **Fairness harm.** MIMIC race fields are partly imputed, and Obermeyer et al. (Science 2019) shows proxy-label bias in care-allocation models. Mitigation: exclude race from features, include it in evaluation, calibrate per subgroup, and refuse to ship if a subgroup misses the calibration target.
- **Credentialing delay blocking the build.** Mitigated by the open demo path.
- **Free-tier overrun.** Budgets alarm at $0.01, per-request compute only, no always-on resources, teardown as `make teardown`.

## Week-by-week plan

Sized for one person at roughly 15 focused hours per week.

**Week 1 - Data and labels.** Day 1: PhysioNet account, CITI course, MIMIC-IV application. Load the open demo into DuckDB, implement Sepsis-3 in `labels.py`, build the patient-hour matrix and temporal split. Exit: `make cohort` prints prevalence; leakage tests pass.

**Week 2 - Features, baselines, deep model.** Hourly SOFA components, rolling min/max/mean/slope over 6, 12, and 24 h, missingness indicators, comorbidity flags. Fit B0-B2, then the GRU. Exit: AUROC and AUPRC table for every model.

**Week 3 - Calibration and utility.** Fit temperature, isotonic, and Platt on the calibration split, select by Brier and slope, plot reliability by decile, implement DCA and the alert-burden sweep. Exit: threshold table pairing net benefit, sensitivity, and alert burden.

**Week 4 - Explanations and fairness.** TreeSHAP for LightGBM, gradient attribution for the GRU, top-5 reason strings, clinician dashboard, subgroup analysis by race, sex, age band, and admission type. Exit: reasons render in API responses; `docs/fairness-report.md` committed.

**Week 5 - Deploy, document, generalise.** ONNX export, Lambda handler, API Gateway, SQS and DynamoDB alert log, CloudWatch and budget alarms, evaluation write-up, MIMIC-to-eICU check if credentials arrived. Exit: live URL, reproducible `make pipeline`.

## Repository layout

```
sepsis-explainable-risk/
  README.md  LICENSE  pyproject.toml  requirements.txt  .env.example
  Dockerfile  docker-compose.yml  Makefile  .gitignore
  docs/ architecture.md  evaluation-plan.md
  data/ raw/ processed/        (both gitignored)
  src/sepsis_risk/
    config.py  cohort.py  labels.py  features.py  model.py
    calibration.py  shap_explain.py  fairness.py  utility.py
    api.py  cli.py
  tests/ test_labels.py test_split_leakage.py test_features.py
         test_calibration.py test_fairness.py test_utility.py test_api.py
  scripts/ build_cohort.py train.py evaluate.py deploy_lambda.sh
```

## Resume bullets

- Chose the operating threshold for an ICU sepsis-onset model from decision-curve net benefit rather than the Youden index, **targeting 8 alerts per 100 bed-days while retaining 0.60 sensitivity to onsets with at least 2 hours of lead time** on MIMIC-IV-derived Sepsis-3 labels.
- Replaced a raw deep-network score with a calibrated pipeline (temperature plus isotonic, selected on a held-out split), **targeting calibration slope 0.9-1.1 and ECE <= 0.03 with per-subgroup gaps of <= 0.05 AUROC and <= 0.03 mean risk across race, sex, and age bands**, served from a FastAPI/Lambda decision-support endpoint with SHAP reason codes.

## Stretch goals

1. Conformal prediction sets: "risk between 7 and 19 percent, threshold 10 percent".
2. Counterfactual recourse via monotonic-constrained features: "if MAP rises 6 mmHg within 2 hours, risk falls from 0.31 to 0.19".
3. MIMIC-to-eICU external validation with a documented recalibration protocol.
4. Multi-task heads for ICU mortality and vasopressor initiation.
5. A privacy-safe synthetic cohort so the demo is shareable without credentialed data.
6. Human-factors mini-study: 5 clinicians rate SHAP reason strings, with inter-rater agreement.
