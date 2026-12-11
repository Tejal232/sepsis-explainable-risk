# Evaluation plan

Primary source of truth for how every number in the README and in `artifacts/<version>/evaluation.json`
is produced. All README figures are **targets**; this document defines the protocol that would establish
them, and the pass/fail gates used before a version is called ready.

## 1. Task definition being scored

- Unit of evaluation: the **patient-hour row** inside the at-risk window, aggregated to the **stay** for
  clinical interpretation.
- Label: incident Sepsis-3 onset `t_sep` with `t < t_sep <= t + H`, `H = 6` h primary.
- AUROC, AUPRC, Brier, and calibration statistics are computed on the **test split only**, and the
  calibration parameters are never fitted on it.
- Threshold `tau` is chosen on the **calibration split**, then frozen and reported.

Two aggregations are reported because they answer different questions:

| Aggregation | Definition | Used for |
|---|---|---|
| Row-level | every patient-hour scored | discrimination, calibration, DCA |
| Stay-level with lead time | first alert within `H` before onset counts as detected | sensitivity, alert burden, lead-time histogram |

## 2. Metric definitions

| Metric | Definition | Target (full MIMIC-IV) | Gate |
|---|---|---|---|
| AUROC | rank-based discrimination, row-level | >= 0.85 | >= 0.78 vs. SOFA-only baseline |
| AUPRC | area under precision-recall, baseline equals prevalence | >= 0.40 | >= 1.5x prevalence |
| Brier | mean squared error of calibrated probability | <= 0.06 | improved vs. uncalibrated |
| Calibration slope | coefficient from logistic regression of `y` on `logit(p)` | 0.9-1.1 | outside 0.8-1.2 blocks release |
| Calibration intercept | intercept of the same fit | within 0.05 of 0 | abs > 0.1 blocks release |
| ECE (15 equal-count bins) | weighted mean abs gap between mean predicted and observed | <= 0.03 | <= 0.05 |
| DCA net benefit | `sens*prev - fpr*(1-prev)*(tau/(1-tau))` per Vickers-style decision curve | beats treat-all and treat-none near `tau` | must beat treat-none at deployed `tau` |
| Alert burden | alerts per 100 bed-days at `tau` | <= 8 | <= 15 |
| Sensitivity with lead | detected onsets with >= 2 h lead / all onsets | >= 0.60 | >= 0.45 |
| Mean lead time | median `t_sep - t_alert` over detected onsets | >= 3 h | >= 1 h |
| Subgroup AUROC gap | max abs AUROC difference versus majority subgroup | <= 0.05 | <= 0.08 |
| Subgroup mean-risk gap | max abs mean predicted risk difference | <= 0.03 | <= 0.05 |
| Subgroup calibration slope | per-subgroup slope | 0.85-1.15 | any subgroup outside blocks release |

Prevalence is reported alongside every AUPRC because AUPRC is only interpretable relative to it.

## 3. Split protocol

1. Assign splits by ICU admission date: earliest ~70 percent train, next ~10 percent calibration, most
   recent ~20 percent test, tuned so positive counts stay usable in each split.
2. `subject_id` must be disjoint across splits. `tests/test_split_leakage.py` asserts this.
3. A patient contributes only its first eligible stay.
4. Demographic strata are reported per split; if the test split's race or sex distribution diverges from
   train by more than 5 percentage points, the fairness comparison is annotated as distribution-confounded.

## 4. Model comparison matrix

The evaluation script emits one row per model per split with all metrics above, so the ablation story is
mechanical rather than rhetorical.

| Comparison | Question it answers |
|---|---|
| B0 logistic vs. B1 SOFA-only | is there any signal beyond the existing clinical score |
| B2 LightGBM vs. M3 GRU | does learned trajectory shape beat engineered summaries |
| M3 vs. M4 | does adding demographics move accuracy, fairness, or both |
| uncalibrated vs. each calibrator | which recalibration is defensible on held-out data |
| with vs. without treatment-proxy features | how much AUROC was leakage |
| MIMIC-IV vs. eICU-CRD | cross-site generalisation, AUROC and slope degradation |

## 5. Calibration and utility procedure

1. Fit each candidate calibrator on the calibration split (temperature, Platt, isotonic).
2. Select by Brier; tie-break toward the simpler family when the gap is under 0.002, and reject any
   calibrator whose slope lands outside 0.9-1.1.
3. Freeze `tau` by sweeping the threshold grid on the calibration split, maximising DCA net benefit
   subject to alert burden <= 8 per 100 bed-days.
4. Evaluate once on the test split. No threshold may be retuned on test data; a violation is a release blocker.

## 6. Fairness procedure

- Attributes: `race_category`, `sex`, `age_band` (under 65 / 65-79 / 80 and over, with 80+ noted as
  partially shifted in MIMIC), `first_icu_stay` versus readmission, and admission category.
- Race is never a feature; it is only an evaluation key. This is asserted in `tests/test_fairness.py`.
- For every subgroup: AUROC, AUPRC, Brier, ECE, slope, mean predicted risk, sensitivity at `tau`, and the
  gap versus the majority subgroup.
- Small-cell rule: subgroups with fewer than 200 positives are reported with bootstrap confidence
  intervals and excluded from the release gate, never silently dropped from the table.
- Outcome: `docs/fairness-report.md` with the full table, the failing subgroups named explicitly, and a
  statement of whether the model is safe to display for those populations.

## 7. Explanation quality

Quantitative and qualitative checks, since SHAP plots alone are not evidence.

- Faithfulness: mask the top-5 attributed features and require a mean risk drop larger than masking 5
  random features, on the test split.
- Stability: jitter numeric features by measurement noise and require Spearman correlation of attribution
  vectors above 0.8.
- Plausibility: reason strings must use clinician vocabulary with units. Checked by a fixed vocabulary
  test plus a 5-clinician review recorded as an appendix (stretch).
- Sanity: attributed direction must agree with clinical expectation for the top 10 features
  (higher lactate, higher bilirubin, lower platelets, lower MAP, higher HR push risk up). Disagreements
  are reported, not hidden.

## 8. Error analysis protocol

1. Lead-time histogram of detected onsets, separated by whether the first alert was before culture draw.
2. False positives bucketed into: culture-negative organ dysfunction, immediate post-operative SOFA
   elevation, chronic organ failure with high baseline SOFA, end-of-life trajectories. Each bucket gets a
   count, a rate, and one worked example.
3. Reliability diagrams per decile, pooled and per subgroup.
4. Threshold-versus-burden curve, the figure that justifies `tau`.
5. Confusion review of the 20 highest-scoring false positives with their top reason codes.

## 9. Robustness and drift

- Perturbation: 5 percent label flip on train only, to see whether `tau` and slope survive noisy labels.
- Missingness stress: drop 10 percent and 25 percent of lab rows, report AUROC and degradation flag rate.
- Site shift: train on MIMIC-IV, evaluate on eICU-CRD with identical feature semantics, report AUROC and
  slope before and after per-site recalibration.
- Temporal shift: report metrics by admission year on the test split to expose recency effects.

## 10. Reporting contract

`scripts/evaluate.py` writes `artifacts/<version>/evaluation.json` with keys exactly matching the table in
section 2, plus `n_rows`, `n_stays`, `n_positives`, `prevalence`, `split_date_bounds`, `model_version`, and
`git_sha`. The README tables and the resume bullets cite numbers only from that file, so any claim on the
resume is mechanically traceable to an artifact.

## 11. Release gates (all must pass)

1. Calibration slope within 0.9-1.1 on test and within 0.85-1.15 in every adequately sized subgroup.
2. DCA net benefit beats treat-none at the deployed `tau`.
3. Alert burden at or below the 8 per 100 bed-days target.
4. Fairness report published, with failures named.
5. Treatment-proxy ablation published, so the leakage-adjusted AUROC is the headline number.
6. No threshold, calibrator, or feature selected using test-split performance.
7. Decision-support disclaimer present in every response, asserted by `tests/test_api.py`.
