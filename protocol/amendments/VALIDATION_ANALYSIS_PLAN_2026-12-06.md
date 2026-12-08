# TIMA — NEJM AI: Computational Validation, Analysis Plan (frozen before computation)

Version 1.0, 6 December 2026. Written before any new computation of this session. Mandate: PI document "Computational and Scientific Validation Before Editorial Revision" (6 Dec 2026), with additional source material for Investigation I (`/path/to/windows_user/Desktop/paper/REALISMO LAMEZIA.zip`).

## General rules
- Original datasets, outputs, protocols and scripts in `~/TIMA_NEJMAI/` are read-only. All new scripts, results, figures and logs go to `~/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION/`.
- Prespecified hypotheses, the noninferiority margin (−0.03), primary end points and decision criteria are unchanged. The frozen analyses (6c confirmatory; 6c-S sensitivity) remain as reported.
- Every analysis below is **sensitivity or exploratory**. None is confirmatory and none changes a conclusion of the frozen hierarchy.
- Reuse saved predictions, synthetic datasets and generators. No full retraining. Limited new generation only if needed to resolve a consequential uncertainty; it would be recorded in the log before it runs.
- Transferable reports contain no patient-level data and no rater names (raters coded R01–R10).

## Investigations (all exploratory or sensitivity)
- **A. Clinical rule validity.** Audit each rule (Table S1) against its code (`scripts/tima_common.py`, `fase6b_job.py`, `fase6c_job.py`). Classify each rule into one of five classes: mathematical impossibility, structural inconsistency, defensible clinical incompatibility, context-dependent inconsistency, empirical domain restriction. Recompute on the saved synthetic datasets the share of records violating each of the following, with overlap accounted for:
  - (1) any original coherence rule;
  - (2) mathematical and structural rules only;
  - (3) mathematical, structural and defensible clinical rules;
  - (4) context-dependent rules;
  - (5) domain restrictions.
- **B. Metrics vs coherence.** Associate SDV quality, column shapes, pair trends, real-vs-synthetic AUC, pMSE and TSTR AUC with violation burden (any rule and restricted sets). Use synthetic files as units, with cluster-aware summaries by cohort, generator and group; rank correlations; no claim of absence from non-significance.
- **C. Statistical robustness (6c and 6c-S predictions).**
  - Audit the implementations of the corrected t test, bootstrap, DeLong, fixed sequence and generator-failure rule.
  - Run seed-specific differences, leave-one-seed-out, centre-specific ΔAUC, leave-one-test-centre-out, and a centre-stratified bootstrap.
  - Run a two-level bootstrap (seeds × patients within centre) as an approximation of generator-training uncertainty.
  - Interpret with caution, since there are only 5 seeds and 5 centres.
- **D. EuroSCORE.** Reconstruct the scale error, then check:
  - consistency of the correction through preprocessing, generation, imputation and prediction;
  - per-centre distributions for other scales or versions;
  - reproduction of the 6c and 6c-S estimates from saved predictions;
  - decomposition of the change from +0.008 to −0.012 (by seed, by centre, by arm; synthetic prevalence; EuroSCORE coefficient and imputation).
- **E. Constraints vs filtering.** Map which comparisons isolate the filter: M0 vs M0-filt share generator, seed and schema; M1 differs in schema and sampling. Run matched analyses of retained sample size and synthetic prevalence against ΔAUC from existing outputs. No new generation unless indispensable.
- **F. Leakage audit.** Source-code audit of:
  - splits, imputation (outcome in training only), derived variables, post-admission variables, tuning, encoding and scaling;
  - rules involving mortality, and outcome-dependent selection by the filter;
  - the S1/S2 analyses.
- **G. Privacy after filtering.** On the saved 6b (Covid G0n vs G0n-filt; endocarditis G-base-TIMA) and 6c/6c-S (M0 vs M0-filt vs M1) files, compute with the phase-7 definitions (Gower, DCR, NNDR, exact copies, distance-based MIA AUC, 5th percentile):
  - filtered and unfiltered records, and rejected records separately;
  - comparable schemas;
  - equal-size subsamples where needed.
- **H. Utility beyond AUC.** Recompute from the saved predictions: calibration intercept and slope, Brier, scaled Brier, predicted and observed risk, net benefit, and subgroup and centre results. Assess heterogeneity across seeds and centres. Check phenotype depletion by the filter (rare categories before and after filtering).
- **I. Blinded realism test.**
  - Reproduce from the 10 original rater workbooks (zip) and the PI answer key: copy selection, missing and duplicate judgements, exclusion of one rater, accuracy, balanced accuracy, sensitivity and specificity, majority-class benchmark (60% synthetic), confidence-based AUC, Fleiss κ, glmer models (R lme4), and rater- and profile-level variability.
  - Analyse the impossible profiles at profile level (5 clusters).
  - The analysis of impossible profiles remains exploratory.
- **J. Chronology.** Reconstruct the timeline from file dates, hashes, the DEVIAZIONI log, addenda and logs. Distinguish public preregistration (if any), internal freeze, pre-computation amendments, post-result amendments and retrospective analyses.
- **K. Numerical reproducibility.** Cross-check the principal numbers of the abstract, main text, Table 1, Tables S1–S23 and the figures against the original outputs. Produce a master results table.

## Expert review
After the computations, nine independent expert agents review the results. The adversarial reviewer works independently, before seeing the other reports, and the Editor-in-Chief arbitrates.

## Amendment 1 (6 Dec 2026, before computation; prompted by the independent adversarial review, not by any new result)
- **E2. Coherence-only filter (sensitivity).** For 6c and 6c-S, rebuild M0-filt from the saved unfiltered 10x M0 samples of each seed, applying only the coherence rules G1-G14 and not domain rule A. Keep the first accepted records up to 5n, as in the original filter. Retrain the primary elastic-net LR with the frozen grid, inner 5-fold CV and the same code path as fase6c_job.py, and evaluate it on the same test set. Estimate ΔAUC (coherence-only filter − M0) with the same patient bootstrap, plus the seed-level t interval.
- Also report a domain-only filter (rule A only), so that the two components can be separated.
- Exploratory. It does not replace H1c.
