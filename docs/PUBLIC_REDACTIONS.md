# Public redactions and exclusions

The transfer itself was already privacy-redacted by the original preparation. This release adds path generalization, removes individual correction details in the SAP, and restricts selected aggregate files as described by their source/public hashes. It does not publish the transfer README or full internal deviation log, because they contain original redacted text or rater-specific details. Source paths and original code are maintained privately. No individual data of any type, including generated patient records, is included. The two transfer-side identifier redactions mean the public source is not an executable reproduction of those operations. No analysis was rerun.

- `protocol/PIANO_ANALISI_TIMA.md`: Existing transfer redactions retained; individual correction details and small-group examples omitted.
- `protocol/amendments/VALIDATION_ANALYSIS_PLAN_2026-12-06.md`: Local paths generalized.
- `code/realism_quality_audit/Q02_indicators.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/realism_quality_audit/Q06_glmer.R`: Local path generalization only; transfer-side privacy redactions retained.
- `code/tima/fase3_curva.sh`: Local path generalization only; transfer-side privacy redactions retained.
- `code/tima/fase3_parallel.sh`: Local path generalization only; transfer-side privacy redactions retained.
- `code/tima/fase4_avvio.sh`: Local path generalization only; transfer-side privacy redactions retained.
- `code/tima/fase4_heartbeat.sh`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/ABE_figures.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/A_rules_burden.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/B_metrics_coherence.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/B_metrics_filter_matched.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/E2_coherence_only_filter.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/E2_summary.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/E_generator_comparisons.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/F_derived_reconstruction.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/F_outcome_selection.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/F_split_checks.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/G_privacy_after_filtering.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/G_privacy_summary.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/cdh_common.py`: Local path generalization only; transfer-side privacy redactions retained.
- `code/validation/synth_rules.py`: Local path generalization only; transfer-side privacy redactions retained.
- `results/validation/H_utility/H5b_phenotype_depletion_summary.csv`: Rows restricted to main reported high-risk strata; no recalculation.
- `results/validation/G_privacy/G_summary_by_set.csv`: Restricted columns to pooled aggregate summaries; no individual distances.
