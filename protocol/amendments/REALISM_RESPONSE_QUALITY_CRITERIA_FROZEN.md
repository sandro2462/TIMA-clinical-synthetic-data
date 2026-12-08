# Response-quality criteria for the clinician realism questionnaire

Status: FINAL — to be frozen by SHA-256 before any questionnaire is examined. Authors: Expert 1 (psychometrician, draft), Expert 2 (biostatistician, review and consolidation).

Written from `blinded/DESIGN.md`, Expert 1's draft and CSV header lines only; the authors saw no data values, no answer key and no earlier rater-level results.

**Scope.** The audit identifies questionnaires potentially affected by careless or insufficient-effort responding (IER), non-independent completion, or possible AI-assisted completion. It never uses the answer key, any accuracy measure, or any association with study outcomes. Its purpose is not to improve accuracy or significance.

## 0. Units, conventions and freezing

0.1 **Unit of classification.** The questionnaire file, i.e. the rater (R01–R10), receives exactly one class (A, B or C). Worksheets are not classified separately; worksheet multiplicity is an indicator (criterion 6).

0.2 **Filled worksheet.** A worksheet is filled if it has at least one non-empty `answer_raw` or `confidence_raw` cell.

0.3 **Audit index worksheet.** This rule is fixed independently of any earlier study decision, including the study's own copy selection. Among a file's filled worksheets, the index worksheet is the one with (1) the most valid R/S answers; ties broken by (2) most valid confidences, (3) signed with `name_field_matches_this_file` true, (4) lowest `sheet_position`. The rule uses only completeness and signature fields. Item-level indicators (criteria 2–5) are computed on the index worksheet, and on other filled worksheets for description only.

0.4 **Valid response.** `answer` ∈ {R, S}; `confidence` ∈ {1,…,5}. Empty and `INVALID` cells are non-valid and counted separately.

0.5 **Threshold sources.** [D] design requirement; [P] chance calibration (exact or permutation probability); [C] stated convention fixed a priori. No threshold was derived from these data, and none may be tuned after the data are seen.

0.6 **Evidentiary status.** OBJ: recorded fact needing no inference. STAT: pattern quantified against a chance reference. SUSP: contextual anomaly with plausible benign explanations.

0.7 **Freezing.** This document is SHA-256 hashed and time-stamped before any questionnaire is examined; the implementing script is hashed before its single run; permutation seed 20261207. Any deviation is reported as such.

0.8 **Minimum assessable length [C].** Statistical pattern tests (criteria 2 and 4) and within- or cross-file comparisons (criteria 6 and 7) require at least 20 qualifying items, meaning valid items or items valid in both worksheets. With fewer, the indicator is recorded as "not assessable". The cutoff of 20 is an a priori convention: below it, permutation distributions are coarse, power is negligible, and a disagreement proportion has a standard error up to about 0.11. Short worksheets fall under criterion 1, not pattern findings.

## 1. Indicators

### Criterion 1. Completeness, missingness and invalid entries (OBJ)
*Fields:* `sheet_inventory.csv` (`n_profiles`, `n_answer`, `n_conf`, `n_invalid_answer`, `n_invalid_conf`); `responses_all_sheets.csv` (`answer_raw`, `answer`, `confidence_raw`, `confidence`).

*Recorded on the index worksheet:* valid R/S answers and valid confidences (0–100 each); empty and INVALID counts per column; discordant items (answer without valid confidence, or the reverse); location of missing items (scattered, terminal block, interior block). Raw INVALID values are quoted verbatim.

*Threshold [D]:* the instructions require all 100 profiles to be answered. Fewer than 100 valid answers, or fewer than 100 valid confidences, is a protocol deviation. No lower cutoff is introduced, because any value below 100 would be arbitrary.

*Meaning:* incompleteness shows the protocol was not met, not that the answers given were careless; "?" may be honest indecision.

### Criterion 2. Longest identical run (STAT)
*Fields:* the index worksheet's `answer` and `confidence`, in profile order P001–P100.

*Definitions:* L_RS and L_C are the longest runs of identical consecutive valid R/S answers and confidences; a non-valid cell breaks a run.

*Why no fixed cutoff:* a binary item produces long runs by chance. With p = 0.5 and n = 100 the expected longest run is about log₂(100) ≈ 6–7. A rater believing most profiles are real produces longer runs honestly; Likert-scale cutoffs do not transfer.

*Test [P]:* permute the rater's own valid values among that rater's valid positions 20,000 times, with non-valid positions held fixed. Then p = (1 + #{L_perm ≥ L_obs}) / (1 + 20,000). This conditions on the rater's own marginal distribution. The exact Markov-chain run probability is reported descriptively, outside the decision family.

*Descriptive only (no effect on the test):* the number of other raters' index worksheets with a run of at least half that length over the same positions (item-order check, since source order is unknown); L_RS, L_C and confidence SD for P001–P050 and P051–P100 separately.

### Criterion 3. Degenerate distributions and intra-individual variability (OBJ fact)
*Definitions:* (a) all valid R/S answers identical; (b) all valid confidences identical; each requires at least 20 valid items (0.8).

*Descriptive only:* intra-individual response variability (IRV), i.e. the SD of valid confidences, and the number of distinct confidence categories used (convention: Dunn et al., 2018).

*Meaning:* degeneracy can be honest. Constant confidence of 1 means "guessing" on the scale's own anchor. All-R or all-S can be a sincere belief, since the proportion was not declared. However, a degenerate column cannot be told apart from a non-engaged default response by any available test, and permutation tests on it are undefined. It therefore supports B ("insufficient evidence"), never C.

### Criterion 4. Stereotyped and periodic patterns (STAT)
*Fields:* the index worksheet's `answer` (R = 1, S = 0) and `confidence`.

*Tests [P]:* within-rater permutation (20,000, non-valid positions fixed, two-sided where applicable): (i) number of runs of identical values, R/S and confidence (too many = alternation, too few = blocking); (ii) absolute autocorrelation at lags 1–10, R/S and confidence; (iii) the two longest-run tests of criterion 2.

*Multiplicity [C]:* the family for each file is these 24 tests (2 + 20 + 2) on the audit index worksheet. Holm's procedure is applied at family-wise α = 0.05 (convention: Holm, 1979). Holm is valid under arbitrary dependence among the tests. A pattern indicator is positive only if it survives Holm. The minimum attainable permutation p is about 5×10⁻⁵, which is below the smallest Holm threshold of about 0.0021.

*Error budget:* across 10 files, about 0.5 files are expected to be falsely flagged under the global null. This is accepted because the flag leads only to B, and B files stay in the secondary set.

*Descriptive only:* the same tests on non-index filled worksheets (Holm within worksheet); the longest exactly recurring block within the joint vector. Leaving non-index tests out of classification prevents files with extra worksheets from getting extra chances of being flagged.

### Criterion 5. Confidence characteristics (descriptive only, never used for classification)
- (a) Spearman correlation of confidence with profile position, and the shift in confidence between the two halves.
- (b) Confidence for R answers versus S answers (Mann–Whitney).
- (c) Spearman correlation of the rater's confidence with the leave-one-out mean confidence of the other raters' index worksheets.

R/S agreement with the leave-one-out majority is not computed at all.

*Why:* consensus with other raters is plausibly correlated with accuracy if raters do better than chance. Using it would bring the answer key in indirectly, and it would penalise genuine idiosyncratic judgement. To prevent informal anchoring, criterion 5 output goes into a separate appendix that assessors receive only after their classifications are hashed.

### Criterion 6. Multiple filled worksheets within a file (OBJ fact; SUSP interpretation)
*Fields:* `sheet_inventory.csv` (`n_answer`, `n_conf`, `signed`, `name_field_matches_this_file`, `name_field_matches_other_file`, `sheet_position`) and the responses on each filled worksheet.

*Computation:* for every within-file pair of filled worksheets, on items valid in both: the R/S disagreement proportion d_w and joint (answer, confidence) exact agreement.

*Between-rater reference [P, empirical]:* d_min is the minimum R/S disagreement proportion across pairs of index worksheets from different files. The reference excludes pairs that meet C4 (criterion 7) and excludes pairs with fewer than 20 items valid in both.

*Classification of each within-file pair:*
- **not assessable:** fewer than 20 items valid in both. Described only, with position and extent.
- **identical:** zero disagreements in both columns.
- **near-identical:** 0 < d_w < d_min, or d_w = 0 with confidence disagreements.
- **divergent:** d_w ≥ d_min.

*Meaning:* the template is a shared ten-slot workbook, so a second filled worksheet is not assumed to be a planned repeat. Identical or near-identical worksheets are copies or revisions and raise no concern. A divergent worksheet differs as much as two different people do (another person, a low-consistency re-attempt, an abandoned attempt); the data cannot tell these apart. See L9 on differential detection.

### Criterion 7. Cross-file duplicates and near-duplicates (OBJ for exact identity; otherwise STAT)
*Fields:* responses on all filled worksheets in all files; `file_sha256`.

*Computed for every cross-file pair of filled worksheets:* R/S agreement and Cohen's κ (descriptive only); joint (answer, confidence) exact agreement J; longest common identical joint block B_max (consecutive profiles identical in both columns).

*Accuracy safeguard:* R/S agreement never triggers a flag. Two accurate raters agree more than two inaccurate ones, so an R/S agreement fence could flag the best raters. Unusually low agreement is never flagged either.

*Objective facts (OBJ):* an identical `file_sha256` across two raters' files; or exact identity of two index worksheets' joint vectors on all items valid in either. This counts only if there are at least 20 valid items and at least 2 distinct values in each column. The condition excludes coincidental identity between honest degenerate responders.

*STAT near-duplicate flag:* requires all three of the following.
1. J exceeds Q3 + 3·IQR of J across all cross-file index-worksheet pairs, i.e. Tukey's far-out fence [C] (convention: Tukey, 1977).
2. The binomial upper tail P(X ≥ observed J | n, e_J) < 0.05 after Bonferroni correction for the number of cross-file pairs [P]. Here e_J = Σ_k p_ik·p_jk over the 10 joint categories, using each rater's own marginals.
3. B_max ≥ 10 consecutive profiles [C]. This is a conservative a priori convention. It requires identical R/S and confidence on ten consecutive profiles.

Condition 2 alone is anticonservative (shared item difficulty induces agreement); condition 1 alone is unstable with about 45 pairs; condition 3 targets copying rather than similar judgement.

### Criterion 8. Instruction-sheet annotations (OBJ)
*Field:* `instructions_diff.csv` (`kind`, `text`), together with text found in profile cells (criterion 11) and extra cells.

Each assessor independently codes every item: (a) AI or software used to produce the responses; (b) non-independent completion (colleagues consulted, joint completion, or completion by someone other than the named rater); (c) procedural problem (random answering, not reading, copying, not finishing); (d) neutral/administrative; (e) unclear.

The text is quoted verbatim. Its author is unknown unless the text itself says otherwise.

### Criterion 9. Workbook metadata and provenance (SUSP; descriptive only)
*Fields:* all columns of `workbook_metadata.csv`.

*Recorded:* `created` differing from the template; `modified` outside 13–15 November 2026; `lastModifiedBy_class` = "account not matching any rater"; `lastModifiedBy_hash8` shared across raters' files; unexpected `application`; non-template `sheet_order` or `n_sheets` ≠ 11; `nonstandard_sheets`.

*Rule:* metadata record the last save on some machine, not who answered. Given the undocumented return workflow, re-saving, conversion and shared devices, metadata may be cited as corroboration, but they **never determine, raise or lower a class**, and never support an inference of AI use. The one exception is an identical `file_sha256` (criterion 7).

### Criterion 10. Signature and identification (OBJ)
*Fields:* `signed`, `name_field_matches_this_file`, `name_field_matches_other_file`, `specialty`.

Recorded per worksheet: signed or not; name matching this file's rater; name matching another file's rater. Specialty is an eligibility matter. It is recorded but not classified.

### Criterion 11. Profile-content changes (OBJ)
*Fields:* `profile_content_check.csv`; `n_extra_cells` and `extra_cells` from the inventory.

Each changed cell is classed formatting-only (same value after type/whitespace normalisation), substantive (different clinical value) or annotation (text; coded under criterion 8).

A substantive change means the responses on those profiles were given to altered material.

## 2. Decision rules (deterministic; strongest evidence type decides)

**General principles.**
1. Negligence, non-independence or AI use is never inferred from accuracy, from response patterns alone, or from metadata.
2. No composite score is formed. Indicators are listed, not summed. No validated weighting exists for this item format, and the indicators overlap: degeneracy, runs and autocorrelation all detect related phenomena.
3. Precedence is C over B over A. The class is set by the single strongest criterion met, not by how many criteria are met.
4. Each code must cite file, CSV, field, and row or verbatim text.

**Class C: documented material response-quality failure, or no analysable responses.** At least one of:
- **C1.** An annotation coded 8(a) or 8(b).
- **C2.** An annotation coded 8(c) stating random answering, answering without reading, or copying. "Did not finish" alone is not C2; it falls under B1 or B5.
- **C3.** The audit index worksheet has `name_field_matches_other_file` true, and there is no documentary explanation.
- **C4.** A criterion 7 objective fact: an identical `file_sha256`, or a qualifying exact duplicate joint vector. Both files involved are classed C, because neither can be shown to be the independent original.
- **C5.** No valid R/S answer on any worksheet of the file [D]. This code means "no analysable responses". It is not a finding of carelessness.

**Class B: uncertain reliability or insufficient evidence.** No C criterion is met, and at least one of the following holds:
- **B1.** Incomplete index worksheet [D]: fewer than 100 valid R/S answers, or fewer than 100 valid confidences. INVALID entries count as non-valid.
- **B2.** At least one Holm-surviving pattern test on the index worksheet (criteria 2 and 4), or a degenerate R/S or confidence column (criterion 3).
- **B3.** At least one *divergent* within-file pair involving the index worksheet (criterion 6), with no documentary explanation.
- **B4.** A STAT cross-file near-duplicate flag involving the index worksheet (criterion 7, all three conditions met).
- **B5.** Any of the following:
  - an annotation coded 8(e);
  - an 8(c) annotation that falls short of C2;
  - a substantive profile-content change on the index worksheet (criterion 11);
  - an unsigned index worksheet where `lastModifiedBy_class` ≠ "name matches this rater".
- **B7.** A non-index filled worksheet in the file has `name_field_matches_other_file` true. This documents a shared workbook, but not that the index responses belong to someone else.

(Code B6 from the draft, judged metadata anomalies, was deleted. The codes were not renumbered, to preserve traceability.)

**Class A: no material concern detected.** No B or C criterion is met. Neutral annotations, identical or near-identical copies, not-assessable short second worksheets, formatting-only changes, metadata findings and all descriptive-only outputs are compatible with A.

A means "no concern detected", not "verified reliable".

**Partially completed questionnaire.** A partially completed questionnaire that is otherwise unremarkable is classed **B, with B1 as its only code**. It is never classed C, because missing items document a protocol deviation and not careless answering. It is never classed A, because the design requirement [D] of 100 answers was not met. B1-only files are listed separately in the report.

## 3. Procedure for three independent assessors

3.1 **Inputs.** These frozen criteria; the frozen script's per-file indicator table (criteria 1–4 and 6–11, with p-values, provisional algorithmic codes B1–B4, B7, C3–C5 and the B5 unsigned clause, and evidence citations); read access to the blinded CSVs.

Criterion 5 output is withheld until all three classifications are hashed. No assessor has access to the answer key, accuracy, earlier rater-level results or rater identities.

3.2 **Independent classification.** Without communicating, each assessor verifies the provisional codes against the CSVs, codes annotations (criterion 8) and profile-content changes (criterion 11), and applies section 2. For each file the assessor records the class, the codes, the evidence for each code, and a short justification. Each assessor's set is time-stamped and hashed before anyone sees the others'.

3.3 **Combination rule.** Pre-specified as follows.
1. The final class is the class assigned by at least 2 of the 3 assessors.
2. If all three assessors differ (A, B and C), the final class is B.
3. **C safeguard.** A final C also requires that at least two C-assigning assessors cite the same C code, with the same file and field, and that the third assessor confirms the cited fact exists. Confirming the fact does not mean agreeing with its interpretation. If the safeguard fails, the final class is B.
4. The final codes are those cited by at least 2 assessors.

3.4 **Error correction only.** After the classifications are unblinded, a meeting may correct demonstrable factual errors only, such as a misread field or a script error. Judgements cannot be reopened. Each correction is logged with its reason and its effect on the class.

3.5 **Reporting.** Individual classifications; raw agreement and Fleiss' κ (descriptive, unstable with 10 files); final classes and codes; per-file evidence tables; the list of B1-only files.

## 4. Reliable sets and post hoc sensitivity analysis

4.1 **Definitions.** Both sets are formed from all 10 files.
- **Primary reliable set:** files with final class A.
- **Secondary reliable set:** files with final class A or B.

4.2 **Independence from earlier decisions.** The classification and both sets are defined without reference to the study's earlier inclusion, exclusion or copy-selection decisions. Those decisions neither restrict nor inform the audit. A file the study excluded earlier can enter a reliable set, and a file the study included can be left out.

4.3 **Analysed worksheet.** For each file in a set, the analysed worksheet is the audit index worksheet (0.3). For each file, the report states whether this matches the worksheet the main analysis used. Where a file was used in the main analysis with a different worksheet, the sensitivity analysis is also run with that worksheet for that file. Both versions are reported.

4.4 **Estimand reuse.** The sensitivity analysis reuses the study's existing estimands, models and analysis code unchanged: no new outcomes, covariates, weights or tests; only the set of raters (and, where applicable, the worksheet) changes.

4.5 **Reporting regardless of results.** Both sets are analysed whatever their size. Results are reported alongside the main analysis and labelled post hoc, whatever their direction, magnitude or significance. No further sets, alternative criteria or re-runs are permitted. Results do not feed back into the classification. A non-computable estimand is reported as such, without substitution.

4.6 **Interpretation.** Estimates from the sensitivity analysis are conditional on passing these checks. They are not presented as "corrected" or "true" estimates.

## 5. Limitations

- **L1. No timing data.** Response times and speeding are among the most direct IER indicators (convention: Huang et al., 2012; Meade and Craig, 2012), and they cannot be computed. The 30–40-minute expectation cannot be checked either.
- **L2. No attention checks, instructed-response items, bogus items, reverse-keyed items or item pairs.** Synonym/antonym and even–odd consistency cannot be computed (convention: Curran, 2016). Mahalanobis distance and person-fit are poorly defined for one binary judgement plus one rating per profile.
- **L3. Low information per item.** Chance runs and alternations are frequent, and pattern tests have low power. An absence of flags is weak evidence of quality.
- **L4. Few raters.** With n = 10, the empirical references for criteria 6 and 7 rest on about 45 pairs, and outlier fences are unstable. Under the global null, about 0.5 files are expected to be flagged by criterion 4 by chance.
- **L5. Undeclared proportion and unknown item order.** Extreme proportions and long runs may reflect genuine beliefs or clustering of profile sources.
- **L6. AI-assisted or colleague-assisted completion is essentially undetectable from responses.** Only documentary statements can establish it, so the audit will under-detect it.
- **L7. Metadata are fragile.** Intermediaries' handling, re-saving, conversion, local clocks and the undocumented return workflow all limit inference.
- **L8. No free text and no contact with raters.** The authorship of annotations cannot be verified.
- **L9. Misclassification and differential detection.** The classes describe detectable evidence, not truth, and the sensitivity and specificity of the classifier are unknown. B is deliberately heterogeneous, ranging from one missing rating to a significant pattern. Criterion 6 can flag only raters whose files contain a second filled worksheet. Raters who made a second attempt are therefore exposed to scrutiny that others are not.
- **L10. Residual links to ability.** No criterion uses the answer key. However, joint agreement (confidence may track accuracy), within-file consistency (an accurate rater is necessarily consistent) and completeness (difficulty may cause abandonment) may correlate with rater ability.
- **L11. Selection bias from post hoc exclusion of raters.** Restricting to the primary or secondary set changes the target population, from the clinicians recruited to clinicians whose questionnaires pass these checks. If passing is associated with ability or engagement, estimates in the reliable sets may shift systematically relative to the full sample. That shift reflects the selection, not a removal of error. With n = 10, each exclusion carries large weight, and estimates will be less precise. The audit is post hoc, after earlier study results existed; the criteria were frozen before any questionnaire was examined by authors isolated from the answer key and earlier rater-level results. These implications are reported as limitations and were not, and must not be, used to tune criteria, thresholds or sets.

Conventions cited (author and year only; no numeric threshold depends on them): Holm, 1979; Tukey, 1977; Meade and Craig, 2012; Huang et al., 2012; Curran, 2016; Dunn et al., 2018.
