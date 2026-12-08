# 11. Protocol Chronology (Investigation J)

Validation of TIMA (NEJM AI submission), 6 December 2026. This is an exploratory audit under `00_VALIDATION_ANALYSIS_PLAN.md`. It is read-only on `~/TIMA_NEJMAI/`.

Scripts: `scripts/J_mtime_ranges.py`, `scripts/J_hash_check.py`, `scripts/J_build_tables.py`.
Outputs: `results/J_chronology/timeline.csv` (44 events), `table_S2_check.csv` (20 rows), `hash_check.csv`, `mtime_ranges_by_dir.csv`, `MANIFEST.csv`.

## 0. What the evidence can and cannot show

- **A SHA-256 hash is not a timestamp.** A hash shows that a file is identical to the file that was hashed. It does not show when that file existed. A hash proves "frozen before X" only if a party the authors do not control recorded it before X. Here every hash was recorded by the study team, in files on the study workstation (`DEVIAZIONI.md`, `AMBIENTE_E_IMPLEMENTAZIONI.md`, the SAP docx).
- **File mtimes, zip entry dates and Windows timestamps can be changed**, and copying a file can preserve or reset them.
- **Logs only corroborate.** The logging code writes the timestamps in `logs/*.log`. These logs are internally consistent and agree with the mtimes, but they are not independent proof.
- No claim that something was "recorded before results" can therefore be proved from this material. It can only be found consistent or inconsistent with the logs and mtimes.

## 1. Public preregistration

**There is none.** I searched the following for osf.io, OSF, ClinicalTrials, NCT, PROSPERO, AsPredicted, Zenodo, "registration" and "preregist*":
- the project tree, excluding the bulk data folders;
- `work/manuscript.md` and `work/supplement.md`;
- the SAP docx.

No registry identifier, DOI or external time-stamped deposit was found. The manuscript calls the study "preregistered" in three places: Abstract Methods (twice, including a "preregistered replication") and the Introduction (line 37). What exists is an internally frozen plan plus addenda, whose hashes were self-recorded in a local log. The manuscript also says code and hashes "will be deposited on GitHub and archived on Zenodo", which is in the future. **"Preregistered" is not supported.** Accurate wording would be "prespecified in an internally frozen statistical analysis plan and addenda (hashes in the deviations log)".

## 2. Hash verification

All recorded hashes match the current files (`hash_check.csv`: 17/17 match).

| File | Recorded where and when | Match |
|---|---|---|
| `PIANO_ANALISI_TIMA.md` (f9847ea3…) | First written on **17 Nov** (`AMBIENTE_E_IMPLEMENTAZIONI.md` §4, which itself says the plan hash "was never recorded" before then), and in the SAP docx | yes |
| `ADDENDUM_FASE_6B.md` (8c1d1faa…) | DEVIAZIONI, 10 Nov | yes |
| `ADDENDUM_FASE_6C.md` (64f5655c…) | DEVIAZIONI, 13 Nov | yes |
| `ADDENDUM_FASE_6CS.md` (a4e2e723…) | DEVIAZIONI, 6 Dec | yes |
| SALSANO.xlsx, NOTE_IMPUTAZIONE.txt, the 3 CSVs in `SHA256SUMS_INPUT.txt`, the fold files (hashes logged in `fase2.log` at 18:40:41 on 4 Nov) | as listed | yes |
| Validation plan (bbfac7ec…) | DEVIAZIONI, 6 Dec 18:58 | yes |

The plan has extra corroboration from outside the project, all with the same hash:
- `Desktop/GIANMARCONEJMAI/TIMA_NEJMAI.zip`, whose internal zip entry date is 4 Nov 18:30:10;
- Desktop copies with mtimes of 4 Nov 18:33 and 22:13.

The SAP docx also mentions "a copy in a Claude project at 21:12 UTC on 4 Nov". This cannot be checked here, and 21:12 UTC is after the pilot started (18:53 CET).

**Has the deviation log been rewritten?** `DEVIAZIONI.md` was modified today at 18:58. Its last entry (line 630) registers this validation plan, which accounts for that mtime. A copy saved on 18 Nov at 04:16 (`Desktop/GIANMARCONEJMAI/PAPER/DEVIAZIONI.md`, 567 lines) is **byte-identical to the first 567 lines** of the current log. Entries up to 18 Nov were therefore not edited after that copy was made. This is corroboration, not proof. **There is no entry at all between 18 Nov and 6 Dec.**

## 3. Timeline

All times are CET. Each event is classified as one of six types: (1) public preregistration, (2) internally frozen protocol, (3) prespecified analysis, (4) amendment before computation, (5) amendment after preliminary results, (6) retrospective exploratory analysis. The full table with evidence types is in `timeline.csv`.

| Date-time | Event | Evidence (type) | Class |
|---|---|---|---|
| 4 Nov 18:30–18:36 | Plan v1.0 packed in a zip (18:30); plan file last modified (18:36) | zip entry date, mtime, hash | (2) |
| 4 Nov 18:40 | Setup; folds created; fold hashes logged | log | (3) |
| 4 Nov 18:53–22:36 | Pilot: CTGAN, split r1f1, epochs 1000/3000/10,000/30,000, 5 arms. Only tuning timings were stored, no test AUC | log, `pilota_tabella.csv` | (3) for the procedure; the selection rule was not prespecified |
| 4 Nov, evening | Changes after the pilot: G14 added; seeds cut from 3 to 1; tuning grids fixed; epochs set at 30,000 after a privacy check | DEVIAZIONI, self-dated | (4) informed by pilot synthetic data, without outcome |
| 4 Nov 22:47 → 9 Nov 08:35 | Phase 4: generation | log | (3) |
| 9 Nov 11:44–12:33 | Phase 5 (fidelity) | log | (3) |
| 9 Nov, after phase 5 | Bivariate fidelity measure switched to the common pair set; unpenalised logit comparison dropped; rule set that files with <10 deaths count as failures | DEVIAZIONI | (5) and (4) |
| 9 Nov 12:53–21:48 | Phase 6 (primary analysis) | log | (3) |
| 9 Nov 21:54–21:55 | Bootstrap CI defect found and corrected after the first CIs were seen | mtimes of `t3_*` | (5) |
| 9 Nov 21:58 | REPORT_FASE_6: H1 not confirmed; no mention of a filter | mtime | – |
| 9 Nov 22:06–22:10 | Post hoc filter on the saved G0/G-cur synthetic files | mtimes, self-dated report | (6) |
| 10 Nov 04:54 / 05:01 | Addendum 6b frozen (hash recorded); 6b launched 7 minutes later | mtime, hash, log | (5), frozen before its own computation |
| 11 Nov | S1/S2 registered, after inspecting the G-raw coefficients; run 11 Nov 21:56 → 12 Nov 19:15 | DEVIAZIONI, log | (6), registered before computation |
| 13 Nov 08:14 | Addendum 6c frozen; it cites the 6b and S1 results | mtime, hash | (5), frozen before computation on a new cohort |
| 13 Nov 08:18 | Centre split made (seed 20261113), before generation | mtime | (3) |
| 13–15 Nov | Realism test administered at the congress | self-reported | deviation |
| 15 Nov | Harmonisation decisions; 92 exclusions; ACCESSO domain of rule A adapted | DEVIAZIONI | (4) |
| 15 Nov 19:48–22:59 | 6c run and report: H1c +0.008 | log, mtime | (3), confirmatory |
| 17 Nov | Plan hash written for the first time; EuroSCORE fraction scale found in centre TV; SAP docx translation | mtime, self-dated | retrospective record; post hoc check |
| 18 Nov | glmer adopted for the realism test; realism design deviation registered **after administration** | DEVIAZIONI | (5)-type: after data collection |
| 18 Nov → 6 Dec | **No log entries** | absence | – |
| 29 Nov → 4 Dec 10:19 | Rater workbooks last modified 29 Nov–4 Dec 09:45; zip of workbooks 4 Dec 09:46; answer key last modified 4 Dec 10:19 | zip entry dates, mtime | not verifiable |
| 6 Dec 12:36 | Count of coherence-only violations in M0 (44.0%) computed for the first time | mtime | (6) |
| 6 Dec 12:44–12:53 | Phase 8 decisions recorded, then run | DEVIAZIONI, log | (4) |
| 6 Dec 13:02 / 13:12 / 13:25 | 6c-S: scale table (13:02); addendum frozen, hash recorded (13:12); run 13:25–16:40 | mtime, hash, log | (5) (sensitivity), frozen before its own computation |
| 6 Dec 18:58 | Validation plan registered in DEVIAZIONI | mtime, hash | administrative |

## 4. The specific items

- **Protocol freeze, 4 Nov.** The evidence agrees that the plan was fixed before any generation: the zip entry date (18:30) and the plan mtime (18:36) both precede the first generation (pilot, 18:53). The plan hash was not recorded until 17 Nov. The original plan's §0 is titled "ISTRUZIONI PER CLAUDE CODE", i.e. instructions to an AI coding agent. The English SAP renames it "Operating Rules for the Analysis". Its own "note per Sandro (da togliere)" says the tool name was removed, yet the SAP calls itself a "faithful translation". This bears on the AI-use disclosure.
- **Pilot and choice of CTGAN epochs.** The epoch grid (1000–30,000) was prespecified (§5), but the plan gave no rule for choosing among the values. The maximum, 30,000, was chosen. Part of the reasoning (REPORT_FASI_1-3) was that "at 10,000, G-TIMA is still below G-cur (0.879 vs 0.895), at 30,000 it is above". So the choice used a fidelity endpoint that compares the study arms, though no outcome AUC was used: the pilot scored inner-CV AUC for timing only and stored no test AUC.
- **G14.** Added on the evening of 4 Nov, after the pilot showed 78/1210 G-TIMA records (6.45%) violating R2, and before phase 4 (22:47). Classification (4). It was not in plan v1.0, which lists G1–G13.
- **Seeds, 3 → 1.** Plan §11 forbade reducing the primary analysis without PI approval. The approval is logged on 4 Nov, before phase 4. Classification (4). Consistent with Table S2.
- **Post-generation filter.** Created after the primary result: REPORT_FASE_6 at 21:58, then the filter outputs from 22:06. It is correctly labelled post hoc. Every later "confirmatory" test of the filter (6b, 6c) was designed after seeing results from the same project. 6b uses the same patients; 6c uses a different cohort from the same registry, which the addendum says the PI had already used in earlier CTGAN/TSTR work.
- **Addendum 6b.** Frozen 7 minutes before launch (04:54 vs 05:01). The G2 text correction was confirmed after launch, but the analysis did not change.
- **Addendum 6c.** Written after 6b failed (H1b not confirmed, 11 Nov) and after S1/S2 (12–13 Nov). It drops ADD_EUROSCORE and distanza_in_gg because of S1. Frozen roughly 2.5 days before generation. Rule A was later adapted for ACCESSO (15 Nov, before launch), which changes a frozen rule.
- **Addendum 6c-S.** Frozen before its computation (13:12 vs 13:25). It is a reaction to a data error found 17 Nov, two days after the confirmatory result was known, and it was frozen on 6 Dec. Classification (5), sensitivity. Also, `scripts/fase6c_job.py` was edited on 6 Dec at 13:12:24 to add the 6c-S switch. The code exactly as run for the confirmatory 6c (15 Nov) is no longer kept separately, and the project has no version control.
- **Realism test.** The plan prespecified 3×60 profiles per cohort and at least 5 raters (§10), and "phase 9" was never approved (DEVIAZIONI, 15 Nov and 6 Dec). The test was nonetheless administered on 13–15 Nov, and the deviation was registered on 18 Nov, after administration.
  - The glmer entry of 18 Nov says the choice was made "before collecting or reading any real response". But the responses had already been collected, so only "before reading" can be correct.
  - The descriptive analysis proposals of 18 Nov (bootstrap with 5000 resamples, seed 20261120) were never logged as decided. The supplement reports 2000 replicates.
  - The supplement's claims that analysis rules were "fixed on 4 Dec" with "SHA-256 hashes recorded" have **no record in the project**.
  - The profiles, the generation script and the log are absent from the project.
- **Other deviations logged but missing from Table S2** (each is in DEVIAZIONI):
  - G-raw indicator columns treated as categorical, with MICE on 4 continuous variables only (4 Nov);
  - the rule that files with <10 deaths count as generator failures (9 Nov; Table S10 reports it, Table S2 does not);
  - the main fidelity measure switched to common-set pair trends (9 Nov), while the manuscript headlines the SDV quality score;
  - Holm adjustment within H5;
  - the multicentre MICE seed;
  - TRSTR not run in 6c;
  - the ACCESSO domain adapted in rule A (15 Nov);
  - a number of choices still marked "in attesa di conferma" (phase 6 implementation, bootstrap correction, test direction, Table 1 and figure choices) with no later confirmation entry.

## 5. Table S2 "Recorded" column against the evidence

Of the 20 rows (`table_S2_check.csv`):

| Status | Count | Rows |
|---|---|---|
| Consistent | 13 | – |
| Partially consistent | 2 | exploratory filter: run and logged 9 Nov, not "Nov 10 and 13"; off-workstation profiles: the reason "workstation occupied by the replication" is not in the log |
| Inconsistent | 1 | "multicentre violations reported separately, Nov 18": no 18 Nov entry; domain counts date from 17 Nov and the coherence-only counts used in the text from 6 Dec 12:36 |
| Not verifiable | 4 | constraint mechanism "Nov 18"; free text not collected "Dec 4"; one copy per rater/rater exclusion "Dec 4"; impossible vs real "Dec 4" |

Several rows marked consistent were nevertheless decided after results were seen: the bootstrap correction, two-sided P values, rejection by outcome, the logistic coefficients, and 6c-S. Their dates are right, but they do not support the general statements below.

- Manuscript line 43: "Hashes and deviations were logged before results were examined".
- Supplement §1.11: "all deviations were recorded … before the corresponding results were examined, except where stated".
- SAP Part 5: "Every deviation was recorded … before the corresponding results were examined".

These statements are contradicted by:
- the plan hash, which was not recorded until 17 Nov;
- Table S2's own "after the results" rows;
- the realism deviation, registered after administration;
- the post-result amendments listed above.

The SAP docx (17 Nov 19:37) is an unfinished draft:
- it has placeholders ("da verificare", "data", "motivo", "decisione");
- it ends with an internal note marked "da togliere" (to be removed);
- it does not cover addendum 3 (6c-S).

## 6. Conclusions

1. There is no public preregistration. "Preregistered" should be replaced with "prespecified in an internally frozen protocol".
2. The order of plan → pilot → generation → primary analysis → post hoc filter → addendum 6b → 6b → S1/S2 → addendum 6c → 6c → scale check → addendum 6c-S → 6c-S is consistent across logs, mtimes, self-dated entries and hashes. Every hash matches. No sign was found that entries up to 18 Nov were rewritten.
3. The filter hypothesis is post hoc. 6b and 6c are prespecified tests of it, frozen before their own computation. 6c-S is a post-result sensitivity analysis.
4. The realism test departed from the plan before its deviation was registered. Its 4 Dec analysis rules cannot be verified from project records.
5. The blanket statements that deviations were logged before results were examined should be corrected.

Out of scope, passed on to other investigations: the 4 Nov entry and the 6c notes say that G-TIMA and M1 do not learn N_VALVOLE_COINVOLTE, IE_MULTIVALVOLARE and SEDE_IE, which are derived after sampling (M1 learns 58 columns). Supplement §1.4 says that with constraints "the generator learned the complete set of curated columns, including the 14 columns that can be derived". To be checked by Investigation A or E.
