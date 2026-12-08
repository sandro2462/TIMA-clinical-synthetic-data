[README.md](https://github.com/user-attachments/files/36051246/README.md)
# TIMA | Aggregate Quality Metrics Miss Patient-Level Inconsistencies in Synthetic Clinical Data

**Public-release candidate v1.0.0 (prepared 7 December 2026; not yet published).**

This repository documents a multicohort empirical methodological study of synthetic clinical data. It evaluates patient-level consistency, aggregate fidelity, distinguishability, predictive utility, representativeness and empirical privacy using COVID-19 (238 patients), single-center surgical infective endocarditis (303 patients) and multicenter surgical infective endocarditis (4,820 patients, including 1,225 patients from five held-out centers). It is not a clinical trial or a clinical implementation study.

## Registration and chronology
The SAP was frozen internally on 4 November 2026 according to the study records; its hash was self-recorded later. The proposed public registration is retrospective, after data analysis. Internal hashes and dates do not constitute independent timestamping or prospective preregistration. Read the original plan (privacy-redacted copy), the dated amendments, the chronology audit and the new public deviation summary together. The original, corrected and exploratory results are distinguished in the files.

## Layout and use
- `protocol/`: archived plan and addenda, public deviation summary, and chronology audit.
- `code/tima/`: source scripts; phases 1–3 setup, partitioning and pilot; phase 4 generation; phase 5 fidelity; phase 6 prediction and replication; phase 7 privacy; phase 8 importance and subgroup analysis.
- `code/validation/`: selected validation algorithms and pre-6c-S reference copy.
- `code/realism_quality_audit/`: selected generic response-quality and mixed-model scripts.
- `environment/`: dependency exports and R versions.
- `docs/`: header-only variable inventory and generator settings.
- `results/`: selected whole-cohort/group-level outputs and a primary clinician aggregate extract.
- `reproducibility/`: archived input-file digests, not the files.

Source scripts are archival reference copies, not a turnkey executable package. The original project placed study scripts in its `scripts/` directory, with restricted data and artifacts in separate folders. The public package reorganizes scripts by source; some local paths have been generalized. Consult source headers and the archived plan for inputs and order. The original private files are needed to reproduce results from scratch. No analysis was run for this deposit.

**Do not run the redacted copies as a faithful reproduction without restoring authorized local inputs and the private correction/exclusion configuration.** In particular, two transfer-side redactions in `tima_common.py` and `fase1_setup.py` removed individual record references; running these copies without restoring them is not equivalent to the original analysis. `fase6c_job.py` contains the corrected branch. The pre-edit reference copy is not proven byte-identical to the script executed originally.

## Data governance
This public candidate contains no clinical or synthetic patient records, individual predictions, fold assignments, questionnaires, answer keys, trained models or generators. The full internal deviation log, individual rater-set definitions and overlapping detailed rater summaries are withheld. Selected aggregate tables are included; not all original outputs are released. No formal privacy guarantee is claimed. Release requires PI/data-controller clearance and any relevant institutional permissions.

## Known limits
A complete dictionary of variable definitions, units and coding, including the multicenter data, was not available. The included schema is header-only. The original exact phase-6c script cannot be authenticated against a contemporaneous hash. The realism-profile generation and selection artifacts were unavailable on the study workstation. Some historical result tables and internal validation tools are not in the public package. The original clinical data and generated records are not publicly deposited.

## Citation and permissions
Use the study title and the final published authorship and citation when available. The OSF registration identifier, GitHub release URL and Zenodo DOI must be inserted only after issuance. No license is assigned by this preparation; rights holders must approve the chosen license before public release. The clinical data are not included or licensed.

See `PUBLIC_FILE_PROVENANCE.tsv` and `SHA256SUMS.txt` for the public copy's provenance and integrity. The transfer archive and private originals are not public deposit materials.
