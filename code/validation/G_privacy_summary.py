"""Investigation G: aggregate per-unit privacy metrics into summary tables and figures (aggregated data only)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("/path/to/researcher_home/TIMA_NEJMAI_COMPUTATIONAL_VALIDATION")
RES = OUT / "results" / "G_privacy"
FIG = OUT / "diagnostic_figures"
d = pd.read_csv(RES / "G_per_unit_metrics.csv")
m = d[~d.set.str.contains(r"P\(acc<rej\)")].copy()
er = d[d.set.str.contains(r"P\(acc<rej\)")].copy()

# 1. summary by study x schema x set
MET = ["DCR_syn_median", "DCR_syn_p5", "DCR_syn_p1", "DCR_syn_min", "DCR_ref_median", "DCR_ref_p5", "DCR_ref_p1",
       "ratio_medians", "NNDR_syn_median", "NNDR_ref_median", "share_below_ref_p1", "share_below_ref_p5", "MIA_AUC"]
K = ["study", "schema", "set"]
g = m.groupby(K, sort=False)
t = g.size().rename("units").to_frame()
t["n_syn_mean"] = g.n_syn.mean()
for c in MET:
    a = g[c].agg(["mean", "median", "min", "max"])
    a.columns = [f"{c}_{x}" for x in a.columns]
    t = t.join(a)
t["units_with_copies"] = g.exact_copies.apply(lambda s: int((s > 0).sum()))
t["copies_total"] = g.exact_copies.sum()
t["syn_rows_total"] = g.n_syn.sum()
t["near_copies_lt_1col_total"] = g.near_copies_lt_1col.sum()
t["share_near_copies_lt_1col_mean"] = g.share_near_copies_lt_1col.mean()
t["units_with_near_copies"] = g.near_copies_lt_1col.apply(lambda s: int((s > 0).sum()))
t["ref_near_copies_lt_1col_total"] = g.ref_near_copies_lt_1col.sum()
for c in ["crit_b_p5", "crit_c_ratio"]:
    t[f"units_{c}"] = g[c].sum().astype(int)
t.reset_index().to_csv(RES / "G_summary_by_set.csv", index=False)

# 2. paired differences within unit
PAIRS = {"6b_covid": [("filtered", "unfiltered_5x"), ("filtered_eq", "unfiltered_5x_eq"),
                      ("accepted_10x", "rejected_10x"), ("accepted_10x_eq", "rejected_10x_eq")],
         "6b_giroc": [("filtered", "unfiltered_5x"), ("filtered_eq", "unfiltered_5x_eq"),
                      ("accepted_10x", "rejected_10x"), ("accepted_10x_eq", "rejected_10x_eq"),
                      ("filtered", "phase4_G-TIMA_5x"), ("filtered", "phase4_G-cur_5x"),
                      ("phase4_G-TIMA_5x", "phase4_G-cur_5x")],
         "fase6c": [("M0-filt_eq", "M0_unfiltered_5x_eq"), ("M0-filt", "M0_unfiltered_5x"),
                    ("M0-filt_eq", "M1_5x_eq"), ("M1_5x_eq", "M0_unfiltered_5x_eq"),
                    ("M0_accepted_10x_eq", "M0_rejected_10x_eq"), ("M1_draws_accepted_eq", "M1_draws_rejected_eq")]}
PAIRS["fase6cs"] = PAIRS["fase6c"]
pr = []
for study, pairs in PAIRS.items():
    for sch in m[m.study == study].schema.unique():
        x = m[(m.study == study) & (m.schema == sch)].set_index(["unit", "set"])
        for a, b in pairs:
            A, B = x.xs(a, level="set"), x.xs(b, level="set")
            for c in ["DCR_syn_median", "DCR_syn_p5", "ratio_medians", "share_below_ref_p5", "share_below_ref_p1",
                      "MIA_AUC", "NNDR_syn_median", "exact_copies", "share_near_copies_lt_1col"]:
                dd = (A[c] - B[c]).dropna()
                pr.append(dict(study=study, schema=sch, set_A=a, set_B=b, metric=c, units=len(dd),
                               mean_A=A[c].mean(), mean_B=B[c].mean(), mean_diff_A_minus_B=dd.mean(),
                               median_diff=dd.median(), min_diff=dd.min(), max_diff=dd.max(),
                               units_A_lower=int((dd < 0).sum()), units_A_higher=int((dd > 0).sum())))
pd.DataFrame(pr).to_csv(RES / "G_paired_differences.csv", index=False)

# 3. accepted vs rejected effect size
e = er.groupby(["study", "schema", "set"]).agg(units=("unit", "size"), P_acc_closer_mean=("P_acc_closer", "mean"),
                                                P_acc_closer_min=("P_acc_closer", "min"),
                                                P_acc_closer_max=("P_acc_closer", "max"),
                                                DCR_acc_median_mean=("DCR_acc_median", "mean"),
                                                DCR_rej_median_mean=("DCR_rej_median", "mean"),
                                                units_acc_closer=("P_acc_closer", lambda s: int((s > 0.5).sum())))
e.reset_index().to_csv(RES / "G_rejected_vs_accepted.csv", index=False)

# 4. phenotypes, 6c per-seed aggregated
p = pd.read_csv(RES / "G_rare_phenotypes_per_unit.csv")
p6 = p[p.study.str.startswith("fase6c")]
pa = p6.groupby(["study", "schema", "set", "phenotype"]).agg(
    seeds=("unit", "size"), n_syn_total_mean=("n_syn_total", "mean"), n_syn_pheno_mean=("n_syn_pheno", "mean"),
    n_train_pheno=("n_train_pheno", "first"), n_test_pheno=("n_test_pheno", "first"),
    DCR_syn_pheno_median_mean=("DCR_syn_pheno_median", "mean"), DCR_ref_pheno_median=("DCR_ref_pheno_median", "first"),
    share_below_ref_p5_mean=("share_syn_pheno_below_ref_p5", "mean"), copies=("exact_copies_pheno", "sum"), near_copies=("near_copies_pheno", "sum"),
    MIA_AUC_pheno_mean=("MIA_AUC_pheno", "mean"), MIA_AUC_pheno_min=("MIA_AUC_pheno", "min"),
    MIA_AUC_pheno_max=("MIA_AUC_pheno", "max"))
pa.reset_index().to_csv(RES / "G_rare_phenotypes_6c_by_seed_summary.csv", index=False)

# ------------------------------------------------------------------ figures
COL = {"reference": "#555555", "unfiltered": "#257de0", "filtered": "#f47230", "rejected": "#00b894", "M1": "#f2a600",
       "phase4_G-TIMA": "#6a4ce2"}
h = pd.read_csv(RES / "G_dcr_histograms_pooled.csv")
PANELS = [("6b_covid", "a_all", "Covid-19 replication (6b), 50 splits",
           [("reference", "reference"), ("unfiltered_5x", "unfiltered"), ("filtered", "filtered"), ("rejected_10x", "rejected")]),
          ("6b_giroc", "b_noTECH", "Single-centre endocarditis (6b), 50 splits",
           [("reference", "reference"), ("unfiltered_5x", "unfiltered"), ("filtered", "filtered"), ("rejected_10x", "rejected"),
            ("phase4_G-TIMA_5x", "phase4_G-TIMA")]),
          ("fase6c", "base49", "Multicentre 6c, 5 seeds (base columns)",
           [("reference", "reference"), ("M0_unfiltered_5x", "unfiltered"), ("M0-filt", "filtered"),
            ("M0_rejected_10x", "rejected"), ("M1_5x", "M1")]),
          ("fase6cs", "base49", "Multicentre 6c-S, 5 seeds (base columns)",
           [("reference", "reference"), ("M0_unfiltered_5x", "unfiltered"), ("M0-filt", "filtered"),
            ("M0_rejected_10x", "rejected"), ("M1_5x", "M1")])]
LAB = {"reference": "Real test to training (reference)", "unfiltered": "Unfiltered (first 5n)", "filtered": "Filtered",
       "rejected": "Rejected by filter (10x)", "M1": "M1 (constraints)", "phase4_G-TIMA": "Phase-4 G-TIMA (constraints)"}
fig, axs = plt.subplots(2, 2, figsize=(11, 8))
for ax, (st, sch, title, sets) in zip(axs.flat, PANELS):
    for s, k in sets:
        x = h[(h.study == st) & (h.schema == sch) & (h.set == s)]
        if x.empty:
            continue
        cdf = x["count"].cumsum() / x["count"].sum()
        ax.plot(x.bin_hi, cdf, color=COL[k], lw=2, ls="--" if k == "reference" else "-", label=LAB[k])
    ax.set_xlim(0, 0.25)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("DCR (Gower distance to closest training record)")
    ax.set_ylabel("Cumulative proportion (pooled)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.suptitle("Investigation G: DCR distributions after filtering (pooled over units; 0.005 bins)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "G_dcr_ecdf_filtered_unfiltered_rejected.png", dpi=150)
plt.close(fig)

# MIA AUC per unit at equal size
SETS2 = [("6b_covid", "a_all", ["unfiltered_5x_eq", "filtered_eq", "rejected_10x_eq"]),
         ("6b_giroc", "b_noTECH", ["unfiltered_5x_eq", "filtered_eq", "rejected_10x_eq", "phase4_G-TIMA_5x"]),
         ("fase6c", "base49", ["M0_unfiltered_5x_eq", "M0-filt_eq", "M0_rejected_10x_eq", "M1_5x_eq"]),
         ("fase6cs", "base49", ["M0_unfiltered_5x_eq", "M0-filt_eq", "M0_rejected_10x_eq", "M1_5x_eq"])]
KEYC = lambda s: ("rejected" if "rejected" in s else "unfiltered" if "unfiltered" in s else "filtered" if "filt" in s else "M1" if s.startswith("M1")
                  else "phase4_G-TIMA" if "phase4" in s else "unfiltered")
fig, axs = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
rng = np.random.default_rng(1)
for ax, (st, sch, sets) in zip(axs, SETS2):
    for i, s in enumerate(sets):
        y = m[(m.study == st) & (m.schema == sch) & (m.set == s)].MIA_AUC.values
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=14, color=COL[KEYC(s)], alpha=0.7)
        ax.hlines(np.mean(y), i - 0.3, i + 0.3, color="#191919", lw=2)
    ax.axhline(0.5, color="#999999", lw=1, ls=":")
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([LAB[KEYC(s)].split(" (")[0] for s in sets], rotation=30, ha="right", fontsize=8)
    ax.set_title({"6b_covid": "Covid 6b", "6b_giroc": "Endocarditis 6b", "fase6c": "6c", "fase6cs": "6c-S"}[st], fontsize=10)
    ax.grid(alpha=0.25, axis="y")
axs[0].set_ylabel("Distance-based MIA AUC (equal-size sets)")
fig.suptitle("Membership-inference AUC per split/seed (bar = mean; dotted = 0.5)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG / "G_mia_auc_per_unit.png", dpi=150)
plt.close(fig)
print("summary written")
