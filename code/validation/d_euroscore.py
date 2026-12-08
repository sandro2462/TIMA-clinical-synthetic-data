"""Investigation D: logistic EuroSCORE scale error (6c vs 6c-S). Sensitivity/exploratory, read-only on the project.
Outputs: results/D_euroscore/*.csv (aggregated only), diagnostic_figures/D_*.png.
Patient-level comparisons stay in memory; nothing patient-level is written.
"""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from cdh_common import ROOT, VAL, SEEDS, MODELS, load_phase, auc, manifest   # noqa: E402
from synth_rules import viol                                                 # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from fase6c_armonizza import armonizza                                       # noqa: E402  (pure function, no writes)

OUT = VAL / "results" / "D_euroscore"
OUT.mkdir(parents=True, exist_ok=True)
FIG = VAL / "diagnostic_figures"
G = ROOT / "02_generazione"
PH = {"6c": "fase6c", "6c-S": "fase6cs"}
FRAC = ["TV", "Molinette - Torino"]

# ------------------------------------------------------------------ 1. raw (pre-imputation) values by centre
h, *_ = armonizza()
sp = pd.read_csv(G / "fase6c/preparazione/split_pazienti.csv").set_index("PAZ_ID")
h = h.set_index("PAZ_ID", drop=False)
h["CENTRO"] = sp.loc[h.index, "CENTRO"].astype(str).str.strip().values
h["GRUPPO"] = sp.loc[h.index, "GRUPPO"].values
raw = h.LOGISTIC_EUROSCORE
rows = []
for (g, c), d in h.groupby(["GRUPPO", "CENTRO"]):
    v = d.LOGISTIC_EUROSCORE.dropna()
    rows.append(dict(group=g, centre=c, patients=len(d), observed=len(v), missing=int(d.LOGISTIC_EUROSCORE.isna().sum()),
                     median=v.median() if len(v) else np.nan, q1=v.quantile(.25) if len(v) else np.nan,
                     q3=v.quantile(.75) if len(v) else np.nan, min=v.min() if len(v) else np.nan,
                     n_lt1=int((v < 1).sum()), n_lt07=int((v < 0.7).sum()), n_gt79=int((v > 79).sum()),
                     pct_lt1=100 * (v < 1).mean() if len(v) else np.nan))
T1 = pd.DataFrame(rows)
T1.to_csv(OUT / "D1_raw_euroscore_by_centre.csv", index=False)

# ------------------------------------------------------------------ 2. consistency of the correction (dev and test pkl)
cons = []
for part in ["sviluppo", "test"]:
    a = pd.read_pickle(G / "fase6c/dati" / f"{part}.pkl").set_index("PAZ_ID")
    b = pd.read_pickle(G / "fase6cs/dati" / f"{part}.pkl").set_index("PAZ_ID")
    assert (a.index == b.index).all()
    other_cols = [c for c in a.columns if c not in ("FE", "LOGISTIC_EUROSCORE") and not a[c].equals(b[c])]
    cen = h.loc[a.index, "CENTRO"].values
    r0 = raw.loc[a.index].values
    miss = np.isnan(r0)
    frac = np.isin(cen, FRAC) & ~miss & (r0 < 1)
    obs_other = ~miss & ~frac
    ea, eb = a.LOGISTIC_EUROSCORE.values, b.LOGISTIC_EUROSCORE.values
    cons.append(dict(
        set=part, n=len(a), other_columns_differing=";".join(other_cols) or "none",
        rescaled_values=int(frac.sum()),
        rescaled_6c_equals_round2_raw=bool(np.allclose(ea[frac], np.round(r0[frac], 2))),
        rescaled_6cS_equals_round2_raw_x100=bool(np.allclose(eb[frac], np.round(r0[frac] * 100, 2))),
        distinct_values_6c_rescaled_patients=int(len(np.unique(ea[frac]))),
        distinct_values_6cS_rescaled_patients=int(len(np.unique(eb[frac]))),
        observed_unchanged_identical=bool(np.allclose(ea[obs_other], eb[obs_other])),
        observed_unchanged_n=int(obs_other.sum()),
        imputed_n=int(miss.sum()), imputed_changed=int((np.abs(ea[miss] - eb[miss]) > 1e-9).sum()),
        imputed_6c_median=np.median(ea[miss]), imputed_6cS_median=np.median(eb[miss]),
        imputed_6c_lt07=int((ea[miss] < 0.7).sum()), imputed_6cS_lt07=int((eb[miss] < 0.7).sum()),
        FE_values_changed=int((a.FE != b.FE).sum()),
        all_values_lt07_6c=int((ea < 0.7).sum()), all_values_lt07_6cS=int((eb < 0.7).sum())))
    # imputed values by centre
    for c in pd.unique(cen):
        m = (cen == c) & miss
        if m.sum():
            cons.append(dict(set=f"{part} imputed, centre {c}", n=int(m.sum()), imputed_6c_median=np.median(ea[m]),
                             imputed_6cS_median=np.median(eb[m]), imputed_6c_lt07=int((ea[m] < 0.7).sum()),
                             imputed_6cS_lt07=int((eb[m] < 0.7).sum())))
pd.DataFrame(cons).to_csv(OUT / "D2_correction_consistency.csv", index=False)

# ------------------------------------------------------------------ 3. synthetic EuroSCORE distribution, filter removals
syn = []
for ph, fd in PH.items():
    dev = pd.read_pickle(G / fd / "dati/sviluppo.pkl")
    n = len(dev)
    e, yv = dev.LOGISTIC_EUROSCORE, dev.DECESSO_EARLY
    syn.append(dict(phase=ph, arm="real development", seed="", rows=n, mortality_pct=100 * yv.mean(),
                    es_median=e.median(), es_sd=e.std(), pct_lt07=100 * (e < 0.7).mean(), pct_gt79=100 * (e > 79).mean(),
                    mort_lt07_pct=100 * yv[e < 0.7].mean() if (e < 0.7).any() else np.nan,
                    mort_gt79_pct=100 * yv[e > 79].mean() if (e > 79).any() else np.nan,
                    mort_mid_pct=100 * yv[(e >= 0.7) & (e <= 79)].mean(),
                    spearman_es_death=stats.spearmanr(e, yv)[0]))
    for s in SEEDS:
        s10 = pd.read_pickle(G / fd / f"CTGAN/M0/s{s}/syn_10x_nonfiltrato.pkl")
        V = viol(s10, dev)
        bad = V.any(axis=1).values
        acc_idx = np.where(~bad)[0][:5 * n]
        K = acc_idx[-1] + 1 if len(acc_idx) == 5 * n else len(s10)     # rows of the 10x scanned to fill M0-filt
        scanned = np.arange(K)
        removed = scanned[bad[:K]]
        es10, y10 = s10.LOGISTIC_EUROSCORE.values, s10.DECESSO_EARLY.astype(int).values
        es_out = (es10 < 0.7) | (es10 > 79)
        others = V.drop(columns="A").any(axis=1).values
        a_nonES = V["A"].values & ~es_out             # A violated by something other than EuroSCORE
        es_only = es_out & ~others & ~a_nonES
        for arm, frame in [("M0", s10.iloc[:5 * n]), ("M0-filt", s10.iloc[acc_idx]),
                           ("M1", pd.read_pickle(G / fd / f"CTGAN/M1/s{s}/syn_5x.pkl"))]:
            ee, yy = frame.LOGISTIC_EUROSCORE, frame.DECESSO_EARLY.astype(int)
            syn.append(dict(phase=ph, arm=arm, seed=s, rows=len(frame), mortality_pct=100 * yy.mean(),
                            es_median=ee.median(), es_sd=ee.std(), pct_lt07=100 * (ee < 0.7).mean(),
                            pct_gt79=100 * (ee > 79).mean(),
                            mort_lt07_pct=100 * yy[ee < 0.7].mean() if (ee < 0.7).any() else np.nan,
                            mort_gt79_pct=100 * yy[ee > 79].mean() if (ee > 79).any() else np.nan,
                            mort_mid_pct=100 * yy[(ee >= 0.7) & (ee <= 79)].mean(),
                            spearman_es_death=stats.spearmanr(ee, yy)[0]))
        syn[-3].update(dict(
            scanned_10x_rows=K, removed_rows=len(removed),
            removed_pct_of_scanned=100 * len(removed) / K,
            removed_mortality_pct=100 * y10[removed].mean(), kept_mortality_pct=100 * y10[acc_idx].mean(),
            removed_share_es_lt07_pct=100 * (es10[removed] < 0.7).mean(),
            removed_share_es_gt79_pct=100 * (es10[removed] > 79).mean(),
            removed_share_es_only_pct=100 * es_only[removed].mean(),
            removed_es_lt07_mortality_pct=100 * y10[removed][es10[removed] < 0.7].mean() if (es10[removed] < 0.7).any() else np.nan,
            removed_es_gt79_mortality_pct=100 * y10[removed][es10[removed] > 79].mean() if (es10[removed] > 79).any() else np.nan))
S = pd.DataFrame(syn)
S.to_csv(OUT / "D3_synthetic_euroscore_and_filter.csv", index=False)

# ------------------------------------------------------------------ 4. EuroSCORE coefficient in LR models
coef = []
for ph, fd in PH.items():
    dev = pd.read_pickle(G / fd / "dati/sviluppo.pkl")
    for arm in ["TRTR", "M0", "M0-filt", "M1"]:
        for s in ([None] if arm == "TRTR" else SEEDS):
            d = ROOT / "04_predizione" / fd / ("TRTR/-/reale" if arm == "TRTR" else f"TSTR/{arm}/s{s}_5x")
            c = pd.read_csv(d / "coef_LR.csv").set_index("termine")
            tr = dev if arm == "TRTR" else pd.read_pickle(G / fd / f"CTGAN/{arm}/s{s}/syn_5x.pkl")
            sd = tr.LOGISTIC_EUROSCORE.std(ddof=0)
            bp = json.load(open(d / "model_LR.json"))["best_params"]
            b = c.loc["cont__LOGISTIC_EUROSCORE", "beta"]
            nz = (c.beta.abs() > 0).sum()
            rank = int((c.beta.abs() >= abs(b)).sum())
            coef.append(dict(phase=ph, arm=arm, seed=s, C=bp["C"], l1_ratio=bp["l1_ratio"], beta_per_SD=b,
                             train_SD_es=sd, beta_per_10_points=10 * b / sd, odds_ratio_per_10_points=np.exp(10 * b / sd),
                             rank_abs_beta=rank, nonzero_terms=int(nz)))
CF = pd.DataFrame(coef)
CF.to_csv(OUT / "D4_lr_euroscore_coefficient.csv", index=False)

# ------------------------------------------------------------------ 5. decomposition of the H1c change
dec = []
DATA = {ph: load_phase(ph) for ph in PH}
for mo in MODELS:
    for s in SEEDS + ["mean"]:
        r = dict(model=mo, seed=s)
        for ph in PH:
            y, ids, cen, PR = DATA[ph]
            ss = SEEDS if s == "mean" else [s]
            for arm in ["M0", "M0-filt", "M1"]:
                r[f"AUC_{arm}_{ph}"] = np.mean([auc(y, PR[(arm, mo, q)]) for q in ss])
            r[f"dH1c_{ph}"] = r[f"AUC_M0-filt_{ph}"] - r[f"AUC_M0_{ph}"]
        r["change_AUC_M0"] = r["AUC_M0_6c-S"] - r["AUC_M0_6c"]
        r["change_AUC_M0-filt"] = r["AUC_M0-filt_6c-S"] - r["AUC_M0-filt_6c"]
        r["change_dH1c"] = r["dH1c_6c-S"] - r["dH1c_6c"]
        dec.append(r)
for mo in ["LR"]:
    y, ids, cen, _ = DATA["6c"]
    for c in sorted(pd.unique(cen)):
        r = dict(model=mo, seed=f"centre {c}")
        for ph in PH:
            y, ids, cen, PR = DATA[ph]
            m = cen == c
            for arm in ["M0", "M0-filt", "M1"]:
                r[f"AUC_{arm}_{ph}"] = np.mean([auc(y[m], PR[(arm, mo, q)][m]) for q in SEEDS])
            r[f"dH1c_{ph}"] = r[f"AUC_M0-filt_{ph}"] - r[f"AUC_M0_{ph}"]
        r["change_AUC_M0"] = r["AUC_M0_6c-S"] - r["AUC_M0_6c"]
        r["change_AUC_M0-filt"] = r["AUC_M0-filt_6c-S"] - r["AUC_M0-filt_6c"]
        r["change_dH1c"] = r["dH1c_6c-S"] - r["dH1c_6c"]
        dec.append(r)
    # TRTR (no generator: pure data effect)
    r = dict(model=mo, seed="TRTR (real data, no generator)")
    for ph in PH:
        y, ids, cen, PR = DATA[ph]
        r[f"AUC_TRTR_{ph}"] = auc(y, PR[("TRTR", mo, None)])
    dec.append(r)
DEC = pd.DataFrame(dec)
DEC.to_csv(OUT / "D5_decomposition_H1c_change.csv", index=False)

# ------------------------------------------------------------------ 6. seed re-roll vs data effect
rr = []
for mo in MODELS:
    for hname, (a, b) in {"H1c": ("M0-filt", "M0"), "H2c": ("M0-filt", "M1")}.items():
        d = {}
        for ph in PH:
            y, ids, cen, PR = DATA[ph]
            d[ph] = np.array([auc(y, PR[(a, mo, s)]) - auc(y, PR[(b, mo, s)]) for s in SEEDS])
        x, z = d["6c"], d["6c-S"]
        diff = z.mean() - x.mean()
        se = np.sqrt(x.var(ddof=1) / 5 + z.var(ddof=1) / 5)
        w = stats.ttest_ind(z, x, equal_var=False)
        allv = np.r_[x, z]
        perm = [allv[list(c)].mean() - np.delete(allv, list(c)).mean() for c in combinations(range(10), 5)]
        p_perm = np.mean(np.abs(perm) >= abs(diff) - 1e-12)
        rr.append(dict(model=mo, comparison=hname, mean_6c=x.mean(), sd_6c=x.std(ddof=1), mean_6cS=z.mean(),
                       sd_6cS=z.std(ddof=1), change=diff, se_change_seed_only=se, change_over_se=diff / se,
                       welch_p=w.pvalue, exact_permutation_p=p_perm, pooled_seed_sd=np.sqrt((x.var(ddof=1) + z.var(ddof=1)) / 2),
                       change_in_pooled_sd_units=diff / np.sqrt((x.var(ddof=1) + z.var(ddof=1)) / 2)))
RR = pd.DataFrame(rr)
RR.to_csv(OUT / "D6_seed_reroll_vs_data_effect.csv", index=False)

# ------------------------------------------------------------------ 7. synthetic prevalence vs dAUC (per seed)
pv = []
for ph, fd in PH.items():
    t5 = pd.read_csv(ROOT / "04_predizione" / fd / "riepilogo/t5_generazione_per_seed.csv").set_index("seed")
    y, ids, cen, PR = DATA[ph]
    for s in SEEDS:
        pv.append(dict(phase=ph, seed=s, M0_prev_pct=t5.loc[s, "M0_prev_5x_pct"], M0filt_prev_pct=t5.loc[s, "M0filt_prev_pct"],
                       filt_minus_M0_prev=t5.loc[s, "M0filt_prev_pct"] - t5.loc[s, "M0_prev_5x_pct"],
                       M0filt_rows=t5.loc[s, "M0filt_righe"], M1_prev_pct=t5.loc[s, "M1_prev_5x_pct"],
                       dH1c_LR=auc(y, PR[("M0-filt", "LR", s)]) - auc(y, PR[("M0", "LR", s)]),
                       dH2c_LR=auc(y, PR[("M0-filt", "LR", s)]) - auc(y, PR[("M1", "LR", s)]),
                       AUC_M0_LR=auc(y, PR[("M0", "LR", s)]), AUC_M0filt_LR=auc(y, PR[("M0-filt", "LR", s)])))
PV = pd.DataFrame(pv)
cor = []
for xcol in ["M0_prev_pct", "filt_minus_M0_prev", "M0filt_rows"]:
    for ycol in ["dH1c_LR", "AUC_M0_LR", "AUC_M0filt_LR"]:
        rho, p = stats.spearmanr(PV[xcol], PV[ycol])
        cor.append(dict(x=xcol, y=ycol, n=len(PV), spearman=rho, p=p))
PV.to_csv(OUT / "D7_prevalence_vs_dAUC_per_seed.csv", index=False)
pd.DataFrame(cor).to_csv(OUT / "D7b_prevalence_correlations.csv", index=False)

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
Sd = S[S.arm.isin(["M0", "M0-filt", "M1"])]
for k, ph in enumerate(PH):
    q = Sd[(Sd.phase == ph) & (Sd.arm == "M0")]
    axes[0].plot(range(5), q.pct_lt07, "o-", label=f"M0 {ph}", color=["#4c72b0", "#dd8452"][k])
    axes[1].plot(range(5), q.removed_share_es_lt07_pct, "o-", label=f"{ph}", color=["#4c72b0", "#dd8452"][k])
    c = CF[(CF.phase == ph)]
    for j, arm in enumerate(["M0", "M0-filt", "M1"]):
        cc = c[c.arm == arm]
        axes[2].scatter(np.arange(5) + j * 0.12 + k * 0.4 - 0.3, cc.odds_ratio_per_10_points,
                        marker="os^"[j], color=["#4c72b0", "#dd8452"][k], label=f"{arm} {ph}", s=20)
    axes[2].axhline(CF[(CF.phase == ph) & (CF.arm == "TRTR")].odds_ratio_per_10_points.iloc[0],
                    color=["#4c72b0", "#dd8452"][k], ls=":", lw=1)
for ax in axes:
    ax.set_xticks(range(5)); ax.set_xticklabels([str(s)[-2:] for s in SEEDS])
axes[0].set_title("M0 5x: % synthetic rows with EuroSCORE < 0.7"); axes[0].legend(fontsize=8)
axes[1].set_title("Rows removed by filter: % with EuroSCORE < 0.7"); axes[1].legend(fontsize=8)
axes[2].set_title("LR odds ratio per 10 EuroSCORE points\n(dotted = TRTR)", fontsize=9); axes[2].legend(fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "D_euroscore_synthetic_and_coefficients.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
for k, ph in enumerate(PH):
    q = PV[PV.phase == ph]
    ax.scatter(q.M0_prev_pct, q.dH1c_LR, color=["#4c72b0", "#dd8452"][k], label=ph)
    for _, r in q.iterrows():
        ax.annotate(str(r.seed)[-2:], (r.M0_prev_pct, r.dH1c_LR), fontsize=7)
ax.axhline(0, color="grey", lw=.6); ax.axhline(-0.03, color="red", ls="--", lw=.8)
ax.set_xlabel("M0 synthetic mortality (%)"); ax.set_ylabel("ΔAUC M0-filt − M0 (LR)"); ax.legend()
ax.set_title("Per-seed H1c vs synthetic mortality (real development 10.9%)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "D_dAUC_vs_synthetic_prevalence.png", dpi=150); plt.close(fig)

src = ("00_input/SALSANO.xlsx via fase6c_armonizza.armonizza(); 02_generazione/fase6c[s]/dati/*.pkl; "
       "02_generazione/fase6c[s]/CTGAN/*; 04_predizione/fase6c[s]")
manifest("D_euroscore", [dict(output=f"results/D_euroscore/{f}", script="scripts/d_euroscore.py", source=src,
                              parameters=p, seed="none (deterministic)")
                         for f, p in [("D1_raw_euroscore_by_centre.csv", "pre-imputation harmonized values"),
                                      ("D2_correction_consistency.csv", "6c vs 6c-S pkl, per patient in memory"),
                                      ("D3_synthetic_euroscore_and_filter.csv", "rules A,G1-G14 re-applied (synth_rules.py)"),
                                      ("D4_lr_euroscore_coefficient.csv", "coef_LR beta per training SD; SD from syn_5x"),
                                      ("D5_decomposition_H1c_change.csv", "AUC per arm/seed/centre"),
                                      ("D6_seed_reroll_vs_data_effect.csv", "Welch and exact permutation (252 splits)"),
                                      ("D7_prevalence_vs_dAUC_per_seed.csv", "t5 tables"),
                                      ("D7b_prevalence_correlations.csv", "Spearman, n=10")]] +
         [dict(output=f"diagnostic_figures/{f}", script="scripts/d_euroscore.py", source=src, parameters="", seed="")
          for f in ["D_euroscore_synthetic_and_coefficients.png", "D_dAUC_vs_synthetic_prevalence.png"]])
print("done")
