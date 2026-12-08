"""Investigation C: statistical robustness of H1c / H2c (phase 6c and 6c-S), sensitivity/exploratory.
Inputs (read-only): 04_predizione/fase6c[s]/{TRTR,TSTR}/.../pred_{LR,XGB,RF}.csv, riepilogo/t1_*.csv,
02_generazione/fase6c/preparazione/split_pazienti.csv, 04_predizione/fase6b (NB reproduction).
Outputs: results/C_robustness/*.csv, diagnostic_figures/C_*.png. Only aggregated numbers are written.
Seeds: original bootstrap draw 20261113 (exact reproduction); new analyses use seed 20261206 + offset.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from cdh_common import (ROOT, VAL, SEEDS, MODELS, MARGIN, B, load_phase, auc, wauc, strat_counts,
                        original_boot_counts, fast_delong, manifest)

OUT = VAL / "results" / "C_robustness"
OUT.mkdir(parents=True, exist_ok=True)
FIG = VAL / "diagnostic_figures"
FIG.mkdir(exist_ok=True)
NEWSEED = 20261206
COMP = {"H1c": ("M0-filt", "M0"), "H2c": ("M0-filt", "M1")}
t0 = time.time()


def pct(x):
    x = x[~np.isnan(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


rows, seedrows, cenrows, reprorows, loso_rows, loco_rows = [], [], [], [], [], []
DSEED = {}          # (phase, model, comp) -> array of seed deltas (for figures)
DCEN = {}
for phase in ["6c", "6c-S"]:
    y, ids, cen, PR = load_phase(phase)
    centres = ["BG", "CUNEO", "Molinette - Torino", "SACCO", "VA"]
    n = len(y)
    t1 = pd.read_csv(ROOT / "04_predizione" / ("fase6c" if phase == "6c" else "fase6cs") / "riepilogo" /
                     "t1_confermative_e_confronti.csv")
    # ---- weight matrices (same matrices for all comparisons inside a phase; identical across phases since y is identical)
    W_orig = original_boot_counts(y)                                   # exact original draw
    rng = np.random.default_rng(NEWSEED)
    strata = np.array([f"{c}|{v}" for c, v in zip(cen, y)])
    W_cs = strat_counts(rng, strata)                                    # centre x outcome stratified
    # cluster bootstrap of centres: resample 5 centres with replacement (all patients of a drawn centre enter)
    rng_c = np.random.default_rng(NEWSEED + 1)
    cidx = {c: (cen == c).astype(float) for c in centres}
    draws_c = rng_c.integers(0, 5, size=(B, 5))
    W_cl = np.vstack([sum(cidx[centres[k]] for k in dr) for dr in draws_c])
    # two-level: seeds resampled with replacement (same draws for all comparisons) x centre-stratified patient weights
    rng_s = np.random.default_rng(NEWSEED + 2)
    draws_s = rng_s.integers(0, 5, size=(B, 5))
    # within-centre stratified bootstrap (for centre-specific CIs)
    W_in = {}
    for k, c in enumerate(centres):
        m = cen == c
        r = np.random.default_rng(NEWSEED + 10 + k)
        Wc = strat_counts(r, np.where(m, y.astype(str), "out"))
        Wc[:, ~m] = 0
        W_in[c] = Wc
    # leave-one-centre-out weights (outcome-stratified bootstrap on the remaining patients)
    W_lo = {}
    for k, c in enumerate(centres):
        keep = cen != c
        r = np.random.default_rng(NEWSEED + 20 + k)
        Wc = strat_counts(r, np.where(keep, y.astype(str), "out"))
        Wc[:, ~keep] = 0
        W_lo[c] = Wc

    # ---- AUC caches
    cache = {}

    def A(arm, mo, s, key, W):
        k = (arm, mo, s, key)
        if k not in cache:
            cache[k] = wauc(y, PR[(arm, mo, s)], W)
        return cache[k]

    for mo in MODELS:
        for h, (a, b) in COMP.items():
            d_seed = np.array([auc(y, PR[(a, mo, s)]) - auc(y, PR[(b, mo, s)]) for s in SEEDS])
            DSEED[(phase, mo, h)] = d_seed
            D_orig = np.vstack([A(a, mo, s, "orig", W_orig) - A(b, mo, s, "orig", W_orig) for s in SEEDS])  # 5 x B
            D_cs = np.vstack([A(a, mo, s, "cs", W_cs) - A(b, mo, s, "cs", W_cs) for s in SEEDS])
            D_cl = np.vstack([A(a, mo, s, "cl", W_cl) - A(b, mo, s, "cl", W_cl) for s in SEEDS])
            # ---- reproduction of t1
            tr = t1[(t1.modello == mo) & (t1.confronto == f"{a} − {b}")].iloc[0]
            lo, hi = pct(D_orig.mean(0))
            dl = [fast_delong(y, PR[(a, mo, s)], PR[(b, mo, s)]) for s in SEEDS]
            reprorows.append(dict(
                phase=phase, model=mo, comparison=h, mean_dAUC_recomputed=d_seed.mean(), mean_dAUC_saved=tr.dAUC_media,
                sd_recomputed=d_seed.std(ddof=1), sd_saved=tr.DS_fra_seed, ci_lo_recomputed=lo, ci_lo_saved=tr.IC_inf,
                ci_hi_recomputed=hi, ci_hi_saved=tr.IC_sup,
                max_abs_diff_seed_dAUC=max(abs(d_seed[i] - tr[f"dAUC_s{s}"]) for i, s in enumerate(SEEDS)),
                max_abs_diff_delong_p=max(abs(dl[i][2] - tr[f"DeLong_p_s{s}"]) for i, s in enumerate(SEEDS)),
                max_abs_diff_delong_se=max(abs(dl[i][1] - tr[f"DeLong_SE_s{s}"]) for i, s in enumerate(SEEDS))))

            def add(analysis, est, lo, hi, unc, note=""):
                rows.append(dict(phase=phase, model=mo, comparison=h, analysis=analysis, uncertainty_source=unc,
                                 estimate=est, ci_lo=lo, ci_hi=hi,
                                 lower_above_margin=(bool(lo > MARGIN) if h == "H1c" else ""),
                                 lower_above_0=bool(lo > 0), note=note))

            add("A0 original patient bootstrap (reproduced)", d_seed.mean(), lo, hi, "patients | fitted models")
            # ---- seed-specific
            for i, s in enumerate(SEEDS):
                l, u = pct(D_orig[i])
                seedrows.append(dict(phase=phase, model=mo, comparison=h, seed=s, dAUC=d_seed[i], boot_lo=l, boot_hi=u,
                                     delong_se=dl[i][1], delong_lo=d_seed[i] - 1.96 * dl[i][1],
                                     delong_hi=d_seed[i] + 1.96 * dl[i][1], delong_p=dl[i][2],
                                     lower_above_margin=bool(l > MARGIN) if h == "H1c" else ""))
            # ---- seed-level t interval
            tq = stats.t.ppf(0.975, 4)
            se_s = d_seed.std(ddof=1) / np.sqrt(5)
            add("A1 seed-level t interval (df 4)", d_seed.mean(), d_seed.mean() - tq * se_s, d_seed.mean() + tq * se_s,
                "generator + model training (seeds) | fixed test set", "5 seeds; t(0.975,4) = 2.776")
            # ---- LOSO
            for i, s in enumerate(SEEDS):
                keep = [j for j in range(5) if j != i]
                l, u = pct(D_orig[keep].mean(0))
                loso_rows.append(dict(phase=phase, model=mo, comparison=h, omitted_seed=s, mean_dAUC=d_seed[keep].mean(),
                                      boot_lo=l, boot_hi=u, lower_above_margin=bool(l > MARGIN) if h == "H1c" else ""))
            lso = [r for r in loso_rows if r["phase"] == phase and r["model"] == mo and r["comparison"] == h]
            worst = min(lso, key=lambda r: r["boot_lo"])
            add("A2 leave-one-seed-out (worst lower bound)", worst["mean_dAUC"], worst["boot_lo"], worst["boot_hi"],
                "patients | fitted models", f"omitting seed {worst['omitted_seed']}")
            # ---- centre-stratified bootstrap (pooled AUC)
            l, u = pct(D_cs.mean(0))
            add("A3 centre x outcome stratified patient bootstrap", d_seed.mean(), l, u, "patients | fitted models")
            # ---- cluster bootstrap of centres
            l, u = pct(D_cl.mean(0))
            add("A4 cluster bootstrap of 5 centres", d_seed.mean(), l, u, "centre heterogeneity (5 clusters, unreliable)",
                "only 5 clusters: 126 distinct multisets, percentile CI unreliable")
            # ---- two-level: seeds then patients (centre x outcome stratified)
            two = np.array([D_cs[draws_s[bb], bb].mean() for bb in range(B)])
            l, u = pct(two)
            add("A5 two-level bootstrap (seeds, then patients within centre)", d_seed.mean(), l, u,
                "generator/training seeds + patients", "5 seeds resampled with replacement; approximates seed uncertainty")
            # ---- seed t interval inflated by patient variance (normal approximation, descriptive)
            var_tot = d_seed.var(ddof=1) / 5 + np.var(D_orig.mean(0), ddof=1)
            add("A6 normal approx: seed variance/5 + patient bootstrap variance", d_seed.mean(),
                d_seed.mean() - 1.96 * np.sqrt(var_tot), d_seed.mean() + 1.96 * np.sqrt(var_tot),
                "seeds + patients (additive)", "descriptive; double-counts some patient noise in the seed variance")
            # ---- centre-specific
            for c in centres:
                m = cen == c
                dc = np.array([auc(y[m], PR[(a, mo, s)][m]) - auc(y[m], PR[(b, mo, s)][m]) for s in SEEDS])
                Dc = np.vstack([A(a, mo, s, f"in{c}", W_in[c]) - A(b, mo, s, f"in{c}", W_in[c]) for s in SEEDS])
                l, u = pct(Dc.mean(0))
                cenrows.append(dict(phase=phase, model=mo, comparison=h, centre=c, n=int(m.sum()), events=int(y[m].sum()),
                                    auc_A_mean=np.mean([auc(y[m], PR[(a, mo, s)][m]) for s in SEEDS]),
                                    auc_B_mean=np.mean([auc(y[m], PR[(b, mo, s)][m]) for s in SEEDS]),
                                    dAUC_mean=dc.mean(), dAUC_sd_seeds=dc.std(ddof=1), boot_lo=l, boot_hi=u,
                                    lower_above_margin=bool(l > MARGIN) if h == "H1c" else "",
                                    **{f"dAUC_s{s}": dc[i] for i, s in enumerate(SEEDS)}))
                DCEN[(phase, mo, h, c)] = dc
                # leave this centre out
                keep = cen != c
                dlo = np.array([auc(y[keep], PR[(a, mo, s)][keep]) - auc(y[keep], PR[(b, mo, s)][keep]) for s in SEEDS])
                Dl = np.vstack([A(a, mo, s, f"lo{c}", W_lo[c]) - A(b, mo, s, f"lo{c}", W_lo[c]) for s in SEEDS])
                l, u = pct(Dl.mean(0))
                loco_rows.append(dict(phase=phase, model=mo, comparison=h, omitted_centre=c, n=int(keep.sum()),
                                      events=int(y[keep].sum()), dAUC_mean=dlo.mean(), boot_lo=l, boot_hi=u,
                                      lower_above_margin=bool(l > MARGIN) if h == "H1c" else ""))
            lc = [r for r in loco_rows if r["phase"] == phase and r["model"] == mo and r["comparison"] == h]
            worst = min(lc, key=lambda r: r["boot_lo"])
            add("A7 leave-one-test-centre-out (worst lower bound)", worst["dAUC_mean"], worst["boot_lo"], worst["boot_hi"],
                "patients | fitted models, 4 centres", f"omitting {worst['omitted_centre']}")
            cs = [r for r in cenrows if r["phase"] == phase and r["model"] == mo and r["comparison"] == h]
            # heterogeneity: Cochran Q on centre deltas using bootstrap variances (descriptive)
            est = np.array([r["dAUC_mean"] for r in cs])
            se = np.array([(r["boot_hi"] - r["boot_lo"]) / (2 * 1.96) for r in cs])
            w = 1 / se ** 2
            pooled = (w * est).sum() / w.sum()
            Q = (w * (est - pooled) ** 2).sum()
            I2 = max(0.0, (Q - 4) / Q) if Q > 0 else 0.0
            add("A8 centre-specific: inverse-variance pooled (descriptive)", pooled, pooled - 1.96 / np.sqrt(w.sum()),
                pooled + 1.96 / np.sqrt(w.sum()), "patients within centre",
                f"Cochran Q = {Q:.2f} (df 4, P = {stats.chi2.sf(Q, 4):.3f}); I2 = {100 * I2:.0f}%; "
                f"min centre lower bound {min(r['boot_lo'] for r in cs):.3f}")
    print(phase, "done", round(time.time() - t0, 1), "s", flush=True)

R = pd.DataFrame(rows)
R.to_csv(OUT / "C_robustness_summary.csv", index=False)
pd.DataFrame(seedrows).to_csv(OUT / "C_seed_specific.csv", index=False)
pd.DataFrame(loso_rows).to_csv(OUT / "C_leave_one_seed_out.csv", index=False)
pd.DataFrame(cenrows).to_csv(OUT / "C_centre_specific.csv", index=False)
pd.DataFrame(loco_rows).to_csv(OUT / "C_leave_one_centre_out.csv", index=False)
pd.DataFrame(reprorows).to_csv(OUT / "C_reproduction_t1.csv", index=False)

# ---------------------------------------------------------------- 6b: reproduce the Nadeau-Bengio H1b interval from done.json
P = ROOT / "04_predizione"
d, rt = [], []
for r in range(1, 11):
    for f in range(1, 6):
        ja = json.load(open(P / "fase6b/TSTR/G0n-filt" / f"r{r}f{f}_s20261110_5x/done.json"))
        jb = json.load(open(P / "fase6b/TSTR/G0n" / f"r{r}f{f}_s20261110_5x/done.json"))
        jt = json.load(open(P / "TRTR/G0" / f"r{r}f{f}/done.json"))
        d.append(ja["modelli"]["LR"]["auc"] - jb["modelli"]["LR"]["auc"]); rt.append(jt["n_test"] / jt["n_train"])
d = np.array(d); J = len(d)
se = np.sqrt((1 / J + np.mean(rt)) * d.var(ddof=1))
tq = stats.t.ppf(0.975, J - 1)
se_naive = d.std(ddof=1) / np.sqrt(J)
nb = pd.DataFrame([dict(hypothesis="H1b (6b)", J=J, mean_ratio_n2_n1=np.mean(rt), dAUC=d.mean(), sd_splits=d.std(ddof=1),
                        nb_se=se, nb_lo=d.mean() - tq * se, nb_hi=d.mean() + tq * se,
                        p_noninf_one_sided=stats.t.sf((d.mean() - MARGIN) / se, J - 1),
                        naive_se=se_naive, naive_lo=d.mean() - tq * se_naive, naive_hi=d.mean() + tq * se_naive,
                        margin_needed_for_NI=d.mean() - tq * se)])
nb.to_csv(OUT / "C_6b_nadeau_bengio_reproduction.csv", index=False)
print(nb.T)

# ---------------------------------------------------------------- figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, h in zip(axes, ["H1c", "H2c"]):
    for k, phase in enumerate(["6c", "6c-S"]):
        ds = DSEED[(phase, "LR", h)]
        x = np.arange(5) + (k - 0.5) * 0.25
        S = pd.DataFrame(seedrows)
        S = S[(S.phase == phase) & (S.model == "LR") & (S.comparison == h)]
        ax.errorbar(x, ds, yerr=[ds - S.boot_lo, S.boot_hi - ds], fmt="o", capsize=3,
                    color=["#4c72b0", "#dd8452"][k], label=phase)
        ax.hlines(ds.mean(), -0.4, 4.4, colors=["#4c72b0", "#dd8452"][k], linestyles=":", lw=1)
    ax.axhline(0, color="grey", lw=0.6)
    if h == "H1c":
        ax.axhline(MARGIN, color="red", lw=0.8, ls="--", label="margin −0.03")
    ax.set_xticks(range(5)); ax.set_xticklabels([str(s)[-2:] for s in SEEDS]); ax.set_xlabel("generator seed (2026111x)")
    ax.set_title(f"{h}: {' − '.join(COMP[h])} (LR); per-seed patient-bootstrap 95% CI")
    ax.legend(fontsize=8)
axes[0].set_ylabel("ΔAUC")
fig.tight_layout(); fig.savefig(FIG / "C_dAUC_by_seed_6c_vs_6cS.png", dpi=150); plt.close(fig)

C = pd.DataFrame(cenrows)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, h in zip(axes, ["H1c", "H2c"]):
    for k, phase in enumerate(["6c", "6c-S"]):
        S = C[(C.phase == phase) & (C.model == "LR") & (C.comparison == h)]
        x = np.arange(len(S)) + (k - 0.5) * 0.25
        ax.errorbar(x, S.dAUC_mean, yerr=[S.dAUC_mean - S.boot_lo, S.boot_hi - S.dAUC_mean], fmt="s", capsize=3,
                    color=["#4c72b0", "#dd8452"][k], label=phase)
    ax.axhline(0, color="grey", lw=0.6)
    if h == "H1c":
        ax.axhline(MARGIN, color="red", lw=0.8, ls="--")
    ax.set_xticks(range(len(S))); ax.set_xticklabels([f"{c[:9]}\n({e} ev)" for c, e in zip(S.centre, S.events)], fontsize=8)
    ax.set_title(f"{h} by test centre (LR, mean over 5 seeds; within-centre bootstrap CI)", fontsize=9)
    ax.legend(fontsize=8)
axes[0].set_ylabel("ΔAUC")
fig.tight_layout(); fig.savefig(FIG / "C_dAUC_by_centre_6c_vs_6cS.png", dpi=150); plt.close(fig)

Rl = R[(R.model == "LR") & (R.comparison == "H1c")]
fig, ax = plt.subplots(figsize=(8, 5))
labs = list(Rl[Rl.phase == "6c"].analysis)
for k, phase in enumerate(["6c", "6c-S"]):
    S = Rl[Rl.phase == phase]
    yy = np.arange(len(S)) + (k - 0.5) * 0.3
    ax.errorbar(S.estimate, yy, xerr=[S.estimate - S.ci_lo, S.ci_hi - S.estimate], fmt="o", capsize=3,
                color=["#4c72b0", "#dd8452"][k], label=phase)
ax.axvline(MARGIN, color="red", ls="--", lw=0.8); ax.axvline(0, color="grey", lw=0.6)
ax.set_yticks(range(len(labs))); ax.set_yticklabels([l[:48] for l in labs], fontsize=7); ax.invert_yaxis()
ax.set_xlabel("ΔAUC M0-filt − M0 (LR)"); ax.set_title("H1c under alternative uncertainty models"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "C_H1c_forest_uncertainty_models.png", dpi=150); plt.close(fig)

src = "04_predizione/fase6c[s]/{TRTR,TSTR}/*/pred_*.csv; 02_generazione/fase6c/preparazione/split_pazienti.csv"
manifest("C_robustness", [
    dict(output=f"results/C_robustness/{f}", script="scripts/c_robustness.py", source=src,
         parameters="B=2000; percentile CI; margin -0.03", seed=s)
    for f, s in [("C_robustness_summary.csv", "20261113 (A0), 20261206/+1/+2 (A3-A5)"),
                 ("C_seed_specific.csv", "20261113"), ("C_leave_one_seed_out.csv", "20261113"),
                 ("C_centre_specific.csv", "20261216-20261220"), ("C_leave_one_centre_out.csv", "20261226-20261230"),
                 ("C_reproduction_t1.csv", "20261113"),
                 ("C_6b_nadeau_bengio_reproduction.csv", "none (04_predizione/fase6b done.json)")]] +
    [dict(output=f"diagnostic_figures/{f}", script="scripts/c_robustness.py", source=src, parameters="LR", seed="")
     for f in ["C_dAUC_by_seed_6c_vs_6cS.png", "C_dAUC_by_centre_6c_vs_6cS.png", "C_H1c_forest_uncertainty_models.png"]])
print("done", round(time.time() - t0, 1), "s")
