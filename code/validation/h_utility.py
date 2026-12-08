"""Investigation H: utility beyond AUC (6c and 6c-S), subgroup precision (phase 8), phenotype depletion (6c, 6c-S, 6b).
Exploratory/sensitivity. Read-only on the project. Outputs: results/H_utility/*.csv (aggregated), diagnostic_figures/H_*.png.
Bootstrap: original 6c draw (seed 20261113, 2000 replicates, stratified by outcome) for paired differences.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from cdh_common import (ROOT, VAL, SEEDS, MODELS, load_phase, auc, calib, net_benefit, original_boot_counts,  # noqa: E402
                        manifest)
from synth_rules import viol                                                                                 # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from tima_common import covid_rules                                                                          # noqa: E402

OUT = VAL / "results" / "H_utility"
OUT.mkdir(parents=True, exist_ok=True)
FIG = VAL / "diagnostic_figures"
G = ROOT / "02_generazione"
PH = {"6c": "fase6c", "6c-S": "fase6cs"}
THR = [0.05, 0.10, 0.20, 0.30]
ARMS = ["TRTR", "M0", "M0-filt", "M1"]

# ------------------------------------------------------------------ 1. overall calibration, Brier, NB per seed
perf, dif, cen_rows = [], [], []
DATA = {ph: load_phase(ph) for ph in PH}
for ph, fd in PH.items():
    y, ids, cen, PR = DATA[ph]
    t2 = pd.read_csv(ROOT / "04_predizione" / fd / "riepilogo/t2_prestazioni_per_seed.csv")
    prev = y.mean()
    W = original_boot_counts(y)
    Wsum = W.sum(1)
    for mo in MODELS:
        for arm in ARMS:
            for s in ([None] if arm == "TRTR" else SEEDS):
                p = PR[(arm, mo, s)]
                ci, cs = calib(y, p)
                br = np.mean((p - y) ** 2)
                nb = net_benefit(y, p, THR)
                ref = t2[(t2.modello == mo) & (t2.braccio == arm) & ((t2.seed.isna()) if s is None else (t2.seed == s))].iloc[0]
                perf.append(dict(phase=ph, model=mo, arm=arm, seed=s, AUC=auc(y, p), cal_intercept=ci, cal_slope=cs,
                                 Brier=br, scaled_Brier=1 - br / (prev * (1 - prev)), mean_pred=p.mean(), observed=prev,
                                 OE_ratio=prev / p.mean(),
                                 **{f"NB_{t:.2f}": v for t, v in zip(THR, nb)},
                                 max_abs_diff_vs_t2=max(abs(ci - ref.cal_intercetta), abs(cs - ref.cal_slope),
                                                        abs(br - ref.Brier), abs(auc(y, p) - ref.AUC))))
        # paired differences M0-filt - M0 and M0-filt - M1: Brier and NB, mean over seeds, patient bootstrap CI
        for a, b in [("M0-filt", "M0"), ("M0-filt", "M1")]:
            dB = np.mean([np.mean((PR[(a, mo, s)] - y) ** 2) - np.mean((PR[(b, mo, s)] - y) ** 2) for s in SEEDS])
            bB = np.mean([(W @ ((PR[(a, mo, s)] - y) ** 2) - W @ ((PR[(b, mo, s)] - y) ** 2)) / Wsum for s in SEEDS], axis=0)
            r = dict(phase=ph, model=mo, comparison=f"{a} − {b}", dBrier=dB, dBrier_lo=np.percentile(bB, 2.5),
                     dBrier_hi=np.percentile(bB, 97.5),
                     dBrier_seeds_favouring_A=int(sum(np.mean((PR[(a, mo, s)] - y) ** 2) < np.mean((PR[(b, mo, s)] - y) ** 2)
                                                      for s in SEEDS)))
            for t in THR:
                def nbv(p, w=None):
                    tp, fp = ((p >= t) & (y == 1)).astype(float), ((p >= t) & (y == 0)).astype(float)
                    if w is None:
                        return tp.mean() - fp.mean() * t / (1 - t)
                    return (w @ tp - (w @ fp) * t / (1 - t)) / Wsum
                d = np.mean([nbv(PR[(a, mo, s)]) - nbv(PR[(b, mo, s)]) for s in SEEDS])
                bd = np.mean([nbv(PR[(a, mo, s)], W) - nbv(PR[(b, mo, s)], W) for s in SEEDS], axis=0)
                r.update({f"dNB_{t:.2f}": d, f"dNB_{t:.2f}_lo": np.percentile(bd, 2.5), f"dNB_{t:.2f}_hi": np.percentile(bd, 97.5)})
            # calibration differences per seed (seed-level summary only)
            ca = np.array([calib(y, PR[(a, mo, s)]) for s in SEEDS]); cb = np.array([calib(y, PR[(b, mo, s)]) for s in SEEDS])
            r.update(dict(d_cal_intercept_mean=(ca[:, 0] - cb[:, 0]).mean(),
                          d_abs_cal_intercept_mean=(np.abs(ca[:, 0]) - np.abs(cb[:, 0])).mean(),
                          d_cal_slope_mean=(ca[:, 1] - cb[:, 1]).mean(),
                          d_abs_log_slope_mean=(np.abs(np.log(ca[:, 1])) - np.abs(np.log(cb[:, 1]))).mean()))
            dif.append(r)
    # per-centre calibration (LR), per seed
    for arm in ARMS:
        for s in ([None] if arm == "TRTR" else SEEDS):
            p = PR[(arm, "LR", s)]
            for c in sorted(pd.unique(cen)):
                m = cen == c
                ci, cs = calib(y[m], p[m])
                cen_rows.append(dict(phase=ph, arm=arm, seed=s, centre=c, n=int(m.sum()), events=int(y[m].sum()),
                                     observed=y[m].mean(), mean_pred=p[m].mean(), OE_ratio=y[m].mean() / p[m].mean(),
                                     cal_intercept=ci, cal_slope=cs, AUC=auc(y[m], p[m]),
                                     Brier=np.mean((p[m] - y[m]) ** 2)))
PF = pd.DataFrame(perf)
PF.to_csv(OUT / "H1_calibration_brier_nb_per_seed.csv", index=False)
agg = PF.groupby(["phase", "model", "arm"], sort=False).agg(
    AUC=("AUC", "mean"), cal_intercept=("cal_intercept", "mean"), cal_int_min=("cal_intercept", "min"),
    cal_int_max=("cal_intercept", "max"), cal_slope=("cal_slope", "mean"), cal_slope_min=("cal_slope", "min"),
    cal_slope_max=("cal_slope", "max"), Brier=("Brier", "mean"), scaled_Brier=("scaled_Brier", "mean"),
    scaled_Brier_min=("scaled_Brier", "min"), scaled_Brier_max=("scaled_Brier", "max"), mean_pred=("mean_pred", "mean"),
    mean_pred_min=("mean_pred", "min"), mean_pred_max=("mean_pred", "max"), observed=("observed", "first"),
    **{f"NB_{t:.2f}": (f"NB_{t:.2f}", "mean") for t in THR},
    **{f"NB_{t:.2f}_min": (f"NB_{t:.2f}", "min") for t in THR}).reset_index()
prev = DATA["6c"][0].mean()
for t in THR:
    agg[f"NB_treat_all_{t:.2f}"] = prev - (1 - prev) * t / (1 - t)
agg.to_csv(OUT / "H1b_calibration_brier_nb_mean.csv", index=False)
pd.DataFrame(dif).to_csv(OUT / "H2_paired_differences_brier_nb.csv", index=False)
CE = pd.DataFrame(cen_rows)
CE.to_csv(OUT / "H3_calibration_by_centre_LR_per_seed.csv", index=False)
ceagg = CE[CE.arm != "TRTR"].groupby(["phase", "arm", "centre"]).agg(
    n=("n", "first"), events=("events", "first"), observed=("observed", "first"), mean_pred=("mean_pred", "mean"),
    cal_int_mean=("cal_intercept", "mean"), cal_int_min=("cal_intercept", "min"), cal_int_max=("cal_intercept", "max"),
    cal_slope_mean=("cal_slope", "mean"), cal_slope_min=("cal_slope", "min"), cal_slope_max=("cal_slope", "max"),
    AUC_mean=("AUC", "mean"), AUC_min=("AUC", "min"), AUC_max=("AUC", "max")).reset_index()
ceagg = pd.concat([ceagg, CE[CE.arm == "TRTR"].rename(columns={"cal_intercept": "cal_int_mean", "cal_slope": "cal_slope_mean",
                                                                "AUC": "AUC_mean"})[
    ["phase", "arm", "centre", "n", "events", "observed", "mean_pred", "cal_int_mean", "cal_slope_mean", "AUC_mean"]]])
ceagg.to_csv(OUT / "H3b_calibration_by_centre_LR_summary.csv", index=False)

# ------------------------------------------------------------------ 2. phase 8 subgroup precision
eq = pd.read_csv(ROOT / "04_predizione/fase8/riepilogo/t4_equita.csv")
COV = {"G0", "G1", "G0n", "G0n-filt"}
eq["cohort"] = np.where(eq.braccio.isin(COV), "Covid-19", "GIROC single centre")
eq["ci_width"] = eq.ic_sup - eq.ic_inf
a = eq[eq.metrica == "auc"]
sub = a.groupby(["cohort", "variabile", "livello"]).agg(n=("n", "first"), events=("eventi", "first"),
                                                        flagged_lt10=("eventi_lt10", "first"),
                                                        auc_ci_width_median=("ci_width", "median"),
                                                        auc_ci_width_max=("ci_width", "max"),
                                                        auc_lower_min=("ic_inf", "min"), auc_upper_max=("ic_sup", "max"),
                                                        rows=("stima", "size"),
                                                        min_valid_replicates=("repliche_valide", "min")).reset_index()
sl = eq[eq.metrica == "cal_slope"].groupby(["cohort", "variabile", "livello"]).agg(
    slope_ci_width_median=("ci_width", "median"), slope_upper_max=("ic_sup", "max")).reset_index()
sub = sub.merge(sl, on=["cohort", "variabile", "livello"], how="left")
sub["flag_lt10_events"] = sub.events < 10
sub["flag_wide_auc_ci_gt0.30"] = sub.auc_ci_width_median > 0.30
sub.to_csv(OUT / "H4_phase8_subgroup_precision.csv", index=False)

# ------------------------------------------------------------------ 3. phenotype depletion (6c, 6c-S)


def phen(d):
    """Indicator columns for rare / high-risk phenotypes (definitions on the curated multicentre schema)."""
    e = d.LOGISTIC_EUROSCORE
    f = {
        "tricuspid involvement": d.IE_TRICUSPIDALE == 1, "pulmonary involvement": d.IE_POLMONARE == 1,
        "multivalvular": d.IE_MULTIVALVOLARE == 1, "dialysis": d.DIALISI == 1, "chronic kidney disease": d.irc == 1,
        "Candida": d["Candida spp"] == 1, "gram-negative non-HACEK": d["gram-negative bacteria (NON-HACEK)"] == 1,
        "S. aureus": d["S.aureus"] == 1, "MI < 48 h": d.IMAlt48H == 1, "MI < 90 days": d.IMAlt90GG == 1,
        "shock": d.SHOCK == 1, "preoperative intubation": d.INTUBPRE == 1, "preoperative IABP": d.IABP_PRE == 1,
        "pacemaker": d.PMK == 1, "cirrhosis": d.CIRROSI == 1, "drug use": d.TOSSICODIPENDENTE == 1,
        "redo surgery (REDOSI_NO = 1)": d.REDOSI_NO == 1, ">= 2 previous operations": d.NUMERODIREDO >= 2,
        "previous prosthesis": d.PREGRESSAPROTESI_DER == 1,
        "prosthesis: biological": d.TIPO_PREGRESSAPROTESI_DER == "biologica",
        "prosthesis: mechanical": d.TIPO_PREGRESSAPROTESI_DER == "meccanica",
        "prosthesis: unspecified": d.TIPO_PREGRESSAPROTESI_DER == "non specificato",
        "prosthetic aortic lesion": d.PROTESI_AORTICA_TESTUALE == 1, "prosthetic mitral lesion": d.PROTESI_MITRALICA_TESTUALE == 1,
        "abscess": d.ASCESSO == 1, "EF <= 30%": d.FE <= 30, "EuroSCORE > 79": e > 79, "EuroSCORE < 0.7": e < 0.7,
        "EuroSCORE >= 40": e >= 40, "age 80+": d.ETA_FASCIA.astype(str).str.startswith("80"),
    }
    return pd.DataFrame({k: v.astype(bool).values for k, v in f.items()})


pr, rem = [], []
for ph, fd in PH.items():
    dev = pd.read_pickle(G / fd / "dati/sviluppo.pkl")
    n = len(dev)
    Pd, yd = phen(dev), dev.DECESSO_EARLY.astype(int).values
    for k in Pd.columns:
        pr.append(dict(phase=ph, phenotype=k, arm="real development", seed="", n=int(Pd[k].sum()), pct=100 * Pd[k].mean(),
                       mortality_pct=100 * yd[Pd[k].values].mean() if Pd[k].any() else np.nan))
    for s in SEEDS:
        s10 = pd.read_pickle(G / fd / f"CTGAN/M0/s{s}/syn_10x_nonfiltrato.pkl")
        V = viol(s10, dev)
        bad = V.any(axis=1).values
        acc = np.where(~bad)[0][:5 * n]
        K = acc[-1] + 1 if len(acc) == 5 * n else len(s10)
        y10 = s10.DECESSO_EARLY.astype(int).values
        scanned_bad = bad[:K]
        rem.append(dict(cohort="multicentre", phase=ph, seed=s, scanned=K, removed=int(scanned_bad.sum()),
                        p_removed_given_death=scanned_bad[y10[:K] == 1].mean(),
                        p_removed_given_survivor=scanned_bad[y10[:K] == 0].mean(),
                        mortality_scanned_pct=100 * y10[:K].mean(), mortality_kept_pct=100 * y10[acc].mean()))
        rem[-1]["removal_risk_ratio_death_vs_survivor"] = rem[-1]["p_removed_given_death"] / rem[-1]["p_removed_given_survivor"]
        P10 = phen(s10)
        m1 = pd.read_pickle(G / fd / f"CTGAN/M1/s{s}/syn_5x.pkl")
        for arm, idx_df, yy in [("M0", P10.iloc[:5 * n], y10[:5 * n]), ("M0-filt", P10.iloc[acc], y10[acc]),
                                ("M1", phen(m1), m1.DECESSO_EARLY.astype(int).values)]:
            for k in P10.columns:
                v = idx_df[k].values
                pr.append(dict(phase=ph, phenotype=k, arm=arm, seed=s, n=int(v.sum()), pct=100 * v.mean(),
                               mortality_pct=100 * yy[v].mean() if v.any() else np.nan))
        # share of each phenotype among scanned rows that the filter removed
        for k in P10.columns:
            v = P10[k].values[:K]
            pr.append(dict(phase=ph, phenotype=k, arm="removal rate within phenotype (scanned 10x)", seed=s, n=int(v.sum()),
                           pct=100 * scanned_bad[v].mean() if v.any() else np.nan, mortality_pct=np.nan))
PRF = pd.DataFrame(pr)
PRF.to_csv(OUT / "H5_phenotype_frequency_per_seed.csv", index=False)
sumph = PRF[PRF.arm != "real development"].groupby(["phase", "phenotype", "arm"]).agg(
    pct_mean=("pct", "mean"), pct_min=("pct", "min"), pct_max=("pct", "max"),
    mortality_mean=("mortality_pct", "mean")).reset_index()
real = PRF[PRF.arm == "real development"][["phase", "phenotype", "pct", "mortality_pct"]].rename(
    columns={"pct": "real_pct", "mortality_pct": "real_mortality_pct"})
wide = sumph.pivot_table(index=["phase", "phenotype"], columns="arm", values="pct_mean").reset_index()
wide.columns.name = None
wide = wide.merge(real, on=["phase", "phenotype"])
wide["filt_over_M0"] = wide["M0-filt"] / wide["M0"]
wide["filt_over_real"] = wide["M0-filt"] / wide["real_pct"]
wide["M0_over_real"] = wide["M0"] / wide["real_pct"]
mort = sumph.pivot_table(index=["phase", "phenotype"], columns="arm", values="mortality_mean").reset_index()
mort.columns = ["phase", "phenotype"] + [f"mortality_{c}" for c in mort.columns[2:]]
wide = wide.merge(mort, on=["phase", "phenotype"])
wide.to_csv(OUT / "H5b_phenotype_depletion_summary.csv", index=False)

# ------------------------------------------------------------------ 4. 6b Covid: G0n vs G0n-filt
covbin_extra = ["Intubation"]
rows6b = []
for r in range(1, 11):
    for f in range(1, 6):
        gd = G / "fase6b/CTGAN/G0n" / f"r{r}f{f}_s20261110"
        s10 = pd.read_pickle(gd / "syn_10x_nonfiltrato.pkl").reset_index(drop=True)
        j = json.load(open(G / "fase6b/CTGAN/G0n-filt" / f"r{r}f{f}_s20261110/done.json"))
        n = j["n_train"]
        rr = covid_rules(s10)
        Vb = pd.concat([v.rename(k) for k, v in rr.items()], axis=1).fillna(False).astype(bool)
        bad = Vb.any(axis=1).values
        assert int(bad.sum()) == j["violazioni_10x_qualsiasi"], (r, f)
        acc = np.where(~bad)[0][:5 * n]
        K = acc[-1] + 1 if len(acc) == 5 * n else len(s10)
        yy = s10.Death.astype(int).values
        train = pd.read_pickle(G / "dati_fold" / f"covid_r{r}f{f}" / "train_G0.pkl")
        rec = dict(r=r, f=f, n_train=n, scanned=K, removed=int(bad[:K].sum()),
                   mort_real_train=100 * train.Death.mean(), mort_G0n_5x=100 * yy[:5 * n].mean(),
                   mort_G0n_filt=100 * yy[acc].mean(),
                   p_removed_death=bad[:K][yy[:K] == 1].mean(), p_removed_surv=bad[:K][yy[:K] == 0].mean(),
                   B7_share_of_removed_deaths=(Vb["B7"].values[:K] & bad[:K] & (yy[:K] == 1)).sum() /
                   max(1, (bad[:K] & (yy[:K] == 1)).sum()))
        for c in ["Intubation", "COPD", "Asthma", "Diabetes", "Anticoagulants", "Confusion", "eGFRlt60", "Vomiting",
                  "Diarrhea", "Anosmia", "Hydroxychloroquine", "StatinsPreH", "ACE.i", "ARB.s"]:
            rec[f"{c}_real"] = 100 * (train[c] == 1).mean()
            rec[f"{c}_G0n"] = 100 * (s10[c].values[:5 * n] == 1).mean()
            rec[f"{c}_filt"] = 100 * (s10[c].values[acc] == 1).mean()
        for c, thr in [("ICUlength", 1), ("Age", 80)]:
            rec[f"{c}>={thr}_real"] = 100 * (train[c] >= thr).mean()
            rec[f"{c}>={thr}_G0n"] = 100 * (s10[c].values[:5 * n] >= thr).mean()
            rec[f"{c}>={thr}_filt"] = 100 * (s10[c].values[acc] >= thr).mean()
        eth = train.Ethnicity.astype(str) != "Caucasian"
        rec["non-Caucasian_real"] = 100 * eth.mean()
        rec["non-Caucasian_G0n"] = 100 * (s10.Ethnicity.astype(str).values[:5 * n] != "Caucasian").mean()
        rec["non-Caucasian_filt"] = 100 * (s10.Ethnicity.astype(str).values[acc] != "Caucasian").mean()
        rows6b.append(rec)
R6 = pd.DataFrame(rows6b)
R6["removal_risk_ratio_death_vs_survivor"] = R6.p_removed_death / R6.p_removed_surv
R6.to_csv(OUT / "H6_6b_covid_G0n_vs_filt_per_split.csv", index=False)
s6 = R6.drop(columns=["r", "f"]).agg(["mean", "min", "max"]).T
s6.to_csv(OUT / "H6b_6b_covid_summary.csv")
for rrow in rem:
    pass
REM = pd.DataFrame(rem)
REM = pd.concat([REM, pd.DataFrame([dict(cohort="Covid 6b (mean of 50 splits)", phase="6b", seed="",
                                         scanned=R6.scanned.mean(), removed=R6.removed.mean(),
                                         p_removed_given_death=R6.p_removed_death.mean(),
                                         p_removed_given_survivor=R6.p_removed_surv.mean(),
                                         mortality_scanned_pct=np.nan, mortality_kept_pct=R6.mort_G0n_filt.mean(),
                                         removal_risk_ratio_death_vs_survivor=R6.removal_risk_ratio_death_vs_survivor.mean())])])
REM.to_csv(OUT / "H7_outcome_dependent_removal.csv", index=False)

# ------------------------------------------------------------------ figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for k, ph in enumerate(PH):
    q = PF[(PF.phase == ph) & (PF.model == "LR")]
    for j, arm in enumerate(["M0", "M0-filt", "M1"]):
        qq = q[q.arm == arm]
        axes[k].scatter(qq.cal_intercept, qq.cal_slope, marker="os^"[j], label=arm, s=30)
    t = q[q.arm == "TRTR"]
    axes[k].scatter(t.cal_intercept, t.cal_slope, marker="*", s=120, color="k", label="TRTR")
    axes[k].axvline(0, color="grey", lw=.6); axes[k].axhline(1, color="grey", lw=.6)
    axes[k].set_title(f"{ph}: calibration per seed (LR)"); axes[k].set_xlabel("intercept"); axes[k].set_ylabel("slope")
    axes[k].legend(fontsize=7)
for k, ph in enumerate(PH):
    a_ = agg[(agg.phase == ph) & (agg.model == "LR")].set_index("arm")
    for arm in ARMS:
        axes[2].plot(THR, [a_.loc[arm, f"NB_{t:.2f}"] for t in THR], ["-", "--"][k] + "o", label=f"{arm} {ph}", ms=3)
axes[2].plot(THR, [prev - (1 - prev) * t / (1 - t) for t in THR], "k:", label="treat all")
axes[2].axhline(0, color="grey", lw=.6); axes[2].set_ylim(-0.03, 0.07)
axes[2].set_title("Net benefit (LR, mean over seeds)"); axes[2].set_xlabel("threshold"); axes[2].legend(fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "H_calibration_and_net_benefit.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 6))
w6 = wide[wide.phase == "6c-S"].sort_values("filt_over_M0")
ax.barh(w6.phenotype, w6.filt_over_M0, color="#dd8452", alpha=.8, label="6c-S")
w6c = wide[wide.phase == "6c"].set_index("phenotype").loc[w6.phenotype]
ax.scatter(w6c.filt_over_M0, w6.phenotype, color="#4c72b0", zorder=3, label="6c")
ax.axvline(1, color="k", lw=.7); ax.set_xlabel("frequency in M0-filt / frequency in M0 (mean over seeds)")
ax.set_title("Phenotype retention after the post-generation filter"); ax.legend(); ax.tick_params(axis="y", labelsize=7)
fig.tight_layout(); fig.savefig(FIG / "H_phenotype_retention_filter.png", dpi=150); plt.close(fig)

src = "04_predizione/fase6c[s] predictions; 04_predizione/fase8/riepilogo/t4_equita.csv; 02_generazione/fase6c[s], fase6b"
manifest("H_utility", [dict(output=f"results/H_utility/{f}", script="scripts/h_utility.py", source=src, parameters=p, seed=sd)
                       for f, p, sd in [
                           ("H1_calibration_brier_nb_per_seed.csv", "thresholds 0.05/0.10/0.20/0.30", "none"),
                           ("H1b_calibration_brier_nb_mean.csv", "mean/min/max over seeds", "none"),
                           ("H2_paired_differences_brier_nb.csv", "B=2000 original draw", "20261113"),
                           ("H3_calibration_by_centre_LR_per_seed.csv", "per centre", "none"),
                           ("H3b_calibration_by_centre_LR_summary.csv", "per centre summary", "none"),
                           ("H4_phase8_subgroup_precision.csv", "flags: events<10; AUC CI width>0.30", "none"),
                           ("H5_phenotype_frequency_per_seed.csv", "M0 first 5n of 10x; M0-filt reconstructed", "none"),
                           ("H5b_phenotype_depletion_summary.csv", "mean over seeds", "none"),
                           ("H6_6b_covid_G0n_vs_filt_per_split.csv", "covid_rules re-applied, 50 splits", "none"),
                           ("H6b_6b_covid_summary.csv", "mean/min/max over splits", "none"),
                           ("H7_outcome_dependent_removal.csv", "scanned rows of the 10x sample", "none")]] +
         [dict(output=f"diagnostic_figures/{f}", script="scripts/h_utility.py", source=src, parameters="", seed="")
          for f in ["H_calibration_and_net_benefit.png", "H_phenotype_retention_filter.png"]])
print("done")
