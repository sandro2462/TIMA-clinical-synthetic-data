"""FASE 6b: riepilogo (ADDENDUM_FASE_6B.md, sezioni 3-4). Sola lettura dei risultati delle fasi 6, esplorativa e 6b.
Output in 04_predizione/fase6b/riepilogo/:
  c1_confermative.csv        H1b, H2b, H3b, H3c in ordine gerarchico (CTGAN, TSTR, LR, 5x)
  c2_confronti_descrittivi.csv  stessi confronti con XGB, RF e in TRSTR; distanza da TRTR; replica esplorativa
  s1_regole.csv / s1_regole_per_file.csv   righe impossibili per regola prima e dopo il filtro
  s2_righe_prevalenza.csv    righe rimaste, prevalenza dei decessi prima/dopo, reali
  s3_calibrazione.csv        intercetta, slope, Brier, scaled Brier (predizioni riunite per ripetizione)
  s4_decision_curve.csv      net benefit per soglia 0.05-0.40
  s5_auc.csv                 AUC per braccio, regime, modello (media, DS, n, non stimabili)
  s6_distribuzione_auc.csv   distribuzione dell'AUC per split (TSTR LR 5x)
Statistica (addendum 3): ΔAUC appaiate sui 50 split. Non inferiorità: limite inferiore dell'IC 95% bilaterale corretto
di Nadeau-Bengio > -0.03. Superiorità: t corretto di Nadeau-Bengio unilaterale, alfa 0.025. Bootstrap per split
(2000 repliche, come fase 6 corretta) come conferma. Gerarchia H1b -> H2b -> H3b -> H3c.
Uso: TIMA_THREADS=2 python fase6b_report.py"""
import json

from tima_common import *   # limiti di thread
from tima_common import covid_rules, giroc_rules, giroc_allowed_cats
from tima_prep import cur_extra_rules
import numpy as np
import pandas as pd
from scipy import stats

P = ROOT / "04_predizione"
G = ROOT / "02_generazione"
OUT = P / "fase6b" / "riepilogo"
OUT.mkdir(parents=True, exist_ok=True)
S6B, MODELS, B, MARGIN = 20261110, ["LR", "XGB", "RF"], 2000, -0.03
THR = np.round(np.arange(0.05, 0.4001, 0.01), 2)
SPLITS = [(r, f) for r in range(1, 11) for f in range(1, 6)]
COORTE = {"G0n": "covid", "G0n-filt": "covid", "G1": "covid", "G0": "covid", "G0-filt": "covid",
          "G-base-TIMA": "giroc", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc", "G-cur-filt": "giroc"}
TRTR_SCH = {"covid": "G0", "giroc": "G-cur"}
NEW = ["G0n", "G0n-filt", "G-base-TIMA"]
OLD = ["G0", "G1", "G-raw", "G-cur", "G-TIMA"]


def jdir(regime, arm, r, f):
    """cartella del lavoro: 6b, fase 6 (seed principale) o esplorativa (solo TSTR LR)."""
    if arm in NEW:
        return P / "fase6b" / regime / arm / f"r{r}f{f}_s{S6B}_5x"
    if arm in ("G0-filt", "G-cur-filt"):
        return P / "esplorativa_filtro" / arm / f"r{r}f{f}" if regime == "TSTR" else None
    if regime == "TRTR":
        return P / "TRTR" / arm / f"r{r}f{f}"
    return P / regime / "CTGAN" / arm / f"r{r}f{f}_s{SEED}_5x"


_c = {}


def job(regime, arm, r, f):
    k = (regime, arm, r, f)
    if k not in _c:
        d = jdir(regime, arm, r, f)
        _c[k] = None if d is None or not (d / "done.json").exists() else (d, json.load(open(d / "done.json")))
    return _c[k]


def auc(regime, arm, mo, r, f):
    j = job(regime, arm, r, f)
    if j is None or not j[1].get("stimabile", True):
        return np.nan
    if "modelli" in j[1]:
        return j[1]["modelli"][mo]["auc"]
    return j[1]["auc"] if mo == "LR" else np.nan       # esplorativa: solo LR


def pred(regime, arm, mo, r, f):
    j = job(regime, arm, r, f)
    if j is None or not j[1].get("stimabile", True) or not (j[0] / f"pred_{mo}.csv").exists():
        return None
    return pd.read_csv(j[0] / f"pred_{mo}.csv").sort_values("PAZ_ID").reset_index(drop=True)


def ratio(coorte, r, f):
    t = job("TRTR", TRTR_SCH[coorte], r, f)[1]
    return t["n_test"] / t["n_train"]


def make_boot(coorte):
    """identica a fase6_report.make_boot (stessi pazienti, stesso seed, stessa estrazione)."""
    pr = pd.concat([pd.read_csv(jdir("TRTR", TRTR_SCH[coorte], 1, f) / "pred_LR.csv") for f in range(1, 6)])
    ids, y = pr.PAZ_ID.values, pr.y.values
    rng = np.random.default_rng(SEED)
    W = np.zeros((B, len(ids)))
    for cls in (1, 0):
        ii = np.where(y == cls)[0]
        dr = rng.choice(ii, (B, len(ii)))
        for b in range(B):
            W[b] += np.bincount(dr[b], minlength=len(ids))
    return W, {p: k for k, p in enumerate(ids)}


def wauc(W, pos, pr):
    k = np.array([pos[p] for p in pr.PAZ_ID.values])
    y, s = pr.y.values, pr.p.values
    w = W[:, k]
    i1, i0 = y == 1, y == 0
    K = (s[i1][:, None] > s[i0][None, :]) + 0.5 * (s[i1][:, None] == s[i0][None, :])
    num = np.einsum("bi,ij,bj->b", w[:, i1], K, w[:, i0])
    den = w[:, i1].sum(1) * w[:, i0].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


BOOT = {c: make_boot(c) for c in ("covid", "giroc")}


def compare(regA, a, regB, b, mo):
    coorte = COORTE[a]
    d, sa, sb, rt, bd = [], [], [], [], []
    for r, f in SPLITS:
        x, y = auc(regA, a, mo, r, f), auc(regB, b, mo, r, f)
        if np.isnan(x) or np.isnan(y):
            continue
        d.append(x - y); sa.append(x); sb.append(y); rt.append(ratio(coorte, r, f))
        pa, pb = pred(regA, a, mo, r, f), pred(regB, b, mo, r, f)
        assert (pa.PAZ_ID.values == pb.PAZ_ID.values).all() and (pa.y.values == pb.y.values).all()
        W, pos = BOOT[coorte]
        bd.append(wauc(W, pos, pa) - wauc(W, pos, pb))
    J = len(d)
    res = dict(split_usati=J)
    if J < 2:
        return res
    d = np.array(d)
    se = np.sqrt((1 / J + np.mean(rt)) * np.var(d, ddof=1))
    t = d.mean() / se
    tq = stats.t.ppf(0.975, J - 1)
    boot = np.nanmean(np.vstack(bd), axis=0)
    res.update(auc_A=np.mean(sa), auc_B=np.mean(sb), dAUC=d.mean(), nb_se=se, nb_ic_lo=d.mean() - tq * se,
               nb_ic_hi=d.mean() + tq * se, nb_t=t, nb_p_bilaterale=float(2 * stats.t.sf(abs(t), J - 1)),
               nb_p_unilaterale_sup=float(stats.t.sf(t, J - 1)),
               nb_p_noninf=float(stats.t.sf((d.mean() - MARGIN) / se, J - 1)),
               boot_ic_lo=float(np.nanpercentile(boot, 2.5)), boot_ic_hi=float(np.nanpercentile(boot, 97.5)),
               boot_quota_sopra_margine=float(np.nanmean(boot > MARGIN)), boot_quota_sopra_0=float(np.nanmean(boot > 0)),
               A_meglio=int((d > 0).sum()))
    return res


# ------------------------------------------------------------------ 1. confermative
HYP = [("H1b", "non inferiorità", "G0n-filt", "G0n"), ("H2b", "superiorità", "G0n-filt", "G1"),
       ("H3b", "non inferiorità", "G-base-TIMA", "G-raw"), ("H3c", "superiorità", "G-base-TIMA", "G-cur")]
rows, still = [], True
for h, tipo, a, b in HYP:
    c = compare("TSTR", a, "TSTR", b, "LR")
    ok = (c["nb_ic_lo"] > MARGIN) if tipo == "non inferiorità" else (c["nb_p_unilaterale_sup"] < 0.025)
    rows.append(dict(ipotesi=h, tipo=tipo, confronto=f"{a} - {b}", **c, confermata=bool(ok),
                     stato="confermativa" if still else "descrittiva (gerarchia ferma)"))
    still = still and ok
C1 = pd.DataFrame(rows)
C1.to_csv(OUT / "c1_confermative.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(C1.round(4).T.to_string())

# ------------------------------------------------------------------ 2. confronti descrittivi
rows = []
for reg in ["TSTR", "TRSTR"]:
    for mo in MODELS:
        for h, tipo, a, b in HYP:
            rows.append(dict(regime=reg, modello=mo, confronto=f"{a} - {b}", rif=h, **compare(reg, a, reg, b, mo)))
        for a in NEW:
            rows.append(dict(regime=reg, modello=mo, confronto=f"{a} - TRTR", rif="",
                             **compare(reg, a, "TRTR", TRTR_SCH[COORTE[a]], mo)))
        for a, b in [("G-base-TIMA", "G-TIMA"), ("G0n", "G0")]:
            rows.append(dict(regime=reg, modello=mo, confronto=f"{a} - {b}", rif="", **compare(reg, a, reg, b, mo)))
for a, b in [("G0n-filt", "G0-filt"), ("G-base-TIMA", "G-cur-filt")]:       # replica dell'esplorativa (solo LR)
    rows.append(dict(regime="TSTR", modello="LR", confronto=f"{a} - {b}", rif="replica esplorativa", **compare("TSTR", a, "TSTR", b, "LR")))
C2 = pd.DataFrame(rows)
C2.to_csv(OUT / "c2_confronti_descrittivi.csv", index=False)
print("confronti descrittivi:", len(C2), flush=True)

# ------------------------------------------------------------------ 3. regole, righe, prevalenza
reg_rows, rp = [], []
for arm in ["G0n", "G-base-TIMA"]:
    coorte = COORTE[arm]
    outc = OUTCOME[coorte]
    for r, f in SPLITS:
        gd = G / "fase6b" / "CTGAN" / arm / f"r{r}f{f}_s{S6B}"
        j = json.load(open(gd / "done.json"))
        filt_dir = G / "fase6b" / "CTGAN" / ("G0n-filt" if arm == "G0n" else arm) / f"r{r}f{f}_s{S6B}"
        fl = pd.read_pickle(filt_dir / "syn_5x.pkl")
        train = pd.read_pickle(G / "dati_fold" / f"{coorte}_r{r}f{f}" / f"train_{TRTR_SCH[coorte]}.pkl")
        if coorte == "covid":
            rr = covid_rules(fl)
        else:
            rr = giroc_rules(fl, giroc_allowed_cats(train))
        after = {k: int(rr[k].fillna(False).sum()) for k in j["violazioni_10x"]}
        for k in j["violazioni_10x"]:
            reg_rows.append(dict(braccio=arm, r=r, f=f, regola=k, viol_10x=j["violazioni_10x"][k], righe_10x=j["righe_10x"],
                                 viol_5x_nonfiltrato=j["violazioni_5x_nonfiltrato"][k], righe_5x=5 * j["n_train"],
                                 viol_dopo_filtro=after[k], righe_filtrato=len(fl)))
        reg_rows.append(dict(braccio=arm, r=r, f=f, regola="QUALSIASI", viol_10x=j["violazioni_10x_qualsiasi"], righe_10x=j["righe_10x"],
                             viol_5x_nonfiltrato=j["violazioni_5x_nonfiltrato_qualsiasi"], righe_5x=5 * j["n_train"],
                             viol_dopo_filtro=int(pd.concat([rr[k].fillna(False).astype(bool) for k in j["violazioni_10x"]],
                                                            axis=1).any(axis=1).sum()), righe_filtrato=len(fl)))
        rp.append(dict(braccio=arm, r=r, f=f, n_train=j["n_train"], prev_reale_train=j["prev_reale_train"],
                       pct_accettate_10x=j["pct_accettate_10x"], righe_5x_filtrato=j["righe_5x_filtrato"],
                       rapporto_filtrato_su_n=j["righe_5x_filtrato"] / j["n_train"], sotto_5x=j["sotto_5x"],
                       prev_5x_nonfiltrato=j["prev_5x_nonfiltrato"], prev_5x_filtrato=j["prev_5x_filtrato"],
                       decessi_5x_nonfiltrato=j["decessi_5x_nonfiltrato"], decessi_5x_filtrato=j["decessi_5x_filtrato"]))
R1 = pd.DataFrame(reg_rows)
R1.to_csv(OUT / "s1_regole_per_file.csv", index=False)
s1 = R1.groupby(["braccio", "regola"], sort=False).agg(viol_10x=("viol_10x", "sum"), righe_10x=("righe_10x", "sum"),
                                                       viol_5x=("viol_5x_nonfiltrato", "sum"), righe_5x=("righe_5x", "sum"),
                                                       viol_dopo=("viol_dopo_filtro", "sum")).reset_index()
s1["pct_10x"] = 100 * s1.viol_10x / s1.righe_10x
s1["pct_5x_nonfiltrato"] = 100 * s1.viol_5x / s1.righe_5x
s1.to_csv(OUT / "s1_regole.csv", index=False)
R2 = pd.DataFrame(rp)
R2.to_csv(OUT / "s2_righe_prevalenza_per_file.csv", index=False)
s2 = R2.groupby("braccio").agg(file=("r", "size"), pct_accettate_media=("pct_accettate_10x", "mean"),
                               pct_accettate_min=("pct_accettate_10x", "min"), pct_accettate_max=("pct_accettate_10x", "max"),
                               file_sotto_5x=("sotto_5x", "sum"), rapporto_min=("rapporto_filtrato_su_n", "min"),
                               rapporto_mediana=("rapporto_filtrato_su_n", "median"),
                               prev_prima_media=("prev_5x_nonfiltrato", "mean"), prev_prima_min=("prev_5x_nonfiltrato", "min"),
                               prev_prima_max=("prev_5x_nonfiltrato", "max"), prev_dopo_media=("prev_5x_filtrato", "mean"),
                               prev_dopo_min=("prev_5x_filtrato", "min"), prev_dopo_max=("prev_5x_filtrato", "max"),
                               prev_reale_media=("prev_reale_train", "mean"), decessi_dopo_min=("decessi_5x_filtrato", "min")).reset_index()
s2.to_csv(OUT / "s2_righe_prevalenza.csv", index=False)
print(s2.round(2).T.to_string(), flush=True)

# ------------------------------------------------------------------ 4. AUC, calibrazione, decision curve
def calib(y, p):
    o = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    a = 0.0
    for _ in range(100):
        q = 1 / (1 + np.exp(-(a + o))); s = np.sum(y - q) / np.sum(q * (1 - q)); a += s
        if abs(s) < 1e-10:
            break
    X = np.column_stack([np.ones(len(p)), o]); b = np.zeros(2)
    for _ in range(100):
        q = 1 / (1 + np.exp(-X @ b)); H = X.T @ (X * (q * (1 - q))[:, None])
        s = np.linalg.solve(H + 1e-12 * np.eye(2), X.T @ (y - q)); b += s
        if np.abs(s).max() < 1e-10:
            break
    return a, b[1]


def net_benefit(y, p):
    n = len(y)
    return np.array([np.sum((p >= t) & (y == 1)) / n - np.sum((p >= t) & (y == 0)) / n * t / (1 - t) for t in THR])


s3, s4, s5 = [], [], []
CFG = [(reg, a) for reg in ("TSTR", "TRSTR") for a in NEW + OLD] + [("TRTR", s) for s in ("G0", "G-cur", "G-raw")]
for reg, a in CFG:
    for mo in MODELS:
        aucs = [auc(reg, a, mo, r, f) for r, f in SPLITS]
        slopes = [job(reg, a, r, f)[1]["modelli"][mo]["cal_slope"] for r, f in SPLITS
                  if job(reg, a, r, f) and job(reg, a, r, f)[1].get("stimabile", True)]
        s5.append(dict(regime=reg, braccio=a, modello=mo, n=int(np.sum(~np.isnan(aucs))), non_stimabili=int(np.sum(np.isnan(aucs))),
                       auc_media=np.nanmean(aucs), auc_ds=np.nanstd(aucs, ddof=1), cal_slope_split_mediana=np.median(slopes)))
        vals, nbs, alls = [], [], []
        for r in range(1, 11):
            parts = [pred(reg, a, mo, r, f) for f in range(1, 6)]
            if any(x is None for x in parts):
                continue
            pr = pd.concat(parts)
            y, p = pr.y.values, pr.p.values
            ci, cs = calib(y, p)
            br, prev = np.mean((p - y) ** 2), y.mean()
            vals.append(dict(cal_intercept=ci, cal_slope=cs, brier=br, scaled_brier=1 - br / (prev * (1 - prev))))
            nbs.append(net_benefit(y, p)); alls.append(prev - (1 - prev) * THR / (1 - THR))
        if vals:
            v = pd.DataFrame(vals)
            s3.append(dict(regime=reg, braccio=a, modello=mo, ripetizioni=len(v), **v.mean().to_dict(),
                           **{c + "_min": v[c].min() for c in v.columns}, **{c + "_max": v[c].max() for c in v.columns}))
            for t, x, z in zip(THR, np.mean(nbs, axis=0), np.mean(alls, axis=0)):
                s4.append(dict(regime=reg, braccio=a, modello=mo, soglia=t, net_benefit=x, tratta_tutti=z))
        else:
            s3.append(dict(regime=reg, braccio=a, modello=mo, ripetizioni=0))
pd.DataFrame(s3).to_csv(OUT / "s3_calibrazione.csv", index=False)
pd.DataFrame(s4).to_csv(OUT / "s4_decision_curve.csv", index=False)
pd.DataFrame(s5).to_csv(OUT / "s5_auc.csv", index=False)

# ------------------------------------------------------------------ 5. distribuzione dell'AUC per split
s6 = []
for a in ["G0n", "G0n-filt", "G-base-TIMA", "G1", "G-TIMA", "G0", "G-cur", "G-raw", "G0-filt", "G-cur-filt"]:
    x = np.array([auc("TSTR", a, "LR", r, f) for r, f in SPLITS])
    x = x[~np.isnan(x)]
    s6.append(dict(braccio=a, n=len(x), min=x.min(), q1=np.percentile(x, 25), mediana=np.median(x), q3=np.percentile(x, 75),
                   max=x.max(), sotto_065=int((x < 0.65).sum()), sotto_050=int((x < 0.5).sum())))
pd.DataFrame(s6).to_csv(OUT / "s6_distribuzione_auc.csv", index=False)
print("fatto")
