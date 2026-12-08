"""SENSIBILITÀ ESPLORATIVA POST HOC S1-S2 sul braccio G-raw (DEVIAZIONI.md, 11/11/2026): report descrittivo.
Sola lettura dei risultati di fase 6, fase 6b e 6s. Nessun test, nessun IC, nessun p: solo statistiche descrittive e
differenze fra medie. Stesse definizioni delle fasi 6 e 6b (calib e scaled Brier copiati da fase6b_report.py).
Output in 04_predizione/sensibilita_graw/riepilogo/:
  r1_auc.csv                AUC per split: media, DS, non stimabili; cv_auc; slope e intercetta per split (mediana)
  r2_calibrazione.csv       intercetta, slope, Brier, scaled Brier su predizioni riunite per ripetizione (media, min, max)
  r3_distribuzione_auc.csv  distribuzione dell'AUC per split
  r4_differenze_medie.csv   differenze fra medie (AUC appaiata per split, slope e scaled Brier riuniti)
  r5_qualita.csv            decessi nel sintetico, predittori, termini, avvisi di convergenza
Uso: TIMA_THREADS=2 python fase6s_report.py"""
import json

from tima_common import *   # limiti di thread
import numpy as np
import pandas as pd

P = ROOT / "04_predizione"
OUT = P / "sensibilita_graw" / "riepilogo"
OUT.mkdir(parents=True, exist_ok=True)
S6B = 20261110
SPLITS = [(r, f) for r in range(1, 11) for f in range(1, 6)]
# (etichetta, regime, braccio)
CFG = [("TSTR G-raw", "TSTR", "G-raw"), ("TSTR S1", "TSTR", "S1"), ("TSTR S2", "TSTR", "S2"),
       ("TSTR G-cur", "TSTR", "G-cur"), ("TSTR G-TIMA", "TSTR", "G-TIMA"), ("TSTR G-base-TIMA", "TSTR", "G-base-TIMA"),
       ("TRTR grezzo", "TRTR", "G-raw"), ("TRTR S1", "TRTR", "S1"), ("TRTR S2", "TRTR", "S2"),
       ("TRTR curato", "TRTR", "G-cur")]


def jdir(regime, arm, r, f):
    if arm in ("S1", "S2"):
        return P / "sensibilita_graw" / regime / arm / (f"r{r}f{f}_s{SEED}_5x" if regime == "TSTR" else f"r{r}f{f}")
    if arm == "G-base-TIMA":
        return P / "fase6b" / regime / arm / f"r{r}f{f}_s{S6B}_5x"
    if regime == "TRTR":
        return P / "TRTR" / arm / f"r{r}f{f}"
    return P / regime / "CTGAN" / arm / f"r{r}f{f}_s{SEED}_5x"


def job(regime, arm, r, f):
    d = jdir(regime, arm, r, f)
    j = json.load(open(d / "done.json"))
    if not j.get("stimabile", True):
        return d, None
    return d, (j["modelli"]["LR"] if "modelli" in j else j), j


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


r1, r2, r3, r5, per_split, pooled = [], [], [], [], {}, {}
for lab, reg, arm in CFG:
    rows = []
    for r, f in SPLITS:
        d, m, j = job(reg, arm, r, f)
        rows.append(dict(r=r, f=f, auc=np.nan if m is None else m["auc"],
                         cv_auc=np.nan if m is None else m.get("cv_auc", j.get("cv_auc")),
                         cal_slope=np.nan if m is None else m["cal_slope"],
                         cal_intercept=np.nan if m is None else m["cal_intercept"],
                         scaled_brier=np.nan if m is None else m["scaled_brier"],
                         eventi_sint=j.get("eventi_sint", np.nan), predittori=j.get("predittori", np.nan),
                         termini=j.get("termini", np.nan),
                         avvisi=(m or {}).get("avvisi_convergenza", j.get("avvisi_convergenza", np.nan))))
    s = pd.DataFrame(rows)
    per_split[lab] = s.set_index(["r", "f"])
    x = s.auc.dropna()
    r1.append(dict(braccio=lab, n=len(x), non_stimabili=int(s.auc.isna().sum()), auc_media=x.mean(), auc_ds=x.std(ddof=1),
                   cv_auc_media=s.cv_auc.mean(), slope_split_mediana=s.cal_slope.median(),
                   intercetta_split_mediana=s.cal_intercept.median(), scaled_brier_split_media=s.scaled_brier.mean()))
    r3.append(dict(braccio=lab, n=len(x), min=x.min(), q1=x.quantile(.25), mediana=x.median(), q3=x.quantile(.75),
                   max=x.max(), sotto_065=int((x < .65).sum()), sotto_050=int((x < .5).sum())))
    r5.append(dict(braccio=lab, eventi_sint_mediana=s.eventi_sint.median(), eventi_sint_min=s.eventi_sint.min(),
                   predittori=s.predittori.median(), termini=s.termini.median(), avvisi_convergenza_tot=s.avvisi.sum()))
    vals = []
    for r in range(1, 11):
        parts = []
        for f in range(1, 6):
            d, m, j = job(reg, arm, r, f)
            if m is None:
                break
            parts.append(pd.read_csv(d / "pred_LR.csv"))
        if len(parts) < 5:
            continue
        pr = pd.concat(parts).sort_values("PAZ_ID")
        y, p = pr.y.values, pr.p.values
        ci, cs = calib(y, p)
        br, prev = np.mean((p - y) ** 2), y.mean()
        vals.append(dict(cal_intercept=ci, cal_slope=cs, brier=br, scaled_brier=1 - br / (prev * (1 - prev))))
    v = pd.DataFrame(vals)
    pooled[lab] = v.mean()
    r2.append(dict(braccio=lab, ripetizioni=len(v), **v.mean().to_dict(),
                   **{c + "_min": v[c].min() for c in v.columns}, **{c + "_max": v[c].max() for c in v.columns}))

r4 = []
for a, b in [("TSTR S1", "TSTR G-raw"), ("TSTR S2", "TSTR G-raw"), ("TSTR S2", "TSTR S1"),
             ("TSTR S1", "TSTR G-cur"), ("TSTR S2", "TSTR G-cur"), ("TSTR S1", "TSTR G-base-TIMA"),
             ("TSTR S2", "TSTR G-base-TIMA"), ("TRTR S1", "TRTR grezzo"), ("TRTR S2", "TRTR grezzo"),
             ("TRTR S2", "TRTR S1"), ("TRTR S1", "TRTR curato"), ("TRTR S2", "TRTR curato"),
             ("TSTR S1", "TRTR S1"), ("TSTR S2", "TRTR S2"), ("TSTR G-raw", "TRTR grezzo")]:
    dd = (per_split[a].auc - per_split[b].auc).dropna()
    r4.append(dict(confronto=f"{a} - {b}", n_split_appaiati=len(dd), diff_auc_media=dd.mean(),
                   split_a_maggiore=int((dd > 0).sum()),
                   diff_slope_riunita=pooled[a].cal_slope - pooled[b].cal_slope,
                   diff_intercetta_riunita=pooled[a].cal_intercept - pooled[b].cal_intercept,
                   diff_scaled_brier_riunito=pooled[a].scaled_brier - pooled[b].scaled_brier))

for nm, t in [("r1_auc", r1), ("r2_calibrazione", r2), ("r3_distribuzione_auc", r3), ("r4_differenze_medie", r4),
              ("r5_qualita", r5)]:
    pd.DataFrame(t).to_csv(OUT / f"{nm}.csv", index=False)
    print(f"\n== {nm}\n" + pd.DataFrame(t).round(3).to_string(index=False), flush=True)
