"""FASE 8: tabelle di riepilogo (solo descrittive, nessun test). Output in 04_predizione/fase8/riepilogo/.
t1_spearman_per_split.csv   Spearman TRTR vs TSTR dello stesso split, per braccio e modello (LR, XGB)
t1_spearman_riassunto.csv   media, mediana, minimo, massimo sui 50 split
t2_segno_per_split.csv / t2_segno_riassunto.csv   concordanza di segno dei coefficienti standardizzati dell'elastic net
t3_importanza_media.csv     importanza media sui 50 split per regime, modello e variabile, con rango
t4_equita.csv               AUC, intercetta e slope per sottogruppo con IC 95% bootstrap, segnalazione eventi < 10
Uso: python fase8_riepilogo.py [--test]"""
import sys

from tima_common import *
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

TEST = "--test" in sys.argv
F8 = ROOT / "04_predizione" / ("_test" if TEST else "") / "fase8"
OUT = F8 / "riepilogo"
OUT.mkdir(parents=True, exist_ok=True)
P4 = ROOT / "04_predizione"
SEED6B = 20261110
REF = {"G0": "G0", "G1": "G0", "G0n": "G0", "G0n-filt": "G0",
       "G-raw": "G-raw", "G-cur": "G-cur", "G-TIMA": "G-cur", "G-base-TIMA": "G-cur"}
COORTE = {a: ("COVID" if REF[a] == "G0" else "GIROC") for a in REF}
SPLITS = [(r, f) for r in range(1, 11) for f in range(1, 6)]


def imp(regime, arm, r, f):
    p = F8 / "shap" / regime / arm / f"r{r}f{f}" / "importanza.csv"
    return pd.read_csv(p).set_index("variabile") if p.exists() else None


def coef(regime, arm, r, f):
    if regime == "TRTR":
        d = P4 / "TRTR" / arm / f"r{r}f{f}"
    elif arm in ("G0n", "G0n-filt", "G-base-TIMA"):
        d = P4 / "fase6b" / "TSTR" / arm / f"r{r}f{f}_s{SEED6B}_5x"
    else:
        d = P4 / "TSTR" / "CTGAN" / arm / f"r{r}f{f}_s{SEED}_5x"
    return pd.read_csv(d / "coef_LR.csv").set_index("termine").beta_std


def summ(df, val, keys):
    g = df.groupby(keys)[val]
    return g.agg(n_split="count", media="mean", mediana="median", minimo="min", massimo="max").reset_index()


sp, sg, im = [], [], []
for arm, ref in REF.items():
    for r, f in SPLITS:
        a, b = imp("TRTR", ref, r, f), imp("TSTR", arm, r, f)
        if a is None or b is None:
            continue
        for m in ("LR", "XGB"):
            x, y = a[f"imp_{m}"], b[f"imp_{m}"].reindex(a.index)
            rho = spearmanr(x, y).statistic if x.nunique() > 1 and y.nunique() > 1 else np.nan
            sp.append(dict(coorte=COORTE[arm], braccio=arm, riferimento=f"TRTR {ref}", modello=m, r=r, f=f,
                           variabili=len(x), spearman=rho))
        ca, cb = coef("TRTR", ref, r, f), coef("TSTR", arm, r, f)
        common = ca.index.intersection(cb.index)
        ca, cb = ca[common], cb[common]
        nz = (ca != 0) | (cb != 0)
        sg.append(dict(coorte=COORTE[arm], braccio=arm, riferimento=f"TRTR {ref}", r=r, f=f, termini_comuni=len(common),
                       termini_non_nulli=int(nz.sum()),
                       concordanza_segno=float((np.sign(ca[nz]) == np.sign(cb[nz])).mean()) if nz.any() else np.nan))
regimes = [("TRTR", a) for a in ("G0", "G-raw", "G-cur")] + [("TSTR", a) for a in REF]
for regime, arm in regimes:
    for r, f in SPLITS:
        d = imp(regime, arm, r, f)
        if d is None:
            continue
        for m in ("LR", "XGB"):
            for v, x in d[f"imp_{m}"].items():
                im.append(dict(regime=regime, braccio=arm, modello=m, variabile=v, imp=x))
sp, sg, im = pd.DataFrame(sp), pd.DataFrame(sg), pd.DataFrame(im)
sp.to_csv(OUT / "t1_spearman_per_split.csv", index=False)
summ(sp, "spearman", ["coorte", "braccio", "riferimento", "modello"]).to_csv(OUT / "t1_spearman_riassunto.csv", index=False)
sg.to_csv(OUT / "t2_segno_per_split.csv", index=False)
summ(sg, "concordanza_segno", ["coorte", "braccio", "riferimento"]).to_csv(OUT / "t2_segno_riassunto.csv", index=False)
t3 = im.groupby(["regime", "braccio", "modello", "variabile"]).imp.agg(imp_media="mean", n_split="count").reset_index()
t3["rango"] = t3.groupby(["regime", "braccio", "modello"]).imp_media.rank(ascending=False, method="min").astype(int)
t3.sort_values(["regime", "braccio", "modello", "rango"]).to_csv(OUT / "t3_importanza_media.csv", index=False)
eq = [pd.read_csv(p) for p in sorted((F8 / "equita").glob("*/*/*.csv"))]
if eq:
    pd.concat(eq, ignore_index=True).to_csv(OUT / "t4_equita.csv", index=False)
print(f"riepilogo fase 8: spearman {len(sp)} righe, segno {len(sg)}, importanza {len(t3)}, equità {sum(map(len, eq))}")
