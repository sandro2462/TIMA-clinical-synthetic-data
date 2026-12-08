"""Rigenera ed esporta le STESSE risposte simulate usate da realismo_misto.py --simula (stesso seed, stesso ordine
di estrazione), per poterle analizzare con glmer (lme4) in R. Solo risposte simulate: nessuna risposta reale.

Controllo di identità: su alcune repliche per scenario si ristima il modello di statsmodels (Laplace) e si confronta
b1 con quello salvato in SIMULATO_repliche.csv; deve coincidere (tolleranza 1e-6 per l'ottimizzatore numerico).

Output: 06_realismo/simulazione/SIMULATO_risposte.csv.gz (solo profili sintetici, quelli usati dal modello)
Uso: python realismo_esporta_simulate.py [--rep 500]   (ambiente GIANMARCONEJMAI_REALISMO)"""
import argparse

import numpy as np
import pandas as pd

import realismo_misto as rm

ap = argparse.ArgumentParser()
ap.add_argument("--rep", type=int, default=500)
rep = ap.parse_args().rep
out = rm.ROOT / "06_realismo" / "simulazione"
rng = np.random.default_rng(rm.SEED_SIM)
DIS = {"Appendice (10 valutatori; 30 + 30 sintetici, 40 reali)": dict(n_val=10, n_rif=30, n_conf=30, n_reali=40),
       "Piano §10 (5 valutatori; 60 + 60 sintetici, 60 reali)": dict(n_val=5, n_rif=60, n_conf=60, n_reali=60)}
PAR = dict(b0=0.4, s_val=0.5, s_prof=0.7)
saved = pd.read_csv(out / "SIMULATO_repliche.csv")
saved = saved[saved.metodo == "map"].set_index(["disegno", "b1_vero", "rep"]).b1
parts, maxdiff, nchk = [], 0.0, 0
big = rm.simula(rng, 40, 300, 300, 0, b1=-0.8, **PAR)
big["scenario"], big["disegno"], big["b1_vero"], big["rep"] = 0, "dataset grande", -0.8, 0
g = pd.read_csv(out / "SIMULATO_recupero_parametri.csv")
maxdiff = abs(rm.fit(big, "rif", "conf").b1.iloc[0] - g[g.metodo == "map"].b1.iloc[0]); nchk += 1
parts.append(big)
sc = 0
for dis, kw in DIS.items():
    for b1 in (0.0, -0.8):
        sc += 1
        for i in range(rep):
            d = rm.simula(rng, b1=b1, **kw, **PAR)
            if i in (0, 1, rep - 1):
                b = rm.fit(d, "rif", "conf").b1.iloc[0]
                maxdiff = max(maxdiff, abs(b - saved[(dis, b1, i)])); nchk += 1
            d = d[d.tipo != "reale"].copy()
            d["scenario"], d["disegno"], d["b1_vero"], d["rep"] = sc, dis, b1, i
            parts.append(d)
D = pd.concat(parts, ignore_index=True)
D.to_csv(out / "SIMULATO_risposte.csv.gz", index=False)
print(f"righe {len(D)}; dataset {D.groupby(['scenario', 'rep']).ngroups}; controllo di identità su {nchk} dataset: "
      f"differenza massima di b1 (Laplace statsmodels) rispetto al salvato = {maxdiff:.2e}")

# tolleranza 1e-6: l'ottimizzatore numerico non è riproducibile al bit fra esecuzioni con un numero diverso di thread
assert maxdiff < 1e-6, "le risposte rigenerate NON coincidono con quelle della prova originale"
