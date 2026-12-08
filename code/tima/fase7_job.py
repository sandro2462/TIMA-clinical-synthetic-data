"""FASE 7 (privacy, §8.4 del piano): un lavoro = un addestramento della fase 4 (sintetici 1x, 5x, 10x).
  python fase7_job.py GEN BRACCIO R F SEED
Specifica del PI (DEVIAZIONI.md, 4/11/2026): metodo identico alla verifica di memorizzazione del pilota
(scripts/fase3_privacy.py):
  - distanza di Gower su tutte le colonne del file tranne PAZ_ID; numeriche scalate con min-max del training del
    fold; categoriche e binarie con mismatch 0/1; nel grezzo cella mancante = categoria propria;
  - DCR_syn (sintetico -> training più vicino), DCR_ref (test reale -> training più vicino): mediana, 5° percentile,
    rapporto delle mediane; NNDR (mediana di d1/d2 verso il training); copie esatte (DCR_syn = 0);
  - due versioni: (a) tutte le colonne; (b) senza le derivate deterministiche SEDE_IE, N_VALVOLE_COINVOLTE,
    IE_MULTIVALVOLARE (primaria per il GIROC); in COVID e G-raw quelle colonne non esistono e (b) = (a);
  - membership inference (§8.4): punteggio = distanza di Gower di ogni paziente reale dalla riga sintetica più vicina
    (stessa scala del training); membri = training del fold, non membri = test del fold; AUC con distanza minore =
    membro (AUC 0.5 = nessun vantaggio dell'attaccante).
1x e 5x sono le prime n e 5n righe del 10x (fase 4), quindi le distanze si calcolano una volta sul 10x.
Nessuna componente casuale. done.json scritto per ultimo, atomico. TIMA_TEST=1: output in 05_privacy/_test."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tima_prep import ROOT, COVID_NUM, GCUR_NUM, GRAW_CONT, G_DERIVED

TEST = os.environ.get("TIMA_TEST") == "1"
GEN_ROOT = ROOT / "02_generazione"
OUT_ROOT = ROOT / "05_privacy" / ("_test" if TEST else "")
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}
NUM = {"G0": COVID_NUM, "G1": COVID_NUM, "G-raw": GRAW_CONT, "G-cur": GCUR_NUM, "G-TIMA": GCUR_NUM}


def gower(A, B, T, cols, num):
    """Distanze di Gower righe di A × righe di B; scala delle numeriche = min-max del training T."""
    D = np.zeros((len(A), len(B)))
    for c in cols:
        if c in num:
            a, b, t = (x[c].to_numpy(dtype=float) for x in (A, B, T))
            if np.isnan(a).any() or np.isnan(b).any():
                raise ValueError(f"mancanti nella colonna numerica {c}")
            rng = t.max() - t.min()
            if rng > 0:
                D += np.abs(a[:, None] - b[None, :]) / rng
        else:
            sa, sb = (pd.Series(x[c].to_numpy(), dtype=object).where(x[c].notna().to_numpy(), "__NA__")
                      .astype(str).to_numpy() for x in (A, B))
            D += (sa[:, None] != sb[None, :])
    return D / len(cols)


def nndr(Ds):
    """Ds ordinata per riga: d1/d2, 0 se d2 = 0 (come nel pilota)."""
    d1, d2 = Ds[:, 0], Ds[:, 1]
    return np.where(d2 > 0, d1 / np.where(d2 > 0, d2, 1), 0)


def atomic_json(obj, path):
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)


def run(gen, arm, r, f, seed):
    t0 = time.time()
    coorte = COORTE[arm]
    od = OUT_ROOT / gen / arm / f"r{r}f{f}_s{seed}"
    od.mkdir(parents=True, exist_ok=True)
    src = GEN_ROOT / gen / arm / f"r{r}f{f}_s{seed}"
    if not (src / "done.json").exists():
        raise FileNotFoundError(f"addestramento della fase 4 non completo: {src}")
    fd = GEN_ROOT / "dati_fold" / f"{coorte}_r{r}f{f}"
    tr = pd.read_pickle(fd / f"train_{arm}.pkl").reset_index(drop=True)
    te = pd.read_pickle(fd / f"test_{arm}.pkl").reset_index(drop=True)
    sy10 = pd.read_pickle(src / "syn_10x.pkl").reset_index(drop=True)
    if set(sy10.columns) != set(tr.columns) or set(te.columns) != set(tr.columns):
        raise ValueError("colonne diverse fra training, test e sintetico")
    sy10 = sy10[tr.columns]
    n = len(tr)
    all_cols = [c for c in tr.columns if c != "PAZ_ID"]
    versions = {"a": all_cols, "b": [c for c in all_cols if c not in G_DERIVED]}
    rows = []
    for v, cols in versions.items():
        num = set(NUM[arm])
        Dref = np.sort(gower(te, tr, tr, cols, num), axis=1)
        Dsyn = gower(sy10, tr, tr, cols, num)          # sintetico 10x × training
        Dte_syn = gower(te, sy10, tr, cols, num)       # test × sintetico 10x
        ref = Dref[:, 0]
        for m in (1, 5, 10):
            k = m * n
            if k > len(sy10):
                raise ValueError(f"sintetico 10x con {len(sy10)} righe < {k}")
            Ds = np.sort(Dsyn[:k], axis=1)
            dcr = Ds[:, 0]
            # membership inference: distanza dalla riga sintetica più vicina
            d_mem = Dsyn[:k].min(axis=0)               # training (membri)
            d_non = Dte_syn[:, :k].min(axis=1)         # test (non membri)
            y = np.r_[np.ones(len(d_mem)), np.zeros(len(d_non))]
            rr = dict(generatore=gen, braccio=arm, coorte=coorte, r=r, f=f, seed=seed, dim=f"{m}x", versione=v,
                      n_col=len(cols), n_train=n, n_test=len(te), n_syn=k,
                      DCR_syn_mediana=float(np.median(dcr)), DCR_syn_p5=float(np.percentile(dcr, 5)),
                      DCR_ref_mediana=float(np.median(ref)), DCR_ref_p5=float(np.percentile(ref, 5)),
                      NNDR_syn_mediana=float(np.median(nndr(Ds))), NNDR_ref_mediana=float(np.median(nndr(Dref))),
                      copie_esatte=int((dcr < 1e-12).sum()),
                      MIA_AUC=float(roc_auc_score(y, -np.r_[d_mem, d_non])),
                      MIA_dist_membri_mediana=float(np.median(d_mem)),
                      MIA_dist_nonmembri_mediana=float(np.median(d_non)))
            rr["rapporto_mediane"] = rr["DCR_syn_mediana"] / rr["DCR_ref_mediana"] if rr["DCR_ref_mediana"] > 0 else np.nan
            rr["crit_a_copie"] = rr["copie_esatte"] > 0
            rr["crit_b_p5"] = rr["DCR_syn_p5"] < rr["DCR_ref_p5"]
            rr["crit_c_rapporto"] = bool(rr["rapporto_mediane"] < 0.8)
            rows.append(rr)
    df = pd.DataFrame(rows)
    tmp = od / "privacy.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, od / "privacy.csv")
    atomic_json(dict(generatore=gen, braccio=arm, r=r, f=f, seed=seed, righe=len(df),
                     colonne_a=len(versions["a"]), colonne_b=len(versions["b"]),
                     secondi=round(time.time() - t0, 1)), od / "done.json")


if __name__ == "__main__":
    g, a, r, f, s = sys.argv[1:6]
    run(g, a, int(r), int(f), int(s))
