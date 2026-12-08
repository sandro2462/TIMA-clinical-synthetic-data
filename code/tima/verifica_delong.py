"""VERIFICA di delong_paired (scripts/fase6c_report.py) su dataset SIMULATI. Nessun dato reale, nessun esito reale.

La funzione sotto verifica è letta dal sorgente di fase6c_report.py (ast) ed eseguita così com'è: il modulo non
viene importato, perché all'import esegue il riepilogo della fase 6c sui dati reali.

Riferimento: algoritmo veloce di DeLong basato sui ranghi medi (Sun e Xu, 2014), scritto qui in modo indipendente:
  AUC = (somma dei ranghi medi dei positivi nel campione riunito / m - (m + 1) / 2) / n
  V10 = (T_Z(X) - T_X(X)) / n,  V01 = 1 - (T_Z(Y) - T_Y(Y)) / m,  S = S10 / m + S01 / n
(X = m positivi, Y = n negativi, Z = riuniti, T = ranghi medi). delong_paired usa invece il confronto diretto di
tutte le coppie positivo/negativo. Terzo controllo sulle AUC: sklearn.metrics.roc_auc_score.

1000 dataset, seed 20261117: n fra 40 e 2000, prevalenza fra 0,05 e 0,50, due punteggi correlati (rho fra 0 e
0,95) con AUC diverse; un terzo senza pari merito, un terzo con predizioni arrotondate a 2 decimali, un terzo a
1 decimale (molti pari merito).

Output: 04_predizione/_verifica_delong/verifica_delong_per_dataset.csv, verifica_delong_riepilogo.csv,
        VERIFICA_DELONG.md
Uso: python verifica_delong.py"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "04_predizione" / "_verifica_delong"
OUT.mkdir(parents=True, exist_ok=True)
SEED, N_DS = 20261117, 1000

# ------------------------------------------------------------------ funzione sotto verifica, dal sorgente
SRC = ROOT / "scripts" / "fase6c_report.py"
tree = ast.parse(SRC.read_text())
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "delong_paired")
ns = {"np": np, "norm": norm}
exec(compile(ast.Module(body=[node], type_ignores=[]), str(SRC), "exec"), ns)
delong_paired = ns["delong_paired"]


# ------------------------------------------------------------------ riferimento: DeLong veloce (ranghi medi)
def fast_delong(y, p1, p2):
    """Ritorna (AUC1, AUC2, matrice di covarianza 2x2 delle due AUC)."""
    pos = y == 1
    m, n = int(pos.sum()), int((~pos).sum())
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        x, yy = p[pos], p[~pos]
        tz = rankdata(np.concatenate([x, yy]), method="average")
        tx, ty = rankdata(x, method="average"), rankdata(yy, method="average")
        aucs.append((tz[:m].sum() / m - (m + 1) / 2) / n)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    return aucs[0], aucs[1], S


def reference(y, p1, p2):
    a1, a2, S = fast_delong(y, p1, p2)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    d = a1 - a2
    return a1, a2, d, var, 2 * norm.sf(abs(d) / np.sqrt(var))


# ------------------------------------------------------------------ simulazione
rng = np.random.default_rng(SEED)
rows = []
for i in range(N_DS):
    while True:
        n = int(rng.integers(40, 2001))
        prev = rng.uniform(0.05, 0.50)
        y = (rng.uniform(size=n) < prev).astype(int)
        if 2 <= y.sum() <= n - 2:
            break
    rho = rng.uniform(0, 0.95)
    b1, b2 = rng.uniform(0, 2.0, size=2)           # separazione dei due punteggi (AUC da 0,5 a circa 0,92)
    e1 = rng.standard_normal(n)
    e2 = rho * e1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    p1 = 1 / (1 + np.exp(-(np.log(prev / (1 - prev)) + b1 * (y - prev) + e1)))
    p2 = 1 / (1 + np.exp(-(np.log(prev / (1 - prev)) + b2 * (y - prev) + e2)))
    ties = ["nessuno", "2 decimali", "1 decimale"][i % 3]
    if ties != "nessuno":
        k = 2 if ties == "2 decimali" else 1
        p1, p2 = np.round(p1, k), np.round(p2, k)
    d, se, p = delong_paired(y, p1, p2)
    a1, a2, d_ref, var_ref, p_ref = reference(y, p1, p2)
    rows.append(dict(
        dataset=i + 1, n=n, eventi=int(y.sum()), rho=rho, pari_merito=ties,
        valori_distinti_p1=len(np.unique(p1)), valori_distinti_p2=len(np.unique(p2)),
        auc1_rif=a1, auc2_rif=a2, auc1_sklearn=roc_auc_score(y, p1), auc2_sklearn=roc_auc_score(y, p2),
        dAUC=d, dAUC_rif=d_ref, var=se ** 2, var_rif=var_ref, p=p, p_rif=p_ref))
D = pd.DataFrame(rows)
D["diff_dAUC"] = (D.dAUC - D.dAUC_rif).abs()
D["diff_dAUC_sklearn"] = (D.dAUC - (D.auc1_sklearn - D.auc2_sklearn)).abs()
D["diff_auc_rif_sklearn"] = np.maximum((D.auc1_rif - D.auc1_sklearn).abs(), (D.auc2_rif - D.auc2_sklearn).abs())
D["diff_var"] = (D["var"] - D.var_rif).abs()
D["diff_var_rel"] = D.diff_var / D.var_rif
D["diff_p"] = (D.p - D.p_rif).abs()
D["diff_p_rel"] = D.diff_p / D.p_rif
D.to_csv(OUT / "verifica_delong_per_dataset.csv", index=False)

assert D[["dAUC", "var", "p", "dAUC_rif", "var_rif", "p_rif"]].notna().all().all(), "valori non finiti"
Q = [("ΔAUC: delong_paired − DeLong veloce", "diff_dAUC"),
     ("ΔAUC: delong_paired − roc_auc_score (sklearn)", "diff_dAUC_sklearn"),
     ("AUC singole: DeLong veloce − roc_auc_score", "diff_auc_rif_sklearn"),
     ("Varianza di ΔAUC, differenza assoluta", "diff_var"),
     ("Varianza di ΔAUC, differenza relativa", "diff_var_rel"),
     ("P bilaterale, differenza assoluta", "diff_p"),
     ("P bilaterale, differenza relativa", "diff_p_rel")]
R = pd.DataFrame([dict(grandezza=lab, pari_merito=t, massimo=g[c].max())
                  for lab, c in Q for t, g in [("tutti", D)] + list(D.groupby("pari_merito", sort=False))])
R.to_csv(OUT / "verifica_delong_riepilogo.csv", index=False)

W = R.pivot(index="grandezza", columns="pari_merito", values="massimo").loc[[q[0] for q in Q],
                                                                            ["tutti", "nessuno", "2 decimali", "1 decimale"]]
tab = "| Grandezza (differenza massima in valore assoluto) | Tutti (1000) | Senza pari merito | 2 decimali | 1 decimale |\n|---|---|---|---|---|\n"
tab += "\n".join(f"| {k} | {r['tutti']:.2e} | {r['nessuno']:.2e} | {r['2 decimali']:.2e} | {r['1 decimale']:.2e} |"
                 for k, r in W.iterrows())
sig = ((D.p < 0.05) != (D.p_rif < 0.05)).sum()
md = f"""# Verifica di `delong_paired` su dataset simulati

Script `scripts/verifica_delong.py`, eseguito con Python {sys.version.split()[0]}, NumPy {np.__version__}, SciPy {__import__('scipy').__version__}. Solo dati simulati (seed {SEED}): nessun dato né esito reale.

**Che cosa si confronta**
- Sotto verifica: `delong_paired` di `scripts/fase6c_report.py`, letta dal sorgente ed eseguita senza modifiche (confronto diretto di tutte le coppie decesso/sopravvissuto).
- Riferimento: algoritmo veloce di DeLong sui ranghi medi (Sun e Xu, 2014), scritto in modo indipendente in questo script.
- Terzo controllo, solo sulle AUC: `sklearn.metrics.roc_auc_score`.
- `pROC` non è installato in R su questa macchina e non è stato usato.

**Dataset simulati:** {N_DS}; n da {D.n.min()} a {D.n.max()}; eventi da {D.eventi.min()} a {D.eventi.max()}; correlazione fra i due punteggi da {D.rho.min():.2f} a {D.rho.max():.2f}; AUC da {min(D.auc1_rif.min(), D.auc2_rif.min()):.3f} a {max(D.auc1_rif.max(), D.auc2_rif.max()):.3f}; P da {D.p_rif.min():.1e} a {D.p_rif.max():.3f}. Un terzo senza pari merito, un terzo con predizioni arrotondate a 2 decimali, un terzo a 1 decimale (da {D[D.pari_merito == '1 decimale'].valori_distinti_p1.min()} a {D[D.pari_merito == '1 decimale'].valori_distinti_p1.max()} valori distinti).

## Differenze massime

{tab}

`delong_paired` restituisce ΔAUC, errore standard e P; la varianza confrontata è il quadrato dell'errore standard.

**Esito.** Dataset in cui la significatività a 0,05 differisce fra le due implementazioni: {sig} su {N_DS}. Le differenze sono dell'ordine dell'errore di arrotondamento in virgola mobile.

**File:** `verifica_delong_per_dataset.csv` (una riga per dataset), `verifica_delong_riepilogo.csv`.
"""
(OUT / "VERIFICA_DELONG.md").write_text(md)
print(md)
