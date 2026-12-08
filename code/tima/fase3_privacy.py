"""FASE 3: verifica di memorizzazione sui sintetici del pilota (specifica PI 4/11/2026 sera, DEVIAZIONI.md)."""
import json
from tima_prep import *

OUT = ROOT / "02_generazione" / "pilota"
log = get_logger("fase3", "fase3.log")
NUM = {"G0": COVID_NUM, "G1": COVID_NUM, "G-raw": GRAW_CONT, "G-cur": GCUR_NUM, "G-TIMA": GCUR_NUM}


def gower_to_train(A, T, num):
    """Matrice di distanze di Gower righe di A × righe di T (T = training del fold)."""
    cols = [c for c in T.columns if c != "PAZ_ID"]
    D = np.zeros((len(A), len(T)))
    for c in cols:
        a, t = A[c].to_numpy(), T[c].to_numpy()
        if c in num:
            a, t = a.astype(float), t.astype(float)
            rng = t.max() - t.min()
            D += 0 if rng == 0 else np.abs(a[:, None] - t[None, :]) / rng
        else:
            sa = pd.Series(a, dtype=object).where(pd.notna(a), "__NA__").astype(str).to_numpy()
            st = pd.Series(t, dtype=object).where(pd.notna(t), "__NA__").astype(str).to_numpy()
            D += (sa[:, None] != st[None, :])
    return D / len(cols)


rows = []
for br in ["G0", "G1", "G-raw", "G-cur", "G-TIMA"]:
    tr = pd.read_pickle(OUT / f"train_{br}.pkl").reset_index(drop=True)
    te = pd.read_pickle(OUT / f"test_{br}.pkl").reset_index(drop=True)
    Dref = np.sort(gower_to_train(te, tr, NUM[br]), axis=1)
    for ep in [1000, 3000, 10000, 30000]:
        sy = pd.read_pickle(OUT / f"syn_curva_{br}_{ep}.pkl")[tr.columns].reset_index(drop=True)
        Ds = np.sort(gower_to_train(sy, tr, NUM[br]), axis=1)
        dcr, ref = Ds[:, 0], Dref[:, 0]
        nndr = np.where(Ds[:, 1] > 0, Ds[:, 0] / np.where(Ds[:, 1] > 0, Ds[:, 1], 1), 0)
        r = dict(braccio=br, epoche=ep, n_syn=len(sy), n_test=len(te),
                 DCR_syn_mediana=np.median(dcr), DCR_syn_p5=np.percentile(dcr, 5),
                 DCR_ref_mediana=np.median(ref), DCR_ref_p5=np.percentile(ref, 5),
                 NNDR_syn_mediana=np.median(nndr),
                 NNDR_ref_mediana=np.median(Dref[:, 0] / Dref[:, 1]),
                 copie_esatte=int((dcr < 1e-12).sum()))
        r["rapporto_mediane"] = r["DCR_syn_mediana"] / r["DCR_ref_mediana"]
        r["crit_a"] = r["copie_esatte"] > 0
        r["crit_b"] = r["DCR_syn_p5"] < r["DCR_ref_p5"]
        r["crit_c"] = r["rapporto_mediane"] < 0.8
        r["memorizzazione"] = r["crit_a"] or r["crit_b"] or r["crit_c"]
        rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(OUT / "pilota_privacy.csv", index=False)
log.info("PRIVACY pilota:\n" + t.round(4).to_string())
print(t.round(3).to_string())
