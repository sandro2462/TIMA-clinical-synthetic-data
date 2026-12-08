"""FASE 6c-S (ADDENDUM_FASE_6CS.md): stesso riepilogo della 6c (copia di fase6c_report.py) sui dati con l'EuroSCORE
corretto; in più le violazioni di M0 senza la regola A. Riepilogo previsto da ADDENDUM_FASE_6C.md (sezioni 5 e 6). Solo lettura dei risultati salvati.
Sezione 5 (confermativa, LR elastic net, TSTR 5x, test = centri esterni):
  - per seed ΔAUC sugli stessi pazienti di test; stima = media sui 5 seed; DS fra seed;
  - IC 95%: bootstrap dei pazienti di test (2000 repliche, stratificato per esito, seed 20261113), in ogni replica
    media dei ΔAUC sui 5 seed con i modelli fissi (percentili 2.5 e 97.5);
  - H1c: M0-filt − M0, non inferiorità se limite inferiore > −0.03; H2c: M0-filt − M1, superiorità se limite
    inferiore > 0, valutata solo se H1c confermata (altrimenti descrittiva);
  - DeLong appaiato per seed (bilaterale), riportato accanto.
Sezione 6 (descrittiva): violazioni per regola, righe rimaste dopo il filtro, prevalenza dei decessi; calibrazione,
Brier, scaled Brier, decision curve 0.05-0.40 per M0, M0-filt, M1, TRTR (media sui seed per i bracci sintetici);
distanza dal TRTR; XGB e RF; AUC per centro di test (nessun test; segnalati i centri con < 10 eventi).
Output: 04_predizione/fase6cs/riepilogo/."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tima_common import ROOT

SEEDS = [20261113, 20261114, 20261115, 20261116, 20261117]
P = ROOT / "04_predizione" / "fase6cs"
G = ROOT / "02_generazione" / "fase6cs"
OUT = P / "riepilogo"
OUT.mkdir(exist_ok=True)
ARMS = ["M0", "M0-filt", "M1"]
MODELS = ["LR", "XGB", "RF"]
THR = np.round(np.arange(0.05, 0.4001, 0.01), 2)


def pred(arm, mo, seed=None):
    d = P / "TRTR" / "-" / "reale" if arm == "TRTR" else P / "TSTR" / arm / f"s{seed}_5x"
    return pd.read_csv(d / f"pred_{mo}.csv").sort_values("PAZ_ID").reset_index(drop=True)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib(y, p):
    o, a = logit(p), 0.0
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


def delong_paired(y, p1, p2):
    """DeLong appaiato (componenti strutturali, Sun & Xu 2014). Ritorna (ΔAUC, SE, p bilaterale)."""
    pos, neg = p1[y == 1], p1[y == 0]
    pos2, neg2 = p2[y == 1], p2[y == 0]
    def comps(ps, ns):
        v10 = ((ps[:, None] > ns[None, :]) + 0.5 * (ps[:, None] == ns[None, :])).mean(axis=1)
        v01 = ((ps[:, None] > ns[None, :]) + 0.5 * (ps[:, None] == ns[None, :])).mean(axis=0)
        return v10, v01
    a10, a01 = comps(pos, neg)
    b10, b01 = comps(pos2, neg2)
    s10, s01 = np.cov(np.vstack([a10, b10])), np.cov(np.vstack([a01, b01]))
    S = s10 / len(pos) + s01 / len(neg)
    d = a10.mean() - b10.mean()
    se = np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return d, se, 2 * norm.sf(abs(d / se))


# ------------------------------------------------------------------ dati di base
y = pred("TRTR", "LR").y.to_numpy()
ids = pred("TRTR", "LR").PAZ_ID.to_numpy()
PR = {(a, mo, s): pred(a, mo, s).p.to_numpy() for a in ARMS for mo in MODELS for s in SEEDS}
for (a, mo, s), p in PR.items():
    assert (pred(a, mo, s).PAZ_ID.to_numpy() == ids).all()
PR.update({("TRTR", mo, None): pred("TRTR", mo).p.to_numpy() for mo in MODELS})

# ------------------------------------------------------------------ bootstrap (stessa estrazione per tutti i confronti)
rng = np.random.default_rng(20261113)
i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
BOOT = [np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))] for _ in range(2000)]


def compare(A, B, mo="LR"):
    d_seed, dl = [], []
    for s in SEEDS:
        pa, pb = PR[(A, mo, s)], PR[(B, mo, s)]
        d_seed.append(roc_auc_score(y, pa) - roc_auc_score(y, pb))
        dl.append(delong_paired(y, pa, pb))
    bd = np.array([np.mean([roc_auc_score(y[b], PR[(A, mo, s)][b]) - roc_auc_score(y[b], PR[(B, mo, s)][b])
                            for s in SEEDS]) for b in BOOT])
    return dict(confronto=f"{A} − {B}", modello=mo, dAUC_media=np.mean(d_seed), DS_fra_seed=np.std(d_seed, ddof=1),
                IC_inf=np.percentile(bd, 2.5), IC_sup=np.percentile(bd, 97.5),
                **{f"dAUC_s{s}": d for s, d in zip(SEEDS, d_seed)},
                **{f"DeLong_p_s{s}": x[2] for s, x in zip(SEEDS, dl)},
                **{f"DeLong_SE_s{s}": x[1] for s, x in zip(SEEDS, dl)})


rows = [compare("M0-filt", "M0"), compare("M0-filt", "M1")]
for mo in ["XGB", "RF"]:
    rows += [compare("M0-filt", "M0", mo), compare("M0-filt", "M1", mo)]
t1 = pd.DataFrame(rows)
h1 = t1.iloc[0].IC_inf > -0.03
t1["ruolo"] = ["H1c (confermativa)", "H2c (confermativa)" if h1 else "H2c (descrittiva: H1c non confermata)"] + \
              ["secondaria"] * 4
t1["esito"] = [("non inferiorità confermata" if h1 else "non inferiorità NON confermata"),
               (("superiorità confermata" if t1.iloc[1].IC_inf > 0 else "superiorità NON confermata") if h1
                else "non valutata (gerarchia)")] + [""] * 4
t1.to_csv(OUT / "t1_confermative_e_confronti.csv", index=False)

# ------------------------------------------------------------------ prestazioni per braccio e modello
perf = []
for mo in MODELS:
    for a in ["TRTR"] + ARMS:
        for s in ([None] if a == "TRTR" else SEEDS):
            p = PR[(a, mo, s)]
            ci, cs = calib(y, p)
            br = np.mean((p - y) ** 2)
            perf.append(dict(modello=mo, braccio=a, seed=s, AUC=roc_auc_score(y, p), cal_intercetta=ci, cal_slope=cs,
                             Brier=br, scaled_Brier=1 - br / (y.mean() * (1 - y.mean())), p_media=p.mean()))
pf = pd.DataFrame(perf)
pf.to_csv(OUT / "t2_prestazioni_per_seed.csv", index=False)
agg = pf.groupby(["modello", "braccio"], sort=False).agg(
    AUC=("AUC", "mean"), AUC_min=("AUC", "min"), AUC_max=("AUC", "max"), AUC_DS=("AUC", "std"),
    cal_intercetta=("cal_intercetta", "mean"), cal_slope=("cal_slope", "mean"),
    Brier=("Brier", "mean"), scaled_Brier=("scaled_Brier", "mean"), p_media=("p_media", "mean")).reset_index()
trtr = agg[agg.braccio == "TRTR"].set_index("modello")
agg["distanza_da_TRTR_AUC"] = agg.AUC - agg.modello.map(trtr.AUC)
agg.to_csv(OUT / "t3_prestazioni_medie.csv", index=False)

# ------------------------------------------------------------------ decision curve (media sui seed)
dc = []
for mo in MODELS:
    for a in ["TRTR"] + ARMS:
        nb = np.mean([net_benefit(y, PR[(a, mo, s)]) for s in ([None] if a == "TRTR" else SEEDS)], axis=0)
        dc += [dict(modello=mo, braccio=a, soglia=t, net_benefit=v) for t, v in zip(THR, nb)]
prev = y.mean()
dc += [dict(modello="-", braccio="tratta tutti", soglia=t, net_benefit=prev - (1 - prev) * t / (1 - t)) for t in THR]
pd.DataFrame(dc).to_csv(OUT / "t4_decision_curve.csv", index=False)

# ------------------------------------------------------------------ generazione: violazioni, filtro, prevalenza
gen = []
for s in SEEDS:
    f = json.load(open(G / "CTGAN" / "M0-filt" / f"s{s}" / "done.json"))
    m1 = json.load(open(G / "CTGAN" / "M1" / f"s{s}" / "done.json"))
    n5 = 5 * f["n_sviluppo"]
    r = dict(seed=s, n_sviluppo=f["n_sviluppo"], prev_reale_sviluppo_pct=f["prev_reale_sviluppo"],
             M0_righe_5x=n5, M0_prev_5x_pct=100 * f["decessi_5x_nonfiltrato"] / n5,
             M0_righe_5x_con_violazioni=f["violazioni_5x_nonfiltrato_qualsiasi"],
             M0_pct_5x_con_violazioni=100 * f["violazioni_5x_nonfiltrato_qualsiasi"] / n5,
             M0_pct_5x_con_violazioni_senza_A=100 * f["violazioni_5x_nonfiltrato_senza_A"] / n5,
             M0filt_righe=f["righe_5x_filtrato"], M0filt_sotto_5x=f["sotto_5x"],
             M0filt_accettate_10x_pct=100 * f["accettate_10x"] / f["righe_10x"],
             M0filt_prev_pct=100 * f["decessi_5x_filtrato"] / f["righe_5x_filtrato"],
             M1_estrazioni=m1["estrazioni"], M1_rifiuto_pct=m1["tasso_rifiuto_pct"],
             M1_prev_estrazioni_pct=100 * m1["decessi_estrazioni"] / m1["estrazioni"],
             M1_prev_5x_pct=100 * m1["decessi_5x"] / n5)
    for k, v in f["violazioni_5x_nonfiltrato"].items():
        r[f"M0_5x_viol_{k}_pct"] = 100 * v / n5
    for k, v in m1["violazioni_estrazioni"].items():
        r[f"M1_estr_viol_{k}_pct"] = 100 * v / m1["estrazioni"]
    gen.append(r)
gd = pd.DataFrame(gen)
gd.to_csv(OUT / "t5_generazione_per_seed.csv", index=False)

# ------------------------------------------------------------------ AUC per centro di test
sp = pd.read_csv(ROOT / "02_generazione" / "fase6c" / "preparazione" / "split_pazienti.csv").set_index("PAZ_ID")
cen = sp.loc[ids, "CENTRO"].to_numpy()
pc = []
for c in pd.unique(cen):
    m = cen == c
    r = dict(centro=c, n=int(m.sum()), eventi=int(y[m].sum()), nota="eventi < 10: solo descrittivo" if y[m].sum() < 10 else "")
    for a in ["TRTR"] + ARMS:
        vals = [roc_auc_score(y[m], PR[(a, "LR", s)][m]) for s in ([None] if a == "TRTR" else SEEDS)]
        r[f"AUC_LR_{a}"] = np.mean(vals)
    pc.append(r)
pd.DataFrame(pc).to_csv(OUT / "t6_auc_per_centro_LR.csv", index=False)
print("riepilogo fase 6c-S ->", OUT)
