"""FASE 6: riepilogo (sola lettura di 04_predizione).
Tabelle (04_predizione/riepilogo_fase6/):
  t1_tstr_non_stimabili.csv   TSTR non stimabili (< 10 decessi nel sintetico) per generatore, braccio, dimensione
  t2_auc.csv                  AUC per split: media, DS, n, per regime, generatore, braccio, dimensione, modello
  t3_confronti.csv            ΔAUC appaiate: media sugli split, IC 95% bootstrap, test di Nadeau-Bengio; gerarchia H1-H2-H5
  t4_calibrazione.csv         intercetta, slope, Brier, scaled Brier, AUC su predizioni out-of-fold riunite per ripetizione
  t5_decision_curve.csv       net benefit per soglia 0.05-0.40 (riunite per ripetizione, media fra ripetizioni)
  t6_coef_concordanza.csv     coefficienti standardizzati LR: TRTR vs TSTR dello stesso split (segno, Spearman)
  t7_seed_sensibilita.csv     CTGAN ripetizione 1: AUC e ΔAUC per seed
Regole: DEVIAZIONI.md, voci del 9/11/2026.
Uso: TIMA_THREADS=2 python fase6_report.py"""
import json

from tima_common import *   # limiti di thread
import numpy as np
import pandas as pd
from scipy import stats

P6 = ROOT / "04_predizione"
OUT = P6 / "riepilogo_fase6"
OUT.mkdir(exist_ok=True)
MODELS = ["LR", "XGB", "RF"]
SCHEMA = {"G0": "G0", "G1": "G0", "G-raw": "G-raw", "G-cur": "G-cur", "G-TIMA": "G-cur"}
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}
B, RNG = 2000, np.random.default_rng(SEED)
THR = np.round(np.arange(0.05, 0.4001, 0.01), 2)

# ------------------------------------------------------------------ lettura
rows = []
for p in P6.glob("T*/**/done.json"):
    if "_test" in p.parts or "riepilogo_fase6" in p.parts:
        continue
    j = json.load(open(p))
    base = dict(regime=j["regime"], gen=j["gen"], braccio=j["braccio"], schema=j["schema"], coorte=j["coorte"],
                r=j["r"], f=j["f"], seed=j["seed"], dim=j["dim"] or "-", dir=str(p.parent),
                stimabile=j.get("stimabile", True), eventi_sint=j.get("eventi_sint"), n_train=j.get("n_train"))
    if not base["stimabile"]:
        for mo in MODELS:
            rows.append(dict(base, modello=mo))
        continue
    for mo, mj in j["modelli"].items():
        rows.append(dict(base, modello=mo, **{k: v for k, v in mj.items() if k not in ("modello", "best_params")},
                         best_params=json.dumps(mj["best_params"])))
D = pd.DataFrame(rows)
D.to_csv(OUT / "fase6_per_lavoro_modello.csv", index=False)
print("righe lavoro x modello:", len(D), "| lavori:", D.dir.nunique())
IDX = {(r.regime, r.gen, r.braccio, r.seed, r.dim, r.modello, r.r, r.f): r for r in D.itertuples()}
_pc = {}


def cfg_trtr(arm):
    return ("TRTR", "-", SCHEMA[arm], 0, "-")


def pred(cfg, mo, r, f):
    k = cfg + (mo, r, f)
    if k not in _pc:
        row = IDX.get(k)
        _pc[k] = None if row is None or not row.stimabile else pd.read_csv(f"{row.dir}/pred_{mo}.csv")
    return _pc[k]


def pooled(cfg, mo, r):
    parts = [pred(cfg, mo, r, f) for f in range(1, 6)]
    if any(x is None for x in parts):
        return None
    return pd.concat(parts).sort_values("PAZ_ID").reset_index(drop=True)


def auc_split(cfg, mo, r, f):
    row = IDX.get(cfg + (mo, r, f))
    return np.nan if row is None or not row.stimabile else row.auc


# ------------------------------------------------------------------ metriche
def auc_boot(y, P):
    """AUC (Mann-Whitney) per ogni riga di P (B x n), y (B x n)."""
    R = stats.rankdata(P, axis=1)
    n1 = y.sum(axis=1)
    n0 = y.shape[1] - n1
    return ((R * y).sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def nadeau_bengio(d, ratio):
    d = np.asarray(d, float)
    J = len(d)
    if J < 2 or np.var(d, ddof=1) == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt((1 / J + ratio) * np.var(d, ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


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


def net_benefit(y, p, thr):
    n = len(y)
    out = []
    for t in thr:
        pos = p >= t
        out.append(np.sum(pos & (y == 1)) / n - np.sum(pos & (y == 0)) / n * t / (1 - t))
    return np.array(out)


# ------------------------------------------------------------------ insiemi di analisi
REPS = {"CTGAN": range(1, 11), "GC": range(1, 3), "TVAE": range(1, 3)}
ARMS = {"covid": ["G0", "G1"], "giroc": ["G-raw", "G-cur", "G-TIMA"]}
DIMS = ["5x", "1x", "10x"]


def compare(cfgA, cfgB, mo, reps):
    """A - B: ΔAUC appaiata per split, IC bootstrap, Nadeau-Bengio."""
    d, a_s, b_s, ratio = [], [], [], []
    for r in reps:
        for f in range(1, 6):
            a, b = auc_split(cfgA, mo, r, f), auc_split(cfgB, mo, r, f)
            if np.isnan(a) or np.isnan(b):
                continue
            d.append(a - b); a_s.append(a); b_s.append(b)
            row = IDX[cfg_trtr(cfgA[2]) + (mo, r, f)]          # split reale: n_test / n_train
            ratio.append(row.n_test / row.n_train)
    res = dict(split_usati=len(d), split_attesi=5 * len(reps))
    if len(d) == 0:
        return res
    t, p = nadeau_bengio(d, np.mean(ratio))
    res.update(auc_A=np.mean(a_s), auc_B=np.mean(b_s), dAUC=np.mean(d), abs_dAUC=np.mean(np.abs(d)),
               nb_t=t, nb_p=p, A_meglio=int(np.sum(np.array(d) > 0)))
    # bootstrap stratificato dei pazienti della coorte (stessa estrazione per tutti gli split, le ripetizioni e i confronti):
    # per ogni replica, AUC pesata dai conteggi di estrazione dentro ogni split, ΔAUC per split, media sugli split usati
    W, pos = BOOT[COORTE[cfgA[2]]]
    reps_d = []
    for r in reps:
        for f in range(1, 6):
            pa, pb = pred(cfgA, mo, r, f), pred(cfgB, mo, r, f)
            if pa is None or pb is None:
                continue
            assert (pa.PAZ_ID.values == pb.PAZ_ID.values).all()
            reps_d.append(wauc(W, pos, pa) - wauc(W, pos, pb))
    boot = np.nanmean(np.vstack(reps_d), axis=0)
    res.update(ic_lo=float(np.nanpercentile(boot, 2.5)), ic_hi=float(np.nanpercentile(boot, 97.5)))
    return res


def make_boot(coorte):
    """conteggi di estrazione (B x pazienti) stratificati per esito, seed fisso; indice per PAZ_ID."""
    pr = pd.concat([pred(cfg_trtr({"covid": "G0", "giroc": "G-cur"}[coorte]), "LR", 1, f) for f in range(1, 6)])
    ids, y = pr.PAZ_ID.values, pr.y.values
    rng = np.random.default_rng(SEED)
    Wc = np.zeros((B, len(ids)))
    for cls in (1, 0):
        ii = np.where(y == cls)[0]
        draw = rng.choice(ii, (B, len(ii)))
        for b in range(B):
            Wc[b] += np.bincount(draw[b], minlength=len(ids))
    return Wc, {p: k for k, p in enumerate(ids)}


def wauc(W, pos, pr):
    """AUC pesata per ogni replica: sum w_i w_j [s_i > s_j] (+0.5 pari) / (sum w_pos * sum w_neg)."""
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

GSETS = [("CTGAN", SEED), ("GC", SEED), ("TVAE", SEED)]
conf = []
for gen, sd in GSETS:
    reps = REPS[gen]
    for reg in ["TSTR", "TRSTR"]:
        for dim in DIMS:
            for mo in MODELS:
                pairs = [("G1", "G0"), ("G-TIMA", "G-raw"), ("G-cur", "G-raw"), ("G-TIMA", "G-cur")]
                for a, b in pairs:
                    c = compare((reg, gen, a, sd, dim), (reg, gen, b, sd, dim), mo, reps)
                    conf.append(dict(gen=gen, regime=reg, dim=dim, modello=mo, confronto=f"{a} - {b}", **c))
                for a in ["G0", "G1", "G-raw", "G-cur", "G-TIMA"]:   # distanza da TRTR (H4)
                    c = compare((reg, gen, a, sd, dim), cfg_trtr(a), mo, reps)
                    conf.append(dict(gen=gen, regime=reg, dim=dim, modello=mo, confronto=f"{a} - TRTR", **c))
    print("confronti:", gen, flush=True)
C = pd.DataFrame(conf)

# gerarchia (CTGAN, seed primario, TSTR, LR, 5x): H1 -> H2 -> H5 (Holm fra le due di H5)
prim = (C.gen == "CTGAN") & (C.regime == "TSTR") & (C.dim == "5x") & (C.modello == "LR")
C["ipotesi"] = ""
for h, cmp_ in [("H1", "G1 - G0"), ("H2", "G-TIMA - G-raw"), ("H5a", "G-cur - G-raw"), ("H5b", "G-TIMA - G-cur")]:
    C.loc[prim & (C.confronto == cmp_), "ipotesi"] = h
ph = {h: float(C.loc[C.ipotesi == h, "nb_p"].iloc[0]) for h in ["H1", "H2", "H5a", "H5b"]}
dec = {}
dec["H1"] = ph["H1"] < 0.05
dec["H2"] = dec["H1"] and ph["H2"] < 0.05
if dec["H2"]:
    lo, hi = sorted(["H5a", "H5b"], key=lambda h: ph[h])
    dec[lo] = ph[lo] < 0.025
    dec[hi] = dec[lo] and ph[hi] < 0.05
else:
    dec["H5a"] = dec["H5b"] = False
C["gerarchia_rifiuta_H0"] = C.ipotesi.map(lambda h: dec.get(h, "") if h else "")
C["gerarchia_testata"] = C.ipotesi.map(lambda h: {"H1": True, "H2": dec["H1"], "H5a": dec["H2"], "H5b": dec["H2"]}.get(h, "") if h else "")
C.to_csv(OUT / "t3_confronti.csv", index=False)
print(C[C.ipotesi != ""][["ipotesi", "confronto", "split_usati", "auc_A", "auc_B", "dAUC", "ic_lo", "ic_hi", "nb_t", "nb_p",
                         "gerarchia_testata", "gerarchia_rifiuta_H0"]].round(4).to_string(index=False))

# ------------------------------------------------------------------ t1 non stimabili, t2 AUC
ts = D[(D.regime == "TSTR") & (D.modello == "LR")]
ts.assign(tipo=np.where(ts.seed == SEED, "primario", "sensibilità seed")).groupby(["gen", "tipo", "braccio", "dim"]).agg(
    file=("stimabile", "size"), non_stimabili=("stimabile", lambda s: int((~s.astype(bool)).sum())),
    eventi_sint_mediana=("eventi_sint", "median"), eventi_sint_min=("eventi_sint", "min")).reset_index() \
    .to_csv(OUT / "t1_tstr_non_stimabili.csv", index=False)

t2 = []
for gen, sd in GSETS:
    reps = list(REPS[gen])
    sub = D[(D.gen == gen) & (D.seed == sd)]
    for (reg, arm, dim, mo), x in sub.groupby(["regime", "braccio", "dim", "modello"]):
        a = x.auc.dropna()
        t2.append(dict(insieme=gen, regime=reg, braccio=arm, dim=dim, modello=mo, n=len(a), non_stimabili=int((~x.stimabile.astype(bool)).sum()),
                       auc_media=a.mean(), auc_ds=a.std(), cv_auc_media=x.cv_auc.mean()))
    tr = D[(D.regime == "TRTR") & D.r.isin(reps)]
    for (sch, mo), x in tr.groupby(["braccio", "modello"]):
        t2.append(dict(insieme=gen, regime="TRTR", braccio=sch, dim="-", modello=mo, n=len(x), non_stimabili=0,
                       auc_media=x.auc.mean(), auc_ds=x.auc.std(), cv_auc_media=x.cv_auc.mean()))
pd.DataFrame(t2).to_csv(OUT / "t2_auc.csv", index=False)

# ------------------------------------------------------------------ t4 calibrazione, t5 decision curve (riunite per ripetizione)
t4, t5 = [], []
allcfg = []
for gen, sd in GSETS:
    for reg in ["TSTR", "TRSTR"]:
        for arm in COORTE:
            for dim in DIMS:
                allcfg.append((gen, (reg, gen, arm, sd, dim)))
    for sch in ["G0", "G-cur", "G-raw"]:
        allcfg.append((gen, ("TRTR", "-", sch, 0, "-")))
for gen, cfg in allcfg:
    for mo in MODELS:
        vals, nbs, alls = [], [], []
        for r in REPS[gen]:
            pr = pooled(cfg, mo, r)
            if pr is None:
                continue
            y, p = pr.y.values, pr.p.values
            a, s = calib(y, p)
            br = np.mean((p - y) ** 2); prev = y.mean()
            vals.append(dict(auc_riunita=float(auc_boot(y[None], p[None])[0]), cal_intercept=a, cal_slope=s, brier=br,
                             scaled_brier=1 - br / (prev * (1 - prev))))
            nbs.append(net_benefit(y, p, THR)); alls.append(prev - (1 - prev) * THR / (1 - THR))
        if not vals:
            t4.append(dict(insieme=gen, regime=cfg[0], braccio=cfg[2], dim=cfg[4], modello=mo, ripetizioni=0))
            continue
        v = pd.DataFrame(vals)
        t4.append(dict(insieme=gen, regime=cfg[0], braccio=cfg[2], dim=cfg[4], modello=mo, ripetizioni=len(v),
                       **{c: v[c].mean() for c in v.columns}, **{c + "_min": v[c].min() for c in v.columns},
                       **{c + "_max": v[c].max() for c in v.columns}))
        nb, al = np.mean(nbs, axis=0), np.mean(alls, axis=0)
        for t, a_, b_ in zip(THR, nb, al):
            t5.append(dict(insieme=gen, regime=cfg[0], braccio=cfg[2], dim=cfg[4], modello=mo, soglia=t, net_benefit=a_, tratta_tutti=b_))
pd.DataFrame(t4).to_csv(OUT / "t4_calibrazione.csv", index=False)
pd.DataFrame(t5).to_csv(OUT / "t5_decision_curve.csv", index=False)

# ------------------------------------------------------------------ t6 coefficienti standardizzati LR
t6 = []
for gen, sd in GSETS:
    for arm in COORTE:
        for dim in DIMS:
            sc, sp = [], []
            for r in REPS[gen]:
                for f in range(1, 6):
                    a = IDX.get(("TSTR", gen, arm, sd, dim, "LR", r, f))
                    b = IDX.get(cfg_trtr(arm) + ("LR", r, f))
                    if a is None or not a.stimabile:
                        continue
                    ca = pd.read_csv(f"{a.dir}/coef_LR.csv").set_index("termine").beta_std
                    cb = pd.read_csv(f"{b.dir}/coef_LR.csv").set_index("termine").beta_std
                    com = ca.index.intersection(cb.index)
                    x, z = ca[com].values, cb[com].values
                    nz = (x != 0) | (z != 0)
                    sc.append(np.mean(np.sign(x[nz]) == np.sign(z[nz])) if nz.any() else np.nan)
                    sp.append(stats.spearmanr(x, z).statistic if np.std(x) > 0 and np.std(z) > 0 else np.nan)
            t6.append(dict(insieme=gen, braccio=arm, dim=dim, split=len(sc), concordanza_segno=np.nanmean(sc) if sc else np.nan,
                           spearman=np.nanmean(sp) if sp else np.nan, spearman_validi=int(np.sum(~np.isnan(sp))) if sp else 0))
pd.DataFrame(t6).to_csv(OUT / "t6_coef_concordanza.csv", index=False)

# ------------------------------------------------------------------ t7 sensibilità ai seed (CTGAN, ripetizione 1, 5x, LR)
t7 = []
for s in (SEED, SEED + 1, SEED + 2):
    for a, b in [("G1", "G0"), ("G-TIMA", "G-raw"), ("G-cur", "G-raw"), ("G-TIMA", "G-cur")]:
        for mo in MODELS:
            d = [auc_split(("TSTR", "CTGAN", a, s, "5x"), mo, 1, f) - auc_split(("TSTR", "CTGAN", b, s, "5x"), mo, 1, f) for f in range(1, 6)]
            t7.append(dict(seed=s, confronto=f"{a} - {b}", modello=mo, dAUC_media=np.nanmean(d), split=int(np.sum(~np.isnan(d)))))
pd.DataFrame(t7).to_csv(OUT / "t7_seed_sensibilita.csv", index=False)
print("fatto")
