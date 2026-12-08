"""ANALISI ESPLORATIVA POST HOC (PI 9/11/2026 sera; DEVIAZIONI.md): regole TIMA solo come filtro a posteriori
sui sintetici CTGAN 5x già salvati di G0 e G-cur (seed principale, 50 split), senza nuovo addestramento.
  G0-filt    = syn G0 senza le righe che violano A, B1-B8 (regole di G1)
  G-cur-filt = syn G-cur con N_VALVOLE_COINVOLTE, IE_MULTIVALVOLARE, SEDE_IE ricavate dalle IE_* (come G-TIMA),
               senza le righe che violano A, G1-G14 (regole di G-TIMA)
TSTR con sola LR (griglia congelata, stessi split e test reali). Confronto appaiato con il TSTR G0 / G-cur della fase 6.
Checkpoint per lavoro (done.json). Output: 04_predizione/esplorativa_filtro/
Uso: python esplorativa_filtro.py   (6 processi da 1 thread)"""
import os
os.environ.setdefault("TIMA_THREADS", "1")
import json
import sys
import warnings
from multiprocessing import Pool

from fase6_job import *          # roles, prep, make_pre, grid, test_metrics, atomic_*, limiti di thread
from fase4_job import rules_of, ENFORCED
from scipy import stats

P6 = ROOT / "04_predizione"
OUT = P6 / "esplorativa_filtro"
OUT.mkdir(exist_ok=True)
SRC = {"G0-filt": ("G0", "G1"), "G-cur-filt": ("G-cur", "G-TIMA")}   # braccio filtrato: (sorgente, regole di)
B = 2000


def job(args):
    farm, r, f = args
    src, rules_arm = SRC[farm]
    od = OUT / farm / f"r{r}f{f}"
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    coorte = COORTE[src]
    outc = OUTCOME[coorte]
    dfold = GEN_ROOT / "dati_fold" / f"{coorte}_r{r}f{f}"
    real_tr = pd.read_pickle(dfold / f"train_{src}.pkl").reset_index(drop=True)
    real_te = pd.read_pickle(dfold / f"test_{src}.pkl").reset_index(drop=True)
    syn = pd.read_pickle(GEN_ROOT / "CTGAN" / src / f"r{r}f{f}_s{SEED}" / "syn_5x.pkl").reset_index(drop=True)
    d = derive_valves(syn)[real_tr.columns].reset_index(drop=True) if rules_arm == "G-TIMA" else syn
    rr = rules_of(rules_arm, d, real_tr)
    bad = pd.concat([rr[k] for k in ENFORCED[rules_arm]], axis=1).fillna(False).astype(bool).any(axis=1).values
    filt = d[~bad].reset_index(drop=True)
    ys, yf = pd.to_numeric(syn[outc]), pd.to_numeric(filt[outc])
    res = dict(braccio=farm, sorgente=src, regole_di=rules_arm, r=r, f=f, seed=SEED, righe_prima=len(syn), righe_dopo=len(filt),
               pct_rimaste=100 * len(filt) / len(syn), decessi_prima=int(ys.sum()), decessi_dopo=int(yf.sum()),
               prev_prima=100 * ys.mean(), prev_dopo=100 * yf.mean() if len(filt) else np.nan,
               violazioni_prima={k: int(rr[k].fillna(False).sum()) for k in ENFORCED[rules_arm]})
    rr2 = rules_of(rules_arm, filt, real_tr)
    assert all(int(rr2[k].fillna(False).sum()) == 0 for k in ENFORCED[rules_arm])
    if yf.sum() < MIN_EVENTI_TSTR or (len(filt) - yf.sum()) < MIN_EVENTI_TSTR:
        res.update(stimabile=False, motivo=f"filtrato con {int(yf.sum())} decessi")
        atomic_json(res, od / "done.json")
        return
    cont, binr, cat = roles(real_tr, src)
    Xtr, ytr = prep(filt, cont, binr, cat), yf.astype(int).values
    Xte, yte = prep(real_te, cont, binr, cat), real_te[outc].astype(int).values
    pipe, g = grid("LR", make_pre(cont, binr, cat))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs = GridSearchCV(pipe, g, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc",
                          n_jobs=1, refit=True).fit(Xtr, ytr)
    p = gs.predict_proba(Xte)[:, 1]
    atomic_csv(pd.DataFrame({"PAZ_ID": real_te.PAZ_ID.values, "y": yte, "p": p}), od / "pred_LR.csv")
    res.update(stimabile=True, best_params={k[3:]: v for k, v in gs.best_params_.items()}, cv_auc=float(gs.best_score_),
               **test_metrics(yte, p))
    atomic_json(res, od / "done.json")


# ------------------------------------------------------------------ confronto (come fase6_report, IC per split)
def nadeau_bengio(dd, ratio):
    dd = np.asarray(dd, float)
    J = len(dd)
    t = dd.mean() / np.sqrt((1 / J + ratio) * np.var(dd, ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def boot_weights(ids, y):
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


def summary():
    rows, comp = [], []
    for farm, (src, _) in SRC.items():
        coorte = COORTE[src]
        base = [pd.read_csv(P6 / "TRTR" / src / f"r1f{f}" / "pred_LR.csv") for f in range(1, 6)]
        allp = pd.concat(base)
        W, pos = boot_weights(allp.PAZ_ID.values, allp.y.values)
        d, ratio, bd = [], [], []
        for r in range(1, 11):
            for f in range(1, 6):
                j = json.load(open(OUT / farm / f"r{r}f{f}" / "done.json"))
                o = P6 / "TSTR" / "CTGAN" / src / f"r{r}f{f}_s{SEED}_5x"
                jo = json.load(open(o / "done.json"))
                tr = json.load(open(P6 / "TRTR" / src / f"r{r}f{f}" / "done.json"))
                row = dict(j, auc_originale=jo["modelli"]["LR"]["auc"])
                row.pop("violazioni_prima")
                rows.append(row)
                if not j["stimabile"]:
                    continue
                d.append(j["auc"] - row["auc_originale"])
                ratio.append(tr["n_test"] / tr["n_train"])
                pf = pd.read_csv(OUT / farm / f"r{r}f{f}" / "pred_LR.csv")
                po = pd.read_csv(o / "pred_LR.csv")
                assert (pf.PAZ_ID.values == po.PAZ_ID.values).all()
                bd.append(wauc(W, pos, pf) - wauc(W, pos, po))
        t, p = nadeau_bengio(d, np.mean(ratio))
        boot = np.nanmean(np.vstack(bd), axis=0)
        comp.append(dict(confronto=f"{farm} - {src}", coorte=coorte, split_usati=len(d), dAUC=np.mean(d),
                         ic_lo=np.nanpercentile(boot, 2.5), ic_hi=np.nanpercentile(boot, 97.5), nb_t=t, nb_p=p,
                         filt_meglio=int(np.sum(np.array(d) > 0))))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "per_split.csv", index=False)
    S = R.groupby("braccio").agg(split=("r", "size"), stimabili=("stimabile", "sum"), auc_media=("auc", "mean"), auc_ds=("auc", "std"),
                                 auc_orig_media=("auc_originale", "mean"), auc_orig_ds=("auc_originale", "std"),
                                 righe_prima_mediana=("righe_prima", "median"), righe_dopo_mediana=("righe_dopo", "median"),
                                 righe_dopo_min=("righe_dopo", "min"), righe_dopo_max=("righe_dopo", "max"),
                                 pct_rimaste_media=("pct_rimaste", "mean"), pct_rimaste_min=("pct_rimaste", "min"),
                                 pct_rimaste_max=("pct_rimaste", "max"),
                                 prev_prima_media=("prev_prima", "mean"), prev_prima_min=("prev_prima", "min"), prev_prima_max=("prev_prima", "max"),
                                 prev_dopo_media=("prev_dopo", "mean"), prev_dopo_min=("prev_dopo", "min"), prev_dopo_max=("prev_dopo", "max"),
                                 cal_slope_mediana=("cal_slope", "median")).reset_index()
    S.to_csv(OUT / "riepilogo.csv", index=False)
    C = pd.DataFrame(comp)
    C.to_csv(OUT / "confronti.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(S.round(3).T.to_string()); print(C.round(4).to_string(index=False))


if __name__ == "__main__":
    jobs = [(a, r, f) for a in SRC for r in range(1, 11) for f in range(1, 6)]
    if "--solo-riepilogo" not in sys.argv:
        with Pool(min(6, N_CORES_MAX)) as pool:
            for i, _ in enumerate(pool.imap_unordered(job, jobs), 1):
                if i % 10 == 0:
                    print(f"{i}/{len(jobs)}", flush=True)
    summary()
