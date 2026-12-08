"""FASE 8 (piano §8.5-8.6; decisioni del PI del 6/12/2026 in DEVIAZIONI.md). Nessun nuovo addestramento: si usano i
modelli .joblib e le predizioni delle fasi 6 e 6b. Nessuna metrica viene stampata.
  python fase8_job.py shap REGIME ARM R F     REGIME in {TRTR, TSTR}; TRTR: ARM in {G0, G-raw, G-cur}
  python fase8_job.py eq   REGIME ARM MODELLO  equità per sottogruppo (AUC, intercetta e slope di calibrazione)
SHAP: pazienti reali di test dello split; LR con shap.LinearExplainer (background = training del regime trasformato,
interventional, tutto il background); XGB con shap.TreeExplainer tree_path_dependent; scala logit. Importanza per
variabile originale = media sui pazienti di |somma dei valori SHAP dei termini della variabile| (one-hot sommati).
Controlli: le probabilità del modello ricaricato coincidono con pred_<M>.csv; additività SHAP (base + somma = logit).
Equità: predizioni out-of-fold riunite per ripetizione (5 fold = tutti i pazienti), metrica per sottogruppo, media sulle
10 ripetizioni; IC 95% percentile con bootstrap dei pazienti stratificato per esito dentro il sottogruppo, 2000 repliche,
seed 20261104, stessa estrazione per tutte le ripetizioni e tutti i regimi.
TIMA_TEST=1: output in 04_predizione/_test/fase8, meno repliche (100)."""
import json
import sys
import zlib
import time
import warnings

from tima_prep import *   # limiti di thread per primi
import joblib
import fase6_job as F6

TEST = os.environ.get("TIMA_TEST") == "1"
P4 = ROOT / "04_predizione"
OUT = P4 / ("_test" if TEST else "") / "fase8"
DATI = ROOT / "02_generazione" / "dati_fold"
SEED6B = 20261110
ARMS = {"G0": "covid", "G1": "covid", "G0n": "covid", "G0n-filt": "covid",
        "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc", "G-base-TIMA": "giroc"}
SCHEMA = {"G0": "G0", "G1": "G0", "G0n": "G0", "G0n-filt": "G0",
          "G-raw": "G-raw", "G-cur": "G-cur", "G-TIMA": "G-cur", "G-base-TIMA": "G-cur"}
B_REP = 100 if TEST else 2000


def model_dir(regime, arm, r, f):
    if regime == "TRTR":
        return P4 / "TRTR" / arm / f"r{r}f{f}"
    if arm in ("G0n", "G0n-filt", "G-base-TIMA"):
        return P4 / "fase6b" / "TSTR" / arm / f"r{r}f{f}_s{SEED6B}_5x"
    return P4 / "TSTR" / "CTGAN" / arm / f"r{r}f{f}_s{SEED}_5x"


def syn_path(arm, r, f):
    if arm in ("G0n", "G0n-filt", "G-base-TIMA"):
        return ROOT / "02_generazione" / "fase6b" / "CTGAN" / arm / f"r{r}f{f}_s{SEED6B}" / "syn_5x.pkl"
    return ROOT / "02_generazione" / "CTGAN" / arm / f"r{r}f{f}_s{SEED}" / "syn_5x.pkl"


def term_map(pre):
    """variabile originale per ogni colonna in uscita dal ColumnTransformer (stesso ordine di transform)."""
    out = []
    for name, tr, cols in pre.transformers_:
        if name == "remainder" or len(cols) == 0:
            continue
        if name == "cat":
            for c, cats in zip(cols, tr.categories_):
                out += [c] * len(cats)
        else:
            out += list(cols)
    assert len(out) == len(pre.get_feature_names_out())
    return out


def importance(phi, tmap, variables):
    df = pd.DataFrame(phi, columns=range(phi.shape[1]))
    g = df.T.groupby(np.array(tmap)).sum().T                      # somma dei termini della stessa variabile
    return g.abs().mean(axis=0).reindex(variables).fillna(0.0)


# ------------------------------------------------------------------ SHAP
def run_shap(regime, arm, r, f):
    import shap
    od = OUT / "shap" / regime / arm / f"r{r}f{f}"
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    coorte, sch = ARMS[arm], SCHEMA[arm]
    dfold = DATI / f"{coorte}_r{r}f{f}"
    real_tr = pd.read_pickle(dfold / f"train_{sch}.pkl").reset_index(drop=True)
    real_te = pd.read_pickle(dfold / f"test_{sch}.pkl").reset_index(drop=True)
    cont, binr, cat = F6.roles(real_tr, sch)
    variables = cont + binr + cat
    Xte = F6.prep(real_te, cont, binr, cat)
    train = real_tr if regime == "TRTR" else pd.read_pickle(syn_path(arm, r, f)).reset_index(drop=True)
    Xbg = F6.prep(train, cont, binr, cat)
    md = model_dir(regime, arm, r, f)
    res = dict(regime=regime, braccio=arm, schema=sch, r=r, f=f, n_test=len(Xte), n_background=len(Xbg),
               variabili=len(variables), modelli={})
    imp = {}
    for m in ("LR", "XGB"):
        t0 = time.time()
        pipe = joblib.load(md / f"model_{m}.joblib")
        pre, est = pipe.named_steps["pre"], pipe.named_steps["m"]
        if m == "XGB":
            est.set_params(device="cpu", n_jobs=1)
        saved = pd.read_csv(md / f"pred_{m}.csv")
        assert (saved.PAZ_ID.values == real_te.PAZ_ID.values).all()
        p = pipe.predict_proba(Xte)[:, 1]
        dmax = float(np.abs(p - saved.p.values).max())
        assert dmax < 1e-6, f"{m}: predizioni diverse da pred_{m}.csv ({dmax})"
        A = pre.transform(Xte).astype(float)
        tmap = term_map(pre)
        if m == "LR":
            B = pre.transform(Xbg).astype(float)
            ex = shap.LinearExplainer(est, shap.maskers.Independent(B, max_samples=len(B)))
            sv = ex(A)
            phi, base = sv.values, np.asarray(sv.base_values).reshape(-1)
            closed = est.coef_[0] * (A - B.mean(axis=0))              # controllo: SHAP lineare interventional
            assert np.abs(phi - closed).max() < 1e-6
            logit = A @ est.coef_[0] + est.intercept_[0]
        else:
            ex = shap.TreeExplainer(est, feature_perturbation="tree_path_dependent")
            phi = ex.shap_values(A)
            base = np.full(len(A), float(np.asarray(ex.expected_value).reshape(-1)[0]))
            logit = est.predict(A, output_margin=True)
        add = float(np.abs(base + phi.sum(axis=1) - logit).max())
        assert add < 1e-3, f"{m}: additività SHAP violata ({add})"
        imp[m] = importance(phi, tmap, variables)
        res["modelli"][m] = dict(diff_max_predizioni=dmax, errore_additivita=add, termini=len(tmap),
                                 t_s=round(time.time() - t0, 2))
    F6.atomic_csv(pd.DataFrame({"variabile": variables, "imp_LR": imp["LR"].values, "imp_XGB": imp["XGB"].values}),
                  od / "importanza.csv")
    F6.atomic_json(res, od / "done.json")


# ------------------------------------------------------------------ equità
def fast_auc(y, p):
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ranks = np.empty(len(p))
    # ranghi medi per i pareggi
    _, inv, cnt = np.unique(ps, return_inverse=True, return_counts=True)
    cs = np.cumsum(cnt)
    avg = cs - (cnt - 1) / 2.0
    ranks[order] = avg[inv]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y, p):
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan, np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            a = F6.calib_intercept(y, p)
        except Exception:
            a = np.nan
        try:
            s = F6.calib_slope(y, p)[1]
        except Exception:
            s = np.nan
    return fast_auc(y, p), a, s


def subgroups(coorte):
    """etichette per PAZ_ID dai file della coorte (G-raw: tricuspide dal curato, decisione PI)."""
    if coorte == "covid":
        c = pd.read_csv(INPUT / "covid_TIMA_clean.csv").set_index("PAZ_ID")
        return {"sesso": c.Sex.map({"m": "maschi", "f": "femmine"}),
                "eta": np.where(c.Age < 65, "< 65", ">= 65"),
                "etnia": np.where(c.Ethnicity == "Caucasian", "Caucasian", "altre")}, c.index
    g = pd.read_csv(INPUT / "GIROC_SANDON_FINALE.csv").set_index("PAZ_ID")
    young = {"18-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64"}
    return {"sesso": g.female.map({0: "maschi", 1: "femmine"}),
            "eta": np.where(g.ETA_FASCIA.isin(young), "< 65", ">= 65"),
            "tricuspide": np.where(g.IE_TRICUSPIDALE == 1, "sì", "no")}, g.index


def run_eq(regime, arm, model):
    od = OUT / "equita" / regime / arm
    fj = od / f"{model}.json"
    if fj.exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    coorte = ARMS[arm]
    labs, idx = subgroups(coorte)
    labs = pd.DataFrame({k: pd.Series(np.asarray(v), index=idx) for k, v in labs.items()})
    reps = {}
    for r in range(1, 11):
        parts = [pd.read_csv(model_dir(regime, arm, r, f) / f"pred_{model}.csv") for f in range(1, 6)]
        d = pd.concat(parts, ignore_index=True)
        assert d.PAZ_ID.is_unique and len(d) == len(idx)
        reps[r] = d.set_index("PAZ_ID").loc[idx]
    y = reps[1].y.values.astype(int)
    assert all((reps[r].y.values == y).all() for r in reps)
    P = np.column_stack([reps[r].p.values for r in range(1, 11)])
    rows = []
    for var in labs.columns:
        for lev in sorted(labs[var].unique()):
            msk = (labs[var] == lev).values
            ii = np.where(msk)[0]
            ys = y[ii]
            ev = int(ys.sum())
            pt = np.nanmean(np.array([metrics(ys, P[ii, k]) for k in range(10)]), axis=0)
            # stessa estrazione per ogni regime: generatore ricreato per sottogruppo con seed fisso
            rng = np.random.default_rng([SEED, zlib.crc32(f'{coorte}|{var}|{lev}'.encode())])
            pos, neg = ii[y[ii] == 1], ii[y[ii] == 0]
            bs = np.full((B_REP, 3), np.nan)
            if ev > 0 and len(neg) > 0:
                for b in range(B_REP):
                    jj = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
                    yb = y[jj]
                    bs[b] = np.nanmean(np.array([metrics(yb, P[jj, k]) for k in range(10)]), axis=0)
            lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
            for j, met in enumerate(["auc", "cal_intercept", "cal_slope"]):
                rows.append(dict(regime=regime, braccio=arm, modello=model, variabile=var, livello=lev, n=len(ii),
                                 eventi=ev, eventi_lt10=ev < 10, metrica=met, stima=float(pt[j]),
                                 ic_inf=float(lo[j]), ic_sup=float(hi[j]),
                                 repliche_valide=int(np.isfinite(bs[:, j]).sum())))
    F6.atomic_csv(pd.DataFrame(rows), od / f"{model}.csv")
    F6.atomic_json(dict(regime=regime, braccio=arm, modello=model, repliche=B_REP, ripetizioni=10, righe=len(rows)), fj)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "shap":
        run_shap(a[1], a[2], int(a[3]), int(a[4]))
    else:
        run_eq(a[1], a[2], a[3])
