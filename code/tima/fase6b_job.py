"""FASE 6b (ADDENDUM_FASE_6B.md, SHA256 8c1d1faa..., approvato dal PI il 10/11/2026): un singolo lavoro.
  python fase6b_job.py gen  BRACCIO R F        BRACCIO in {G0n, G-base-TIMA}: addestramento CTGAN (seed 20261110),
                                               campione 10x, filtro TIMA a posteriori, file 5x
  python fase6b_job.py TSTR  BRACCIO R F       BRACCIO in {G0n, G0n-filt, G-base-TIMA}
  python fase6b_job.py TRSTR BRACCIO R F
Generazione (sezione 2 dell'addendum):
- G0n: CTGAN senza constraint sul COVID curato; campione 10x; syn_5x.pkl = prime 5n righe (come fase 4).
- G0n-filt: stesso campione 10x di G0n, righe che violano A, B1-B8 scartate, prime righe accettate fino a 5n
  (se meno, tutte). Nessun nuovo addestramento; scritto dallo stesso lavoro di G0n.
- G-base-TIMA: CTGAN sulle 49 colonne di base del curato (senza le 12 derivate e le 2 tecniche); dopo il campionamento
  IE_X, PROTESI_X_TESTUALE, PREGRESSAPROTESI_DER, N_VALVOLE_COINVOLTE, IE_MULTIVALVOLARE, SEDE_IE ricavate; filtro A e
  G1-G14; prime righe accettate fino a 5n (se meno, tutte).
- In ogni cartella il campione 10x non filtrato (syn_10x_nonfiltrato.pkl) è salvato accanto al file 5x.
Predizione: come fase6_job.py (LR elastic net, XGBoost, random forest, griglie congelate, stesso test reale), a 5x.
Un lavoro è completo solo se esiste done.json (scritto per ultimo, atomico). TIMA_TEST=1: 20 epoche, output in _test."""
import json
import random
import sys
import time
import warnings

from fase4_job import *          # tima_prep, limiti di thread, torch, CTGAN, rules_of, ENFORCED, BATCH, make_metadata
import joblib
import fase6_job as F6
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold

SEED6B = 20261110                                     # addendum, sezione 2
TEST = os.environ.get("TIMA_TEST") == "1"
EPOCHS = 20 if TEST else 30000
DATI = ROOT / "02_generazione" / "dati_fold"
GEN6B = ROOT / "02_generazione" / ("_test" if TEST else "") / "fase6b"
OUT6B = ROOT / "04_predizione" / ("_test" if TEST else "") / "fase6b"
COORTE6B = {"G0n": "covid", "G0n-filt": "covid", "G-base-TIMA": "giroc"}
SCHEMA6B = {"G0n": "G0", "G0n-filt": "G0", "G-base-TIMA": "G-cur"}   # reali di riferimento
REGOLE6B = {"G0n": "G1", "G-base-TIMA": "G-TIMA"}                    # regole TIMA della coorte
VK = list(VALV)
DER_BASE = [f"IE_{v}" for v in VK] + [f"PROTESI_{v}_TESTUALE" for v in VK] + G_DERIVED + ["PREGRESSAPROTESI_DER"]
MULT = 5


def gdir(arm, r, f):
    return GEN6B / "CTGAN" / arm / f"r{r}f{f}_s{SEED6B}"


def odir(regime, arm, r, f):
    return OUT6B / regime / arm / f"r{r}f{f}_s{SEED6B}_{MULT}x"


def derive_base(d):
    """colonne derivate di G-base-TIMA (addendum 2): controllate sui reali curati, 0 discrepanze."""
    d = d.copy()
    for v in VK:
        d[f"IE_{v}"] = (d[f"LESIONE_{v}"] != "nessuna").astype(int)
        d[f"PROTESI_{v}_TESTUALE"] = (d[f"LESIONE_{v}"] == "non specificata").astype(int)
    d["PREGRESSAPROTESI_DER"] = (d.TIPO_PREGRESSAPROTESI_DER != "nessuna").astype(int)
    return derive_valves(d)


def viol_matrix(rules_arm, d, train):
    rr = rules_of(rules_arm, d, train)
    return pd.concat([rr[k].rename(k) for k in ENFORCED[rules_arm]], axis=1).fillna(False).astype(bool)


# ------------------------------------------------------------------ generazione
def run_gen(arm, r, f):
    coorte = COORTE6B[arm]
    outc = OUTCOME[coorte]
    od = gdir(arm, r, f)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(DATI / f"{coorte}_r{r}f{f}" / f"train_{SCHEMA6B[arm]}.pkl")
    n = len(train)
    if arm == "G-base-TIMA":
        fit_df = train.drop(columns=DER_BASE + G_TECH)
        out_cols = [c for c in train.columns if c not in G_TECH]
    else:
        fit_df, out_cols = train, list(train.columns)
    md = make_metadata(fit_df, {"covid": COVID_NUM, "giroc": GCUR_NUM}[coorte])
    random.seed(SEED6B); np.random.seed(SEED6B); torch.manual_seed(SEED6B); torch.cuda.manual_seed_all(SEED6B)
    syn = CTGANSynthesizer(md, epochs=EPOCHS, batch_size=BATCH[coorte], enable_gpu=True, verbose=False)
    t0 = time.time()
    syn.fit({"t": fit_df})
    t_fit = time.time() - t0

    s10 = syn.sample(10 * n)["t"]
    if arm == "G-base-TIMA":
        s10 = derive_base(s10)
    s10 = s10[out_cols].reset_index(drop=True)
    s10["PAZ_ID"] = np.arange(1, len(s10) + 1)          # id sintetici, nessun legame con i reali
    rules_arm = REGOLE6B[arm]
    V = viol_matrix(rules_arm, s10, train)
    bad = V.any(axis=1).values
    filt = s10[~bad].head(MULT * n).reset_index(drop=True)
    filt["PAZ_ID"] = np.arange(1, len(filt) + 1)
    assert not viol_matrix(rules_arm, filt, train).values.any(), "violazioni residue nel filtrato"
    V5 = V.iloc[:MULT * n]
    y10 = pd.to_numeric(s10[outc])
    stats_f = dict(regole=rules_arm, n_train=n, prev_reale_train=100 * train[outc].mean(),
                   righe_10x=len(s10), accettate_10x=int((~bad).sum()), pct_accettate_10x=100 * (~bad).mean(),
                   righe_5x_filtrato=len(filt), sotto_5x=bool(len(filt) < MULT * n),
                   decessi_10x=int(y10.sum()), prev_10x=100 * y10.mean(),
                   decessi_5x_nonfiltrato=int(y10.iloc[:MULT * n].sum()), prev_5x_nonfiltrato=100 * y10.iloc[:MULT * n].mean(),
                   decessi_5x_filtrato=int(pd.to_numeric(filt[outc]).sum()),
                   prev_5x_filtrato=100 * pd.to_numeric(filt[outc]).mean() if len(filt) else None,
                   violazioni_10x={k: int(V[k].sum()) for k in V.columns}, violazioni_10x_qualsiasi=int(bad.sum()),
                   violazioni_5x_nonfiltrato={k: int(V5[k].sum()) for k in V5.columns},
                   violazioni_5x_nonfiltrato_qualsiasi=int(V5.any(axis=1).sum()))
    base = dict(gen="CTGAN", coorte=coorte, r=r, f=f, seed=SEED6B, epoche=EPOCHS, batch_size=BATCH[coorte],
                colonne_apprese=fit_df.shape[1] - 1, t_fit_s=round(t_fit, 1),
                threads=int(os.environ["OMP_NUM_THREADS"]), gpu=torch.cuda.get_device_name(0))
    atomic_pickle(s10, od / "syn_10x_nonfiltrato.pkl")
    if arm == "G0n":
        atomic_pickle(s10.head(MULT * n), od / f"syn_{MULT}x.pkl")
        fd = gdir("G0n-filt", r, f)
        fd.mkdir(parents=True, exist_ok=True)
        atomic_pickle(s10, fd / "syn_10x_nonfiltrato.pkl")
        atomic_pickle(filt, fd / f"syn_{MULT}x.pkl")
        atomic_json(dict(base, braccio="G0n-filt", origine=str(od.relative_to(ROOT)), **stats_f), fd / "done.json")
        syn.save(str(od / "model.pkl"))
        atomic_json(dict(base, braccio="G0n", filtrato_in=str(fd.relative_to(ROOT)), **stats_f), od / "done.json")
    else:
        atomic_pickle(filt, od / f"syn_{MULT}x.pkl")
        syn.save(str(od / "model.pkl"))
        atomic_json(dict(base, braccio=arm, colonne_derivate=DER_BASE, colonne_escluse=G_TECH, **stats_f), od / "done.json")


# ------------------------------------------------------------------ predizione (come fase6_job.run)
def run_pred(regime, arm, r, f):
    coorte, sch = COORTE6B[arm], SCHEMA6B[arm]
    outc = OUTCOME[coorte]
    od = odir(regime, arm, r, f)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    dfold = DATI / f"{coorte}_r{r}f{f}"
    real_tr = pd.read_pickle(dfold / f"train_{sch}.pkl").reset_index(drop=True)
    real_te = pd.read_pickle(dfold / f"test_{sch}.pkl").reset_index(drop=True)
    assert not set(real_tr.PAZ_ID) & set(real_te.PAZ_ID)
    src = gdir(arm, r, f)
    assert (src / "done.json").exists(), src
    syn = pd.read_pickle(src / f"syn_{MULT}x.pkl").reset_index(drop=True)
    assert list(syn.columns) == [c for c in real_tr.columns if not (arm == "G-base-TIMA" and c in G_TECH)]
    res = dict(regime=regime, braccio=arm, schema=sch, gen="CTGAN", coorte=coorte, r=r, f=f, seed=SEED6B, dim=f"{MULT}x",
               n_test=len(real_te), eventi_test=int(real_te[outc].sum()), n_sint=len(syn), threads=F6.T)
    ev_syn = int(pd.to_numeric(syn[outc]).sum())
    res["eventi_sint"] = ev_syn
    if regime == "TSTR" and ev_syn < F6.MIN_EVENTI_TSTR:
        res.update(stimabile=False, motivo=f"sintetico con {ev_syn} decessi (< {F6.MIN_EVENTI_TSTR})")
        F6.atomic_json(res, od / "done.json")
        return
    train = syn if regime == "TSTR" else pd.concat([real_tr, syn], ignore_index=True)
    res["stimabile"] = True
    res["n_train"], res["eventi_train"] = len(train), int(pd.to_numeric(train[outc]).sum())
    cont, binr, cat = F6.roles(real_tr, sch)
    Xtr, ytr = F6.prep(train, cont, binr, cat), pd.to_numeric(train[outc]).astype(int).values
    Xte, yte = F6.prep(real_te, cont, binr, cat), real_te[outc].astype(int).values
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for model in F6.MODELS:
        mj = od / f"model_{model}.json"
        if mj.exists():
            continue
        t0 = time.time()
        pipe, g = F6.grid(model, F6.make_pre(cont, binr, cat))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            gs = GridSearchCV(pipe, g, cv=cv, scoring="roc_auc", n_jobs=1, refit=True).fit(Xtr, ytr)
        n_conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        p = gs.predict_proba(Xte)[:, 1]
        mres = dict(modello=model, best_params={k[3:]: v for k, v in gs.best_params_.items()},
                    cv_auc=float(gs.best_score_), avvisi_convergenza=n_conv, t_s=round(time.time() - t0, 1),
                    **F6.test_metrics(yte, p))
        if model == "LR":
            best = gs.best_estimator_
            names = best.named_steps["pre"].get_feature_names_out()
            sd = best.named_steps["pre"].transform(Xtr).std(axis=0)
            beta = best.named_steps["m"].coef_[0]
            F6.atomic_csv(pd.DataFrame({"termine": names, "beta": beta, "sd_train": sd, "beta_std": beta * sd}),
                          od / "coef_LR.csv")
        if model in ("LR", "XGB"):
            joblib.dump(gs.best_estimator_, od / f"model_{model}.joblib")
        F6.atomic_csv(pd.DataFrame({"PAZ_ID": real_te.PAZ_ID.values, "y": yte, "p": p}), od / f"pred_{model}.csv")
        F6.atomic_json(mres, mj)
    res["modelli"] = {mo: json.load(open(od / f"model_{mo}.json")) for mo in F6.MODELS}
    F6.atomic_json(res, od / "done.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gen":
        run_gen(a[1], int(a[2]), int(a[3]))
    else:
        run_pred(a[0], a[1], int(a[2]), int(a[3]))
