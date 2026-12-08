"""SENSIBILITÀ ESPLORATIVA POST HOC S1-S2 sul braccio G-raw (DEVIAZIONI.md, voce dell'11/11/2026; fase_corrente = 6s).
  python fase6s_job.py prep  VAR R F     imputazione in-fold del grezzo modificato (VAR in {S1, S2})
  python fase6s_job.py gen   VAR R F     CTGAN (iperparametri congelati, seed 20261104), campione 10x, file 5x
  python fase6s_job.py TSTR  VAR R F     logistica elastic net su syn 5x, test reale dello split
  python fase6s_job.py TRTR  VAR R F     logistica elastic net sul training reale modificato
S1 = G-raw senza ADD_EUROSCORE e distanza_in_gg.
S2 = S1 con PREGRESSAPROTESI -> TIPO_PREGRESSAPROTESI_DER e NEOPLASIA -> NEOPLASIA_DER (valori del file curato per
     PAZ_ID, armonizzazione del curato); SEDE_ENDOCARDITE invariata.
Imputazione come fase 4 (giroc_raw_fold), senza le due colonne: MICE stimato sul training con outcome, applicato al test
senza outcome; seed SEED + 100 r + f. Un lavoro è completo solo se esiste done.json (atomico).
TIMA_TEST=1: 20 epoche, output in _test."""
import json
import random
import sys
import time
import warnings

from fase4_job import *          # tima_prep, limiti di thread, torch, CTGAN, BATCH, make_metadata, ids_of, atomic_*
import fase6_job as F6
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold

TEST = os.environ.get("TIMA_TEST") == "1"
EPOCHS = 20 if TEST else 30000
BASE = ROOT / "02_generazione" / ("_test" if TEST else "") / "sensibilita_graw"
OUT = ROOT / "04_predizione" / ("_test" if TEST else "") / "sensibilita_graw"
DROP = ["ADD_EUROSCORE", "distanza_in_gg"]
CONT = ["FE", "LOGISTIC_EUROSCORE"]                  # GRAW_CONT senza le due colonne
MULT = 5


def fold_dir(var, r, f):
    return BASE / "dati_fold" / f"{var}_r{r}f{f}"


def gen_dir(var, r, f):
    return BASE / "CTGAN" / var / f"r{r}f{f}_s{SEED}"


def pred_dir(regime, var, r, f):
    return OUT / regime / var / (f"r{r}f{f}_s{SEED}_{MULT}x" if regime == "TSTR" else f"r{r}f{f}")


def variant_raw(var):
    r = giroc_raw_clean().drop(columns=DROP)
    if var == "S2":
        c = load_giroc_cur().set_index("PAZ_ID")
        for old, new in [("PREGRESSAPROTESI", "TIPO_PREGRESSAPROTESI_DER"), ("NEOPLASIA", "NEOPLASIA_DER")]:
            pos = list(r.columns).index(old)
            vals = c.loc[r.index, new]
            r = r.drop(columns=old)
            r.insert(pos, new, vals.astype(str).values)      # stringhe, come il resto del grezzo
        assert r[["TIPO_PREGRESSAPROTESI_DER", "NEOPLASIA_DER"]].notna().all().all()
    return r


# ------------------------------------------------------------------ prep (come giroc_raw_fold, senza DROP)
def run_prep(var, r, f):
    d = fold_dir(var, r, f)
    if (d / "done.json").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr_ids, te_ids = ids_of("giroc", r, f)
    seed = SEED + 100 * r + f
    raw = variant_raw(var)
    X = raw.copy()
    X["ETA_C"] = eta_centro(X.ETA_FASCIA)
    bin_complete = [c for c in raw.columns if c not in CONT + ["PAZ_ID", "DECESSO_EARLY"]
                    and raw[c].notna().all() and set(raw[c].unique()) <= {"0", "1"}]
    for c in bin_complete:
        X[c] = X[c].astype(float)
    to_imp = [c for c in CONT if raw[c].isna().any()]
    tr, te = impute_fold(X, tr_ids, te_ids, to_imp, CONT + bin_complete + ["ETA_C"], ["LOGISTIC_EUROSCORE"],
                         "DECESSO_EARLY", seed)
    for c in bin_complete:
        tr[c], te[c] = raw.loc[tr.index, c], raw.loc[te.index, c]
    for c in CONT:
        dec = 0 if c != "LOGISTIC_EUROSCORE" else 2
        tr[c], te[c] = tr[c].round(dec), te[c].round(dec)
    tr, te = tr.drop(columns="ETA_C"), te.drop(columns="ETA_C")
    assert set(tr.PAZ_ID) == set(tr_ids) and set(te.PAZ_ID) == set(te_ids)
    assert tr[CONT].notna().all().all() and te[CONT].notna().all().all()
    atomic_pickle(tr, d / "train.pkl")
    atomic_pickle(te, d / "test.pkl")
    atomic_json(dict(var=var, r=r, f=f, n_train=len(tr), n_test=len(te), seed_imputazione=seed, colonne=tr.shape[1],
                     colonne_imputate=to_imp, predittori_mice=CONT + bin_complete + ["ETA_C"],
                     t_s=round(time.time() - t0, 1)), d / "done.json")


# ------------------------------------------------------------------ gen (come run_gen per G-raw)
def run_gen(var, r, f):
    od = gen_dir(var, r, f)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    train = pd.read_pickle(fold_dir(var, r, f) / "train.pkl")
    n = len(train)
    md = make_metadata(train, CONT)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    syn = CTGANSynthesizer(md, epochs=EPOCHS, batch_size=BATCH["giroc"], enable_gpu=True, verbose=False)
    t0 = time.time()
    syn.fit({"t": train})
    t_fit = time.time() - t0
    target = 10 * n
    s10 = syn.sample(max(2 * target, 5000))["t"].reset_index(drop=True).head(target).reset_index(drop=True)
    s10["PAZ_ID"] = np.arange(1, len(s10) + 1)
    atomic_pickle(s10, od / "syn_10x.pkl")
    atomic_pickle(s10.head(MULT * n), od / f"syn_{MULT}x.pkl")
    syn.save(str(od / "model.pkl"))
    atomic_json(dict(gen="CTGAN", var=var, r=r, f=f, seed=SEED, n_train=n, epoche=EPOCHS, batch_size=BATCH["giroc"],
                     colonne_apprese=train.shape[1] - 1, t_fit_s=round(t_fit, 1), n_10x=len(s10),
                     threads=int(os.environ["OMP_NUM_THREADS"]), gpu=torch.cuda.get_device_name(0)), od / "done.json")


# ------------------------------------------------------------------ predizione (sola LR, come fase6_job)
def run_pred(regime, var, r, f):
    od = pred_dir(regime, var, r, f)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    real_tr = pd.read_pickle(fold_dir(var, r, f) / "train.pkl").reset_index(drop=True)
    real_te = pd.read_pickle(fold_dir(var, r, f) / "test.pkl").reset_index(drop=True)
    assert not set(real_tr.PAZ_ID) & set(real_te.PAZ_ID)
    outc = "DECESSO_EARLY"
    res = dict(regime=regime, var=var, r=r, f=f, seed=SEED if regime == "TSTR" else None, modello="LR",
               n_test=len(real_te), eventi_test=int(real_te[outc].sum()), threads=F6.T)
    if regime == "TSTR":
        syn = pd.read_pickle(gen_dir(var, r, f) / f"syn_{MULT}x.pkl").reset_index(drop=True)
        assert list(syn.columns) == list(real_tr.columns)
        ev = int(pd.to_numeric(syn[outc]).sum())
        res["eventi_sint"] = ev
        if ev < F6.MIN_EVENTI_TSTR:
            res.update(stimabile=False, motivo=f"sintetico con {ev} decessi (< {F6.MIN_EVENTI_TSTR})")
            F6.atomic_json(res, od / "done.json")
            return
        train = syn
    else:
        train = real_tr
    cont, binr, cat = F6.roles(real_tr, "G-raw")
    assert cont == CONT
    Xtr, ytr = F6.prep(train, cont, binr, cat), pd.to_numeric(train[outc]).astype(int).values
    Xte, yte = F6.prep(real_te, cont, binr, cat), real_te[outc].astype(int).values
    t0 = time.time()
    pipe, g = F6.grid("LR", F6.make_pre(cont, binr, cat))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        gs = GridSearchCV(pipe, g, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="roc_auc",
                          n_jobs=1, refit=True).fit(Xtr, ytr)
    p = gs.predict_proba(Xte)[:, 1]
    best = gs.best_estimator_
    names = best.named_steps["pre"].get_feature_names_out()
    sd = best.named_steps["pre"].transform(Xtr).std(axis=0)
    beta = best.named_steps["m"].coef_[0]
    F6.atomic_csv(pd.DataFrame({"termine": names, "beta": beta, "sd_train": sd, "beta_std": beta * sd}), od / "coef_LR.csv")
    F6.atomic_csv(pd.DataFrame({"PAZ_ID": real_te.PAZ_ID.values, "y": yte, "p": p}), od / "pred_LR.csv")
    res.update(stimabile=True, n_train=len(train), eventi_train=int(ytr.sum()), predittori=len(cont + binr + cat),
               termini=len(names), best_params={k[3:]: v for k, v in gs.best_params_.items()}, cv_auc=float(gs.best_score_),
               avvisi_convergenza=sum(issubclass(x.category, ConvergenceWarning) for x in w),
               t_s=round(time.time() - t0, 1), **F6.test_metrics(yte, p))
    F6.atomic_json(res, od / "done.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"prep": run_prep, "gen": run_gen}.get(a[0], lambda v, r, f: run_pred(a[0], v, r, f))(a[1], int(a[2]), int(a[3]))
