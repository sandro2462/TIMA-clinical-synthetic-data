"""FASE 6: un singolo lavoro = un insieme di addestramento, tre modelli (LR elastic net, XGBoost, random forest),
valutati sul test reale mai visto dello split (sezioni 6-9 del piano; decisioni PI 9/11/2026).
  python fase6_job.py TRTR  SCHEMA - R F 0 0          SCHEMA in {G0 (COVID), G-cur (GIROC curato), G-raw (GIROC grezzo)}
  python fase6_job.py TSTR  BRACCIO GEN R F SEED MULT
  python fase6_job.py TRSTR BRACCIO GEN R F SEED MULT
- Dati: training e test reali dello split dalla fase 4 (imputazione in-fold; test imputato senza outcome);
  sintetici syn_{MULT}x.pkl della fase 4. G-raw usa il proprio schema anche per i reali di test.
- Predittori: tutte le colonne tranne outcome e escluse (COVID: HospitalDays, ICUlength, Intubation; GIROC:
  EUROSCORE_IMPUTATO, VALVOLE_IMPUTATE, PAZ_ID).
- Preprocessing (dentro la pipeline, quindi stimato sul solo training di ogni fold interno): continue standardizzate;
  0/1 come numero; altre categoriche one-hot con categorie del training (sconosciute ignorate). Ruoli delle colonne
  fissati dallo schema reale del braccio, uguali per tutti i regimi.
- Tuning: griglie congelate (PI 4/11/2026), GridSearchCV con CV interna stratificata 5 fold, scoring AUC.
- TSTR con meno di 10 decessi nel file sintetico: "non stimabile", non addestrato (PI 9/11/2026). TRSTR sempre.
Checkpoint per modello (model_<M>.json scritto per ultimo); done.json a fine lavoro (atomico).
TIMA_TEST=1: output in 04_predizione/_test."""
import json
import sys
import time
import warnings

from tima_prep import *   # limiti di thread per primi
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

T = int(os.environ["OMP_NUM_THREADS"])
TEST = os.environ.get("TIMA_TEST") == "1"
GEN_ROOT = ROOT / "02_generazione"
OUT_ROOT = ROOT / "04_predizione" / ("_test" if TEST else "")
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}
EXCL = {"covid": {"PAZ_ID", "Death", "HospitalDays", "ICUlength", "Intubation"},
        "giroc": {"PAZ_ID", "DECESSO_EARLY", "EUROSCORE_IMPUTATO", "VALVOLE_IMPUTATE"}}
MIN_EVENTI_TSTR = 10
MODELS = ["LR", "XGB", "RF"]


def schema_of(arm):
    """schema dei reali: G1 usa i reali COVID (come G0); G-TIMA usa il curato (come G-cur)."""
    return {"G1": "G0", "G-TIMA": "G-cur"}.get(arm, arm)


def out_dir(regime, arm, gen, r, f, seed, m):
    if regime == "TRTR":
        return OUT_ROOT / "TRTR" / arm / f"r{r}f{f}"
    return OUT_ROOT / regime / gen / arm / f"r{r}f{f}_s{seed}_{m}x"


def atomic_json(obj, path):
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)


def atomic_csv(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


# ------------------------------------------------------------------ colonne e pipeline
def roles(real, arm):
    coorte = COORTE[arm]
    num = GRAW_CONT if schema_of(arm) == "G-raw" else {"covid": COVID_NUM, "giroc": GCUR_NUM}[coorte]
    preds = [c for c in real.columns if c not in EXCL[coorte]]
    cont = [c for c in preds if c in num]
    binr = [c for c in preds if c not in cont and pd.api.types.is_numeric_dtype(real[c])
            and real[c].notna().all() and set(pd.unique(real[c])) <= {0, 1}]
    cat = [c for c in preds if c not in cont and c not in binr]
    return cont, binr, cat


def prep(d, cont, binr, cat):
    X = pd.DataFrame(index=d.index)
    for c in cont + binr:
        X[c] = pd.to_numeric(d[c]).astype(float)
    for c in cat:
        X[c] = d[c].astype(str).where(d[c].notna(), "NA")
    return X[cont + binr + cat]


def make_pre(cont, binr, cat):
    return ColumnTransformer([("cont", StandardScaler(), cont), ("bin", "passthrough", binr),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])


def grid(model, pre):
    if model == "LR":
        est = LogisticRegression(solver="saga", penalty="elasticnet", max_iter=5000, random_state=SEED)
        g = {"m__C": [0.01, 0.03, 0.1, 0.3, 1, 3], "m__l1_ratio": [0, 0.5, 1]}
    elif model == "RF":
        est = RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=T, random_state=SEED)
        g = {"m__min_samples_leaf": [1, 5, 10], "m__class_weight": [None, "balanced"]}
    else:
        est = XGBClassifier(device="cuda", tree_method="hist", n_estimators=300, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, random_state=SEED, verbosity=0, n_jobs=T)
        g = {"m__max_depth": [2, 3, 4], "m__min_child_weight": [1, 5]}
    return Pipeline([("pre", pre), ("m", est)]), g


# ------------------------------------------------------------------ metriche sul test
def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calib_intercept(y, p):
    """calibration-in-the-large: intercetta a con offset logit(p) (Newton)."""
    o, a = _logit(p), 0.0
    for _ in range(100):
        q = 1 / (1 + np.exp(-(a + o)))
        g, h = np.sum(y - q), np.sum(q * (1 - q))
        step = g / h
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def calib_slope(y, p):
    """slope: logistica y ~ b0 + b1·logit(p) (Newton, non penalizzata)."""
    X = np.column_stack([np.ones(len(p)), _logit(p)])
    b = np.zeros(2)
    for _ in range(100):
        q = 1 / (1 + np.exp(-X @ b))
        W = q * (1 - q)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H + 1e-12 * np.eye(2), X.T @ (y - q))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return float(b[0]), float(b[1])


def test_metrics(y, p):
    prev = y.mean()
    brier = float(np.mean((p - y) ** 2))
    a0, slope = calib_slope(y, p)
    return dict(auc=float(roc_auc_score(y, p)), brier=brier, scaled_brier=float(1 - brier / (prev * (1 - prev))),
                cal_intercept=calib_intercept(y, p), cal_slope=slope, n_test=len(y), eventi_test=int(y.sum()))


# ------------------------------------------------------------------ lavoro
def run(regime, arm, gen, r, f, seed, m):
    coorte = COORTE[arm]
    outc = OUTCOME[coorte]
    od = out_dir(regime, arm, gen, r, f, seed, m)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    sch = schema_of(arm)
    dfold = GEN_ROOT / "dati_fold" / f"{coorte}_r{r}f{f}"
    real_tr = pd.read_pickle(dfold / f"train_{sch}.pkl").reset_index(drop=True)
    real_te = pd.read_pickle(dfold / f"test_{sch}.pkl").reset_index(drop=True)
    assert not set(real_tr.PAZ_ID) & set(real_te.PAZ_ID)
    res = dict(regime=regime, braccio=arm, schema=sch, gen=gen, coorte=coorte, r=r, f=f, seed=seed, dim=f"{m}x" if m else None,
               n_test=len(real_te), eventi_test=int(real_te[outc].sum()), threads=T)
    if regime == "TRTR":
        train = real_tr
    else:
        src = GEN_ROOT / gen / arm / f"r{r}f{f}_s{seed}"
        assert (src / "done.json").exists(), src
        syn = pd.read_pickle(src / f"syn_{m}x.pkl").reset_index(drop=True)
        assert list(syn.columns) == list(real_tr.columns)
        ev_syn = int(pd.to_numeric(syn[outc]).sum())
        res["eventi_sint"] = ev_syn
        if regime == "TSTR" and ev_syn < MIN_EVENTI_TSTR:
            res.update(stimabile=False, motivo=f"sintetico con {ev_syn} decessi (< {MIN_EVENTI_TSTR})")
            atomic_json(res, od / "done.json")
            return
        train = syn if regime == "TSTR" else pd.concat([real_tr, syn], ignore_index=True)
    res["stimabile"] = True
    res["n_train"], res["eventi_train"] = len(train), int(pd.to_numeric(train[outc]).sum())
    cont, binr, cat = roles(real_tr, arm)
    Xtr, ytr = prep(train, cont, binr, cat), pd.to_numeric(train[outc]).astype(int).values
    Xte, yte = prep(real_te, cont, binr, cat), real_te[outc].astype(int).values
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    preds = pd.DataFrame({"PAZ_ID": real_te.PAZ_ID.values, "y": yte})
    for model in MODELS:
        mj = od / f"model_{model}.json"
        if mj.exists():                                  # checkpoint del modello
            preds[model] = pd.read_csv(od / f"pred_{model}.csv")["p"].values
            continue
        t0 = time.time()
        pipe, g = grid(model, make_pre(cont, binr, cat))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            gs = GridSearchCV(pipe, g, cv=cv, scoring="roc_auc", n_jobs=1, refit=True).fit(Xtr, ytr)
        n_conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        p = gs.predict_proba(Xte)[:, 1]
        mres = dict(modello=model, best_params={k[3:]: v for k, v in gs.best_params_.items()},
                    cv_auc=float(gs.best_score_), avvisi_convergenza=n_conv, t_s=round(time.time() - t0, 1),
                    **test_metrics(yte, p))
        if model == "LR":                                # coefficienti standardizzati (decisione PI 9/11)
            best = gs.best_estimator_
            names = best.named_steps["pre"].get_feature_names_out()
            sd = best.named_steps["pre"].transform(Xtr).std(axis=0)
            beta = best.named_steps["m"].coef_[0]
            atomic_csv(pd.DataFrame({"termine": names, "beta": beta, "sd_train": sd, "beta_std": beta * sd}),
                       od / "coef_LR.csv")
        if model in ("LR", "XGB"):                       # modelli salvati per SHAP (fase 8)
            joblib.dump(gs.best_estimator_, od / f"model_{model}.joblib")
        atomic_csv(pd.DataFrame({"PAZ_ID": real_te.PAZ_ID.values, "y": yte, "p": p}), od / f"pred_{model}.csv")
        atomic_json(mres, mj)
        preds[model] = p
    res["modelli"] = {mo: json.load(open(od / f"model_{mo}.json")) for mo in MODELS}
    atomic_json(res, od / "done.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], a[2], int(a[3]), int(a[4]), int(a[5]), int(a[6]))
