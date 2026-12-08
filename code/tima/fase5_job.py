"""FASE 5: un singolo lavoro = un file sintetico della fase 4 (coerenza 8.2 e fedeltà 8.3 del piano).
  python fase5_job.py GEN BRACCIO R F SEED MULT
Riferimento reale = training dello split per quel braccio (i dati che il generatore ha visto).
Calcola:
  8.2  violazioni per regola (conteggi; IC di Wilson in fase di riepilogo);
  8.3  SDV Quality Report (column shapes, column pair trends; per variabile e complessivi);
       distinguibilità: gradient boosting reale vs sintetico, CV 5 fold -> AUC e pMSE (propensity out-of-fold);
       coefficienti della logistica non penalizzata reale vs sintetico (segno e grandezza).
Un lavoro è completo solo se esiste done.json (scritto per ultimo, atomico).
Pair trends su tutte le coppie (richiesta PI 9/11): ColumnPairTrends di sdmetrics con soglie 0 (il quality report
di sdmetrics 0.33 valuta solo le coppie con |r| reale > 0.5 o V di Cramér reale > 0.3); dettagli in
column_pair_trends_tutte.csv; il lavoro è completo solo se done.json contiene "pt_tutte". Se done.json esiste già
senza questa parte, si calcola solo questa e si riscrive done.json (atomico).
TIMA_TEST=1: output in 03_metriche_fedelta/_test."""
import json
import sys
import time
import warnings

from tima_prep import *   # limiti di thread per primi
from sdv.evaluation import evaluate_quality
from sdmetrics.reports.single_table._properties.column_pair_trends import ColumnPairTrends
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr

TEST = os.environ.get("TIMA_TEST") == "1"
GEN_ROOT = ROOT / "02_generazione"
OUT_ROOT = ROOT / "03_metriche_fedelta" / ("_test" if TEST else "")
ARMS = {"covid": ["G0", "G1"], "giroc": ["G-raw", "G-cur", "G-TIMA"]}
NOT_PREDICTORS = {"covid": {"PAZ_ID", "Death", "HospitalDays", "ICUlength", "Intubation"},
                  "giroc": {"PAZ_ID", "DECESSO_EARLY", "EUROSCORE_IMPUTATO", "VALVOLE_IMPUTATE"}}


def coorte_of(arm):
    return "covid" if arm in ARMS["covid"] else "giroc"


def out_dir(gen, arm, r, f, seed, m):
    return OUT_ROOT / gen / arm / f"r{r}f{f}_s{seed}_{m}x"


def atomic_json(obj, path):
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)


def atomic_csv(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def rules_of(arm, d, train):
    if coorte_of(arm) == "covid":
        return covid_rules(d)
    if arm == "G-raw":
        return raw_rules(d, set(train.ETA_FASCIA))
    r = giroc_rules(d, giroc_allowed_cats(train))
    r.update(cur_extra_rules(d))
    return r


def num_cols(arm):
    return GRAW_CONT if arm == "G-raw" else {"covid": COVID_NUM, "giroc": GCUR_NUM}[coorte_of(arm)]


# ------------------------------------------------------------------ distinguibilità
def as_features(df, num):
    X = df.drop(columns="PAZ_ID").copy()
    for c in X.columns:
        if c in num:
            X[c] = pd.to_numeric(X[c]).astype(float)
        else:
            X[c] = X[c].astype(str).where(X[c].notna(), "NA")
    return X


def distinguishability(real, syn, num):
    X = pd.concat([as_features(real, num), as_features(syn, num)], ignore_index=True)
    for c in X.columns:
        if c not in num:
            X[c] = pd.Categorical(X[c])
    y = np.r_[np.zeros(len(real)), np.ones(len(syn))]
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        clf = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=SEED)
        clf.fit(X.iloc[tr], y[tr])
        p[te] = clf.predict_proba(X.iloc[te])[:, 1]
    c = y.mean()
    return dict(dist_auc=float(roc_auc_score(y, p)), pmse=float(np.mean((p - c) ** 2)), pmse_c=float(c))


# ------------------------------------------------------------------ logistica non penalizzata
class Encoder:
    """Fissato sul training reale: continue standardizzate; 0/1 come numero; altre categoriche one-hot,
    riferimento = categoria più frequente; colonne/dummy costanti nel reale escluse."""

    def __init__(self, real, num, predictors):
        self.spec = []
        for c in predictors:
            s = real[c]
            if c in num:
                v = pd.to_numeric(s).astype(float)
                if v.std() > 0:
                    self.spec.append(("num", c, v.mean(), v.std()))
            elif s.notna().all() and set(pd.unique(s)) <= {0, 1}:
                if s.nunique() == 2:
                    self.spec.append(("bin", c, None, None))
            else:
                v = s.astype(str).where(s.notna(), "NA")
                cats = v.value_counts()
                for k in cats.index[1:]:            # la più frequente è il riferimento
                    self.spec.append(("dum", c, k, None))

    def names(self):
        return [c if t != "dum" else f"{c}={a}" for t, c, a, _ in self.spec]

    def transform(self, d):
        cols = []
        for t, c, a, b in self.spec:
            if t == "num":
                cols.append((pd.to_numeric(d[c]).astype(float) - a) / b)
            elif t == "bin":
                cols.append(pd.to_numeric(d[c]).astype(float))
            else:
                cols.append((d[c].astype(str).where(d[c].notna(), "NA") == a).astype(float))
        return np.column_stack(cols)


def fit_logit(X, y):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LogisticRegression(penalty=None, solver="newton-cholesky", max_iter=1000)
        m.fit(X, y)
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in w)
    return m.coef_[0], float(m.intercept_[0]), conv


def logit_compare(real, syn, arm):
    coorte = coorte_of(arm)
    outc = OUTCOME[coorte]
    preds = [c for c in real.columns if c not in NOT_PREDICTORS[coorte]]
    enc = Encoder(real, num_cols(arm), preds)
    Xr, Xs = enc.transform(real), enc.transform(syn)
    yr, ys = real[outc].astype(int).values, pd.to_numeric(syn[outc]).astype(int).values
    br, ar, cr = fit_logit(Xr, yr)
    if len(np.unique(ys)) < 2:      # es. nessun decesso nel sintetico: logistica non stimabile, non è un errore del lavoro
        return dict(logit_stimabile=False, logit_motivo="sintetico con una sola classe di outcome",
                    logit_n_termini=len(br), logit_eventi_reale=int(yr.sum()), logit_eventi_sint=int(ys.sum()),
                    logit_conv_reale=cr, logit_maxabs_reale=float(np.abs(br).max()),
                    logit_termini_absgt10_reale=int((np.abs(br) > 10).sum())), \
            pd.DataFrame({"termine": enc.names(), "beta_reale": br})
    bs, as_, cs = fit_logit(Xs, ys)
    const_syn = Xs.std(axis=0) == 0
    coef = pd.DataFrame({"termine": enc.names(), "beta_reale": br, "beta_sint": bs, "costante_nel_sint": const_syn})
    ok = ~const_syn
    res = dict(
        logit_stimabile=True, logit_n_termini=len(br), logit_eventi_reale=int(yr.sum()), logit_eventi_sint=int(ys.sum()),
        logit_conv_reale=cr, logit_conv_sint=cs,
        logit_maxabs_reale=float(np.abs(br).max()), logit_maxabs_sint=float(np.abs(bs).max()),
        logit_termini_costanti_sint=int(const_syn.sum()),
        logit_termini_absgt10_reale=int((np.abs(br) > 10).sum()), logit_termini_absgt10_sint=int((np.abs(bs) > 10).sum()),
        logit_concordanza_segno=float(np.mean(np.sign(br[ok]) == np.sign(bs[ok]))),
        logit_spearman=float(spearmanr(br[ok], bs[ok]).statistic) if ok.sum() > 2 else np.nan,
        logit_mediana_absdiff=float(np.median(np.abs(br[ok] - bs[ok]))),
    )
    return res, coef


# ------------------------------------------------------------------ pair trends su tutte le coppie
def pair_trends_all(real, syn, md, od):
    p = ColumnPairTrends()            # soglie 0: tutte le coppie contribuiscono
    score = p.get_score(real, syn, md.to_dict()["tables"]["t"])
    d = p.details
    atomic_csv(d, od / "column_pair_trends_tutte.csv")
    return dict(pt_tutte=float(score), pt_tutte_valutate=int(d.Score.notna().sum()), pt_tutte_coppie=len(d))


def is_complete(od):
    try:
        return "pt_tutte" in json.load(open(od / "done.json"))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


# ------------------------------------------------------------------ lavoro
def run(gen, arm, r, f, seed, m):
    coorte = coorte_of(arm)
    od = out_dir(gen, arm, r, f, seed, m)
    if is_complete(od):
        return
    if (od / "done.json").exists():   # completato prima dell'aggiunta: solo i pair trends su tutte le coppie
        res = json.load(open(od / "done.json"))
        src = GEN_ROOT / gen / arm / f"r{r}f{f}_s{seed}"
        real = pd.read_pickle(GEN_ROOT / "dati_fold" / f"{coorte}_r{r}f{f}" / f"train_{arm}.pkl").reset_index(drop=True)
        syn = pd.read_pickle(src / f"syn_{m}x.pkl").reset_index(drop=True)
        t0 = time.time()
        res.update(pair_trends_all(real, syn, make_metadata(real, num_cols(arm)), od))
        res["t_s"]["pt_tutte"] = round(time.time() - t0, 1)
        atomic_json(res, od / "done.json")
        return
    od.mkdir(parents=True, exist_ok=True)
    src = GEN_ROOT / gen / arm / f"r{r}f{f}_s{seed}"
    assert (src / "done.json").exists(), f"generazione non completa: {src}"
    real = pd.read_pickle(GEN_ROOT / "dati_fold" / f"{coorte}_r{r}f{f}" / f"train_{arm}.pkl").reset_index(drop=True)
    syn = pd.read_pickle(src / f"syn_{m}x.pkl").reset_index(drop=True)
    assert len(syn) == m * len(real) and list(syn.columns) == list(real.columns)
    res = dict(gen=gen, braccio=arm, coorte=coorte, r=r, f=f, seed=seed, dim=f"{m}x",
               n_reale=len(real), n_sint=len(syn), threads=int(os.environ["OMP_NUM_THREADS"]))
    t = {}

    t0 = time.time()                                   # 8.2
    rr = rules_of(arm, syn, train=real)
    res["violazioni_n"] = {k: int(v.sum()) for k, v in rr.items()}
    t["regole"] = time.time() - t0

    t0 = time.time()                                   # 8.3 SDV quality
    md = make_metadata(real, num_cols(arm))
    qr = evaluate_quality(real, syn, md, verbose=False)
    props = {p.Property: float(p.Score) for p in qr.get_properties().itertuples()}
    res["quality"] = float(qr.get_score())
    res["column_shapes"] = props.get("Column Shapes")
    res["column_pair_trends"] = props.get("Column Pair Trends")
    sh = qr.get_details("Column Shapes")
    tr_ = qr.get_details("Column Pair Trends")
    atomic_csv(sh, od / "column_shapes.csv")
    atomic_csv(tr_, od / "column_pair_trends.csv")
    t["quality"] = time.time() - t0
    res["pt_sdv_valutate"] = int(tr_["Meets Threshold?"].astype("boolean").fillna(False).sum())
    res["pt_sdv_coppie"] = len(tr_)
    t0 = time.time()
    res.update(pair_trends_all(real, syn, md, od))
    t["pt_tutte"] = time.time() - t0

    t0 = time.time()                                   # 8.3 distinguibilità
    res.update(distinguishability(real, syn, num_cols(arm)))
    t["distinguibilita"] = time.time() - t0

    t0 = time.time()                                   # 8.3 coefficienti logistici
    lr, coef = logit_compare(real, syn, arm)
    res.update(lr)
    atomic_csv(coef, od / "coef_logit.csv")
    t["logit"] = time.time() - t0

    res["t_s"] = {k: round(v, 1) for k, v in t.items()}
    atomic_json(res, od / "done.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[0], a[1], int(a[2]), int(a[3]), int(a[4]), int(a[5]))
