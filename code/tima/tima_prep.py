"""TIMA: preparazione dei bracci, imputazione in-fold (sezione 6), metadata SDV,
regole aggiuntive per il confronto G-raw / G-cur / G-TIMA (R1, R2; decisione PI del 4/11/2026)."""
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from tima_common import *

warnings.filterwarnings("ignore", category=UserWarning)

N_IMP, MAX_IT = 20, 25          # come NOTE_IMPUTAZIONE.txt

# ------------------------------------------------------------------ età (centro della fascia)
def eta_centro(s):
    def f(x):
        x = str(x).strip()
        if x.endswith("+"):
            return float(x[:-1]) + 2.5         # "80+" -> 82.5 (fascia di 5 anni come le altre)
        a, b = x.split("-")
        return (float(a) + float(b) + 1) / 2   # "70-74" -> 72.5
    return s.map(f)


# ------------------------------------------------------------------ MICE in-fold
def _mice(X_tr, X_te, log_cols, seed):
    """Stima su X_tr, applica a X_tr e X_te. Mediana di N_IMP imputazioni, sample_posterior.
    Ritorna X_tr e X_te imputati (solo le celle mancanti cambiano), limitati al range osservato in X_tr."""
    X_tr, X_te = X_tr.copy(), (None if X_te is None else X_te.copy())
    for c in log_cols:
        X_tr[c] = np.log(X_tr[c])
        if X_te is not None:
            X_te[c] = np.log(X_te[c])
    lo, hi = X_tr.min(), X_tr.max()
    imps_tr, imps_te = [], []
    for i in range(N_IMP):
        imp = IterativeImputer(estimator=BayesianRidge(), sample_posterior=True, max_iter=MAX_IT,
                               random_state=seed + i, skip_complete=True)
        imps_tr.append(imp.fit_transform(X_tr))
        if X_te is not None:
            imps_te.append(imp.transform(X_te))
    out = []
    for X, imps in [(X_tr, imps_tr), (X_te, imps_te)]:
        if X is None:
            out.append(None)
            continue
        med = pd.DataFrame(np.median(np.stack(imps), axis=0), index=X.index, columns=X.columns)
        med = med.clip(lo, hi, axis=1)
        for c in log_cols:
            med[c] = np.exp(med[c])
        X = X.copy()
        for c in X.columns:
            if c in log_cols:
                X[c] = np.exp(X[c])
            X[c] = X[c].where(X[c].notna(), med[c])
        out.append(X)
    return out


def impute_fold(X, train_ids, test_ids, num_cols_to_impute, predictor_cols, log_cols, outcome, seed):
    """Imputazione di sezione 6:
    - training: MICE con outcome, stimato sul solo training;
    - test: imputatore stimato sul training SENZA outcome, applicato al test.
    X indicizzato per PAZ_ID. Ritorna (train_imputato, test_imputato)."""
    tr, te = X.loc[train_ids].copy(), X.loc[test_ids].copy()
    cols_y = list(dict.fromkeys(num_cols_to_impute + predictor_cols + [outcome]))
    cols_noy = [c for c in cols_y if c != outcome]
    tr_imp, _ = _mice(tr[cols_y].astype(float), None, log_cols, seed)
    _, te_imp = _mice(tr[cols_noy].astype(float), te[cols_noy].astype(float), log_cols, seed + 1000)
    for c in num_cols_to_impute:
        tr[c] = tr_imp[c]
        te[c] = te_imp[c]
    return tr, te


# ------------------------------------------------------------------ GIROC curato
G_TECH = ["EUROSCORE_IMPUTATO", "VALVOLE_IMPUTATE"]
G_DERIVED = ["N_VALVOLE_COINVOLTE", "IE_MULTIVALVOLARE", "SEDE_IE"]


def giroc_cur_base():
    """Curato con LOGISTIC_EUROSCORE riportato a mancante dove imputato (EUROSCORE_IMPUTATO = 1):
    l'imputazione si rifà in-fold."""
    g = load_giroc_cur().set_index("PAZ_ID", drop=False)
    g.loc[g.EUROSCORE_IMPUTATO == 1, "LOGISTIC_EUROSCORE"] = np.nan
    return g


def giroc_cur_predictors(g):
    excl = {"PAZ_ID", "LOGISTIC_EUROSCORE", "DECESSO_EARLY", "ETA_C", *G_TECH}
    num = [c for c in g.columns if c not in excl and pd.api.types.is_numeric_dtype(g[c])]
    return num + ["ETA_C"]


def giroc_cur_fold(train_ids, test_ids, seed):
    g = giroc_cur_base()
    g["ETA_C"] = eta_centro(g.ETA_FASCIA)
    tr, te = impute_fold(g, train_ids, test_ids, ["LOGISTIC_EUROSCORE"], giroc_cur_predictors(g),
                         ["LOGISTIC_EUROSCORE"], "DECESSO_EARLY", seed)
    tr["LOGISTIC_EUROSCORE"] = tr.LOGISTIC_EUROSCORE.round(2)
    te["LOGISTIC_EUROSCORE"] = te.LOGISTIC_EUROSCORE.round(2)
    return tr.drop(columns="ETA_C"), te.drop(columns="ETA_C")


# ------------------------------------------------------------------ GIROC grezzo (solo pulizia tecnica)
GRAW_CONT = ["FE", "LOGISTIC_EUROSCORE", "ADD_EUROSCORE", "distanza_in_gg"]   # decisione PI 4/11/2026


def giroc_raw_clean():
    """Spazi rimossi; stringa vuota = mancante; continue -> numero; tutto il resto categorico
    come stringa (codici distinti restano distinti; mancante = categoria propria, nessuna imputazione)."""
    r = load_giroc_raw_strings()
    r = r.apply(lambda s: s.str.strip())
    r = r.replace("", np.nan)
    r["PAZ_ID"] = r.PAZ_ID.astype(int)
    r = r[~r.PAZ_ID.isin(GRAW_EXCLUDED)].set_index("PAZ_ID", drop=False)
    for c in GRAW_CONT:
        r[c] = pd.to_numeric(r[c], errors="raise")
    r["DECESSO_EARLY"] = r.DECESSO_EARLY.astype(int)
    return r


def giroc_raw_fold(train_ids, test_ids, seed):
    r = giroc_raw_clean()
    X = r.copy()
    X["ETA_C"] = eta_centro(X.ETA_FASCIA)
    # predittori MICE: continue, categoriche 0/1 senza mancanti (come numeri), età; nessuna regola clinica
    bin_complete = [c for c in r.columns if c not in GRAW_CONT + ["PAZ_ID", "DECESSO_EARLY"]
                    and r[c].notna().all() and set(r[c].unique()) <= {"0", "1"}]
    for c in bin_complete:
        X[c] = X[c].astype(float)
    to_imp = [c for c in GRAW_CONT if r[c].isna().any()]
    tr, te = impute_fold(X, train_ids, test_ids, to_imp, GRAW_CONT + bin_complete + ["ETA_C"],
                         ["LOGISTIC_EUROSCORE"], "DECESSO_EARLY", seed)
    for c in bin_complete:          # torna alla rappresentazione originale (stringa)
        tr[c], te[c] = r.loc[tr.index, c], r.loc[te.index, c]
    for c in GRAW_CONT:
        dec = 0 if c != "LOGISTIC_EUROSCORE" else 2
        tr[c], te[c] = tr[c].round(dec), te[c].round(dec)
    return tr.drop(columns="ETA_C"), te.drop(columns="ETA_C")


# ------------------------------------------------------------------ COVID
def covid_fold(train_ids, test_ids):
    c = load_covid().set_index("PAZ_ID", drop=False)
    return c.loc[train_ids].copy(), c.loc[test_ids].copy()


# ------------------------------------------------------------------ metadata SDV
def make_metadata(df, numeric_cols):
    """Metadata esplicito: PAZ_ID id (non appreso), numeriche dichiarate, tutto il resto categorico."""
    from sdv.metadata import Metadata
    cols = {}
    for c in df.columns:
        if c == "PAZ_ID":
            cols[c] = {"sdtype": "id"}
        elif c in numeric_cols:
            cols[c] = {"sdtype": "numerical"}
        else:
            cols[c] = {"sdtype": "categorical"}
    return Metadata.load_from_dict({"tables": {"t": {"primary_key": "PAZ_ID", "columns": cols}}})


COVID_NUM = ["Age", "BMI", LOBI, "CTScore", "Leukocytes", "Neutrophil", "Lymphocyt", "CRP", "CK", "AST", "ALT",
             "HospitalDays", "ICUlength"]
GCUR_NUM = ["FE", "LOGISTIC_EUROSCORE"]


# ------------------------------------------------------------------ R1, R2 (decisione PI 4/11/2026)
SIGLE_LES = {"IAO", "SAO", "SIAO", "IM", "SM", "SIM", "IT", "ST", "IP"}
SIGLE_PROT = {"PAO", "PM", "PT", "PP"}
SIGLE = SIGLE_LES | SIGLE_PROT
# lesioni esprimibili per valvola nel curato (LESIONE_X -> sigla)
LES2SIGLA = {"AORTICA": {"insufficienza": "IAO", "stenosi": "SAO", "stenoinsufficienza": "SIAO"},
             "MITRALICA": {"insufficienza": "IM", "stenosi": "SM", "stenoinsufficienza": "SIM"},
             "TRICUSPIDALE": {"insufficienza": "IT", "stenosi": "ST"},
             "POLMONARE": {"insufficienza": "IP"}}


def _tokens(x):
    return [] if pd.isna(x) else [t.strip() for t in str(x).split("+")]


def raw_extra_rules(d):
    pat = d.PATOLOGIADERIVATADALLENDOCARDITE.map(_tokens)
    prot = pat.map(lambda t: any(x in SIGLE_PROT for x in t))
    r1 = prot & (d.REDOSI_NO.astype(str) == "0")
    r2 = pat.map(lambda t: len(t) == 0 or any(x not in SIGLE for x in t))
    return {"R1": r1, "R2": r2}


def cur_extra_rules(d):
    anyprot = (d[[f"PROTESI_{v}_TESTUALE" for v in VALV]] == 1).any(axis=1)
    r1 = anyprot & (d.REDOSI_NO == 0)
    bad = pd.Series(False, index=d.index)
    none_inv = pd.Series(True, index=d.index)
    for v in VALV:
        ie, les, pr = d[f"IE_{v}"], d[f"LESIONE_{v}"], d[f"PROTESI_{v}_TESTUALE"]
        empty = (ie == 0) & (les == "nessuna") & (pr == 0)
        protonly = (ie == 1) & (les == "non specificata") & (pr == 1)
        lesion = (ie == 1) & les.isin(list(LES2SIGLA[v])) & pr.isin([0, 1])   # lesione (+ eventuale protesi)
        bad |= ~(empty | protonly | lesion)
        none_inv &= empty
    return {"R1": r1, "R2": bad | none_inv}


def raw_rules(d, allowed_eta):
    """Regole calcolabili sul grezzo: A (parte valutabile), G10-G13, R1, R2. G1-G9: non valutabili."""
    s = lambda c: d[c].astype(str)
    a = pd.Series(False, index=d.index)
    bincols = [c for c in d.columns if c not in GRAW_CONT + ["PAZ_ID", "ETA_FASCIA", "SEDE_ENDOCARDITE",
               "PATOLOGIADERIVATADALLENDOCARDITE", "PREGRESSAPROTESI", "NEOPLASIA", "NUMERODIREDO", "ACCESSO"]]
    for c in bincols:
        a |= ~(d[c].isna() | s(c).isin(["0", "1"]))
    a |= ~(d.FE.notna() & np.isclose(d.FE, d.FE.round()) & d.FE.between(10, 80))
    a |= ~(d.LOGISTIC_EUROSCORE.isna() | d.LOGISTIC_EUROSCORE.between(0.7, 79))   # mancante: non è violazione di dominio
    a |= ~s("NUMERODIREDO").isin(["0", "1", "2", "3"])
    a |= ~s("ACCESSO").isin(["0", "1", "2"])
    a |= ~d.ETA_FASCIA.isin(allowed_eta)
    r = {"A": a}
    r["G10"] = (s("ND") == "1") & pd.concat([s(c) == "1" for c in PATOGENI], axis=1).any(axis=1)
    r["G11"] = (s("REDOSI_NO") == "0") != (s("NUMERODIREDO") == "0")
    r["G12"] = (s("DIALISI") == "1") & (s("irc") != "1")
    r["G13"] = (s("IMAlt48H") == "1") & (s("IMAlt90GG") == "1")
    r.update(raw_extra_rules(d))
    return r


def derive_valves(d):
    """G-TIMA: colonne derivate ricavate in modo deterministico dalle IE_* generate (G1, G3, G4)."""
    d = d.copy()
    ie = [f"IE_{v}" for v in VALV]
    d["N_VALVOLE_COINVOLTE"] = d[ie].astype(int).sum(axis=1)
    d["IE_MULTIVALVOLARE"] = (d.N_VALVOLE_COINVOLTE >= 2).astype(int)
    d["SEDE_IE"] = d[ie].apply(lambda row: "+".join(VALV[k[3:]] for k in ie if row[k] == 1), axis=1)
    return d
