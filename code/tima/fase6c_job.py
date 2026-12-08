"""FASE 6c (ADDENDUM_FASE_6C.md, SHA256 64f5655c...; armonizzazione: decisioni PI del 15/11/2026 in DEVIAZIONI.md).
Un singolo lavoro:
  python fase6c_job.py prep                 armonizzazione, esclusioni, MICE (FE, LOGISTIC_EUROSCORE) adattato sullo sviluppo
  python fase6c_job.py gen  M0 SEED         CTGAN sulle 49 colonne di base (come G-base-TIMA); derivate dopo il campionamento;
                                            campione 10x; M0 = prime 5n; M0-filt = prime righe accettate (A, G1-G14) fino a 5n
  python fase6c_job.py gen  M1 SEED         CTGAN con i constraint TIMA come G-TIMA (fase 4): colonne del curato senza le 3
                                            derivate di valvola, derivate dopo il campionamento, rifiuto su A e G1-G14 fino a 10n
  python fase6c_job.py TRTR -  0            LR, XGB, RF addestrati sullo sviluppo reale, test sui centri di test
  python fase6c_job.py TSTR ARM SEED        ARM in {M0, M0-filt, M1}: addestramento sul sintetico 5x, test sui centri di test
Epoche 2000, batch 240 (addendum 4). Un lavoro è completo solo se esiste done.json (atomico). TIMA_TEST=1: 20 epoche,
output in _test. Nessuna metrica viene stampata."""
import json
import random
import sys
import time
import warnings

from fase4_job import *          # tima_prep, thread, torch, CTGANSynthesizer, make_metadata, atomic_*, MAX_DRAWS
import joblib
import fase6_job as F6
from fase6c_armonizza import armonizza, VK
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GridSearchCV, StratifiedKFold

TEST = os.environ.get("TIMA_TEST") == "1"
S6CS = os.environ.get("TIMA_6CS") == "1"          # ADDENDUM_FASE_6CS.md: EuroSCORE di TV e Molinette < 1 x100, output separati
FASE = "fase6cs" if S6CS else "fase6c"
CENTRI_FRAZIONE = ["TV", "Molinette - Torino"]
EPOCHS = 20 if TEST else 2000
SEED6C = 20261113
SEEDS = [20261113, 20261114, 20261115, 20261116, 20261117]
DATI = ROOT / "02_generazione" / ("_test" if TEST else "") / FASE / "dati"
GEN = ROOT / "02_generazione" / ("_test" if TEST else "") / FASE / "CTGAN"
OUT = ROOT / "04_predizione" / ("_test" if TEST else "") / FASE
DER_BASE = [f"IE_{v}" for v in VK] + [f"PROTESI_{v}_TESTUALE" for v in VK] + G_DERIVED + ["PREGRESSAPROTESI_DER"]
ENF = ["A"] + [f"G{i}" for i in range(1, 15)]
MULT = 5
NUM = ["FE", "LOGISTIC_EUROSCORE"]


def gdir(arm, seed):
    return GEN / arm / f"s{seed}"


def odir(regime, arm, seed):
    return OUT / regime / arm / (f"s{seed}_{MULT}x" if regime == "TSTR" else "reale")


def rules6c(d, dev):
    """Regole della fase 4 (giroc_rules, A e G1-G14) con un solo adattamento obbligato dalle decisioni del PI:
    ACCESSO ha le categorie "non riportato" e "PERCUTANEO", quindi il suo dominio in A sono le categorie osservate nello
    sviluppo reale (come per le altre categoriche), non {0, 1, 2}."""
    d2 = d.copy()
    d2["ACCESSO"] = np.where(d.ACCESSO.astype(str).isin(set(dev.ACCESSO.astype(str))), 0, -1)
    return giroc_rules(d2, giroc_allowed_cats(dev))


def viol(d, dev):
    rr = rules6c(d, dev)
    return pd.concat([rr[k].rename(k) for k in ENF], axis=1).fillna(False).astype(bool)


def derive_base(d):
    d = d.copy()
    for v in VK:
        d[f"IE_{v}"] = (d[f"LESIONE_{v}"] != "nessuna").astype(int)
        d[f"PROTESI_{v}_TESTUALE"] = (d[f"LESIONE_{v}"] == "non specificata").astype(int)
    d["PREGRESSAPROTESI_DER"] = (d.TIPO_PREGRESSAPROTESI_DER != "nessuna").astype(int)
    return derive_valves(d)


# ------------------------------------------------------------------ prep
def run_prep():
    if (DATI / "done.json").exists():
        return
    DATI.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    h, escl, conv, info = armonizza()
    h = h.set_index("PAZ_ID", drop=False)
    if S6CS:                                                   # addendum 6c-S, sezione 3
        sp = pd.read_csv(ROOT / "02_generazione" / "fase6c" / "preparazione" / "split_pazienti.csv").set_index("PAZ_ID")
        cen = sp.loc[h.index, "CENTRO"].astype(str).str.strip()
        resc = cen.isin(CENTRI_FRAZIONE).values & (h.LOGISTIC_EUROSCORE < 1).values
        h.loc[resc, "LOGISTIC_EUROSCORE"] = h.loc[resc, "LOGISTIC_EUROSCORE"] * 100
        info["riscalati_x100"] = {c: int((resc & (cen == c).values).sum()) for c in CENTRI_FRAZIONE}
    dev_ids, te_ids = h.index[h.GRUPPO == "sviluppo"], h.index[h.GRUPPO == "test"]
    X = h.drop(columns="GRUPPO").copy()
    X["ETA_C"] = eta_centro(X.ETA_FASCIA)
    excl = {"PAZ_ID", "LOGISTIC_EUROSCORE", "DECESSO_EARLY", "ETA_C", "FE"}
    preds = [c for c in X.columns if c not in excl and pd.api.types.is_numeric_dtype(X[c])] + ["ETA_C"]
    to_imp = [c for c in NUM if X[c].isna().any()]
    dev, te = impute_fold(X, dev_ids, te_ids, to_imp, preds, ["LOGISTIC_EUROSCORE"], "DECESSO_EARLY", SEED6C)
    dev["FE"], te["FE"] = dev.FE.round(0), te.FE.round(0)
    dev["LOGISTIC_EUROSCORE"], te["LOGISTIC_EUROSCORE"] = dev.LOGISTIC_EUROSCORE.round(2), te.LOGISTIC_EUROSCORE.round(2)
    dev, te = dev.drop(columns="ETA_C"), te.drop(columns="ETA_C")
    assert dev[NUM].notna().all().all() and te[NUM].notna().all().all()
    assert not set(dev.PAZ_ID) & set(te.PAZ_ID)
    vd, vt = viol(dev, dev), viol(te, dev)
    atomic_pickle(dev, DATI / "sviluppo.pkl")
    atomic_pickle(te, DATI / "test.pkl")
    escl.to_csv(DATI / "esclusi.csv", index=False)
    conv.to_csv(DATI / "tabella_conversione_finale.csv", index=False)
    atomic_json(dict(
        coorte_prima_delle_esclusioni=int(len(h) + len(escl)), esclusi=int(len(escl)),
        esclusi_per_motivo={k: {g: int(n) for g, n in v.items()} for k, v in
                            escl.groupby(["motivo", "GRUPPO"]).size().unstack(fill_value=0).to_dict("index").items()},
        sviluppo=dict(pazienti=len(dev), eventi=int(dev.DECESSO_EARLY.sum())),
        test=dict(pazienti=len(te), eventi=int(te.DECESSO_EARLY.sum())),
        colonne=list(dev.columns), colonne_imputate=to_imp, predittori_mice=preds, seed_imputazione=SEED6C, **info,
        violazioni_reali_sviluppo={k: int(vd[k].sum()) for k in ENF}, violazioni_reali_test={k: int(vt[k].sum()) for k in ENF},
        t_s=round(time.time() - t0, 1)), DATI / "done.json")


# ------------------------------------------------------------------ generazione
def run_gen(arm, seed):
    od = gdir(arm, seed)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    dev = pd.read_pickle(DATI / "sviluppo.pkl").reset_index(drop=True)
    n, cols = len(dev), list(dev.columns)
    fit_df = dev.drop(columns=DER_BASE if arm == "M0" else G_DERIVED)
    md = make_metadata(fit_df, NUM)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    syn = CTGANSynthesizer(md, epochs=EPOCHS, batch_size=240, enable_gpu=True, verbose=False)
    t0 = time.time()
    syn.fit({"t": fit_df})
    t_fit = time.time() - t0
    t0 = time.time()
    base = dict(gen="CTGAN", seed=seed, n_sviluppo=n, epoche=EPOCHS, batch_size=240, colonne_apprese=fit_df.shape[1] - 1,
                t_fit_s=round(t_fit, 1), prev_reale_sviluppo=100 * dev.DECESSO_EARLY.mean(),
                threads=int(os.environ["OMP_NUM_THREADS"]), gpu=torch.cuda.get_device_name(0))
    if arm == "M0":
        s10 = derive_base(syn.sample(10 * n)["t"])[cols].reset_index(drop=True)
        s10["PAZ_ID"] = np.arange(1, len(s10) + 1)
        V = viol(s10, dev)
        bad = V.any(axis=1).values
        filt = s10[~bad].head(MULT * n).reset_index(drop=True)
        filt["PAZ_ID"] = np.arange(1, len(filt) + 1)
        assert not viol(filt, dev).values.any()
        V5, y = V.iloc[:MULT * n], s10.DECESSO_EARLY.astype(int)
        st = dict(righe_10x=len(s10), accettate_10x=int((~bad).sum()), righe_5x_filtrato=len(filt),
                  sotto_5x=bool(len(filt) < MULT * n), decessi_10x=int(y.sum()),
                  decessi_5x_nonfiltrato=int(y.iloc[:MULT * n].sum()), decessi_5x_filtrato=int(filt.DECESSO_EARLY.sum()),
                  violazioni_10x={k: int(V[k].sum()) for k in V.columns}, violazioni_10x_qualsiasi=int(bad.sum()),
                  violazioni_5x_nonfiltrato={k: int(V5[k].sum()) for k in V5.columns},
                  violazioni_5x_nonfiltrato_qualsiasi=int(V5.any(axis=1).sum()),
                  violazioni_5x_nonfiltrato_senza_A=int(V5.drop(columns="A").any(axis=1).sum()), t_campione_s=round(time.time() - t0, 1))
        atomic_pickle(s10, od / "syn_10x_nonfiltrato.pkl")
        atomic_pickle(s10.head(MULT * n), od / f"syn_{MULT}x.pkl")
        fd = gdir("M0-filt", seed)
        fd.mkdir(parents=True, exist_ok=True)
        atomic_pickle(s10, fd / "syn_10x_nonfiltrato.pkl")
        atomic_pickle(filt, fd / f"syn_{MULT}x.pkl")
        atomic_json(dict(base, braccio="M0-filt", origine=str(od.relative_to(ROOT)), **st), fd / "done.json")
        syn.save(str(od / "model.pkl"))
        atomic_json(dict(base, braccio="M0", filtrato_in=str(fd.relative_to(ROOT)), **st), od / "done.json")
    else:                                                      # M1: metodo di G-TIMA (fase4_job.run_gen)
        target, draws, acc, kept, allb, per = 10 * n, 0, 0, [], [], {}
        while acc < target:
            b = derive_valves(syn.sample(max(2 * target, 5000))["t"])[cols].reset_index(drop=True)
            allb.append(b)
            V = viol(b, dev)
            draws += len(b)
            for k in V.columns:
                per[k] = per.get(k, 0) + int(V[k].sum())
            b = b[~V.any(axis=1).values]
            kept.append(b)
            acc += len(b)
            if draws >= MAX_DRAWS:
                raise RuntimeError(f"rifiuto: solo {acc}/{target} righe accettate in {draws} estrazioni")
        s10 = pd.concat(kept).head(target).reset_index(drop=True)
        s10["PAZ_ID"] = np.arange(1, len(s10) + 1)
        assert not viol(s10, dev).values.any()
        raw = pd.concat(allb, ignore_index=True)
        raw["PAZ_ID"] = np.arange(1, len(raw) + 1)
        atomic_pickle(raw, od / "estrazioni_nonfiltrate.pkl")
        atomic_pickle(s10, od / "syn_10x.pkl")
        atomic_pickle(s10.head(MULT * n), od / f"syn_{MULT}x.pkl")
        syn.save(str(od / "model.pkl"))
        atomic_json(dict(base, braccio="M1", estrazioni=draws, accettati=acc, tasso_rifiuto_pct=100 * (1 - acc / draws),
                         violazioni_estrazioni={k: v for k, v in per.items()},
                         decessi_estrazioni=int(raw.DECESSO_EARLY.astype(int).sum()),
                         decessi_10x=int(s10.DECESSO_EARLY.astype(int).sum()),
                         decessi_5x=int(s10.head(MULT * n).DECESSO_EARLY.astype(int).sum()),
                         t_campione_s=round(time.time() - t0, 1)), od / "done.json")


# ------------------------------------------------------------------ predizione (come fase6_job.run)
def roles(real):
    preds = [c for c in real.columns if c not in {"PAZ_ID", "DECESSO_EARLY"}]
    cont = [c for c in preds if c in NUM]
    binr = [c for c in preds if c not in cont and pd.api.types.is_numeric_dtype(real[c])
            and real[c].notna().all() and set(pd.unique(real[c])) <= {0, 1}]
    return cont, binr, [c for c in preds if c not in cont and c not in binr]


def run_pred(regime, arm, seed):
    od = odir(regime, arm, seed)
    if (od / "done.json").exists():
        return
    od.mkdir(parents=True, exist_ok=True)
    dev = pd.read_pickle(DATI / "sviluppo.pkl").reset_index(drop=True)
    te = pd.read_pickle(DATI / "test.pkl").reset_index(drop=True)
    res = dict(regime=regime, braccio=arm, seed=seed if regime == "TSTR" else None, n_test=len(te),
               eventi_test=int(te.DECESSO_EARLY.sum()), threads=F6.T)
    if regime == "TRTR":
        train = dev
    else:
        syn = pd.read_pickle(gdir(arm, seed) / f"syn_{MULT}x.pkl").reset_index(drop=True)
        assert list(syn.columns) == list(dev.columns)
        ev = int(pd.to_numeric(syn.DECESSO_EARLY).sum())
        res["eventi_sint"] = ev
        if ev < F6.MIN_EVENTI_TSTR:
            res.update(stimabile=False, motivo=f"sintetico con {ev} decessi (< {F6.MIN_EVENTI_TSTR})")
            F6.atomic_json(res, od / "done.json")
            return
        train = syn
    res.update(stimabile=True, n_train=len(train), eventi_train=int(pd.to_numeric(train.DECESSO_EARLY).sum()))
    cont, binr, cat = roles(dev)
    Xtr, ytr = F6.prep(train, cont, binr, cat), pd.to_numeric(train.DECESSO_EARLY).astype(int).values
    Xte, yte = F6.prep(te, cont, binr, cat), te.DECESSO_EARLY.astype(int).values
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
        p = gs.predict_proba(Xte)[:, 1]
        mres = dict(modello=model, best_params={k[3:]: v for k, v in gs.best_params_.items()}, cv_auc=float(gs.best_score_),
                    avvisi_convergenza=sum(issubclass(x.category, ConvergenceWarning) for x in w),
                    t_s=round(time.time() - t0, 1), predittori=len(cont + binr + cat), **F6.test_metrics(yte, p))
        if model == "LR":
            best = gs.best_estimator_
            names = best.named_steps["pre"].get_feature_names_out()
            sd = best.named_steps["pre"].transform(Xtr).std(axis=0)
            beta = best.named_steps["m"].coef_[0]
            F6.atomic_csv(pd.DataFrame({"termine": names, "beta": beta, "sd_train": sd, "beta_std": beta * sd}),
                          od / "coef_LR.csv")
        if model in ("LR", "XGB"):
            joblib.dump(gs.best_estimator_, od / f"model_{model}.joblib")
        F6.atomic_csv(pd.DataFrame({"PAZ_ID": te.PAZ_ID.values, "y": yte, "p": p}), od / f"pred_{model}.csv")
        F6.atomic_json(mres, mj)
    res["modelli"] = {mo: json.load(open(od / f"model_{mo}.json")) for mo in F6.MODELS}
    F6.atomic_json(res, od / "done.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        run_prep()
    elif a[0] == "gen":
        run_gen(a[1], int(a[2]))
    else:
        run_pred(a[0], a[1], int(a[2]))
