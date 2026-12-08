"""FASE 5: riepilogo (sola lettura dei risultati della fase 5 e dei sintetici della fase 4).
- 8.2 violazioni per regola e per braccio: % di righe, IC 95% di Wilson sulle righe aggregate di tutti i sintetici
  del gruppo; classi (dominio, strutturali, cliniche) ricalcolate riga per riga dai sintetici;
- 8.3 SDV quality (complessivo, column shapes, column pair trends; per variabile), distinguibilità (AUC, pMSE),
  coefficienti logistici reale vs sintetico.
Gruppi: generatore x braccio x tipo (primario / sensibilità seed) x dimensione.
Output: 03_metriche_fedelta/riepilogo_fase5/*.csv
Uso: TIMA_THREADS=2 python fase5_report.py"""
import json

from tima_prep import *   # limiti di thread per primi
from tima_common import VIOL_STRUTTURALI, VIOL_CLINICHE_GIROC, VIOL_CLINICHE_COVID

M5 = ROOT / "03_metriche_fedelta"
G4 = ROOT / "02_generazione"
OUT = M5 / "riepilogo_fase5"
OUT.mkdir(exist_ok=True)
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}
KEYS = ["gen", "braccio", "tipo", "dim"]
# insieme comune di colonne per coorte (stesso denominatore di coppie per tutti i bracci della coorte)
_cols = {a: set(pd.read_pickle(G4 / "dati_fold" / f"{c}_r1f1" / f"train_{a}.pkl").columns) - {"PAZ_ID"} for a, c in COORTE.items()}
COMMON = {c: set.intersection(*[_cols[a] for a in COORTE if COORTE[a] == c]) for c in ("covid", "giroc")}


def wilson(k, n, z=1.959964):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * max(0, c - h), 100 * min(1, c + h)


def classes(arm):
    if COORTE[arm] == "covid":
        return {"dominio": ["A"], "strutturali": [], "cliniche": VIOL_CLINICHE_COVID}
    if arm == "G-raw":
        return {"dominio": ["A"], "strutturali": [], "cliniche": ["G10", "G11", "G12", "G13", "R1"]}
    return {"dominio": ["A"], "strutturali": VIOL_STRUTTURALI, "cliniche": VIOL_CLINICHE_GIROC}


def rules_of(arm, d, train):
    if COORTE[arm] == "covid":
        return covid_rules(d)
    if arm == "G-raw":
        return raw_rules(d, set(train.ETA_FASCIA))
    r = giroc_rules(d, giroc_allowed_cats(train))
    r.update(cur_extra_rules(d))
    return r


# ------------------------------------------------------------------ lettura
recs, shapes, trends, coefs = [], [], [], []
for p in sorted(M5.glob("[CGT]*/*/r*f*_s*_*x/done.json")):
    j = json.load(open(p))
    j["tipo"] = "primario" if j["seed"] == SEED else "sensibilità seed"
    d = p.parent
    # classi di violazione riga per riga (dal sintetico della fase 4)
    real = pd.read_pickle(G4 / "dati_fold" / f"{j['coorte']}_r{j['r']}f{j['f']}" / f"train_{j['braccio']}.pkl")
    syn = pd.read_pickle(G4 / j["gen"] / j["braccio"] / f"r{j['r']}f{j['f']}_s{j['seed']}" / f"syn_{j['dim']}.pkl").reset_index(drop=True)
    rr = rules_of(j["braccio"], syn, real)
    assert {k: int(v.sum()) for k, v in rr.items()} == j["violazioni_n"], d
    for cl, ks in classes(j["braccio"]).items():
        j[f"cl_{cl}_n"] = int(pd.concat([rr[k] for k in ks], axis=1).any(axis=1).sum()) if ks else np.nan
    allk = sum(classes(j["braccio"]).values(), [])
    j["cl_almeno_una_n"] = int(pd.concat([rr[k] for k in allk], axis=1).any(axis=1).sum())
    for k, v in j.pop("violazioni_n").items():
        j[f"v_{k}"] = v
    j.pop("t_s")
    recs.append(j)
    key = {k: j[k] for k in KEYS}
    s = pd.read_csv(d / "column_shapes.csv"); s = s.assign(**key); shapes.append(s)
    t = pd.read_csv(d / "column_pair_trends.csv")
    j["pt_sdv_valutate"] = int(t["Meets Threshold?"].astype("boolean").fillna(False).sum())
    j["pt_sdv_coppie"] = len(t)
    ta = pd.read_csv(d / "column_pair_trends_tutte.csv")
    assert len(ta) == len(t) and abs(ta.Score.mean() - j["pt_tutte"]) < 1e-9, d
    com = COMMON[j["coorte"]]
    tc = ta[ta["Column 1"].isin(com) & ta["Column 2"].isin(com)]
    j["pt_comune"] = tc.Score.mean()
    j["pt_comune_valutate"] = int(tc.Score.notna().sum())
    j["pt_comune_coppie"] = len(tc)
    trends.append(ta.assign(**key))
    if j["dim"] == "5x":
        c = pd.read_csv(d / "coef_logit.csv").assign(**key, r=j["r"], f=j["f"], seed=j["seed"]); coefs.append(c)

R = pd.DataFrame(recs)
R.to_csv(OUT / "fase5_per_sintetico.csv", index=False)
print("sintetici:", len(R)); print({c: len(v) for c, v in COMMON.items()}, "colonne comuni")

# ------------------------------------------------------------------ 8.2 violazioni
vrows = []
for g, x in R.groupby(KEYS):
    n = x.n_sint.sum()
    cols = [c for c in x.columns if (c.startswith("v_") or (c.startswith("cl_") and c.endswith("_n"))) and x[c].notna().all()]
    for c in cols:
        k = x[c].sum()
        lo, hi = wilson(k, n)
        per = 100 * x[c] / x.n_sint
        regola = c[2:] if c.startswith("v_") else c[3:-2]
        vrows.append(dict(zip(KEYS, g), regola=regola, sintetici=len(x), righe=int(n), violazioni=int(k),
                          pct=100 * k / n, wilson_lo=lo, wilson_hi=hi,
                          pct_media_sintetici=per.mean(), pct_min=per.min(), pct_max=per.max()))
V = pd.DataFrame(vrows)
V.to_csv(OUT / "t1_violazioni.csv", index=False)

# ------------------------------------------------------------------ 8.3 sintesi per gruppo
def agg(x, c):
    v = x[c].dropna()
    return dict(**{f"{c}_media": v.mean(), f"{c}_ds": v.std(), f"{c}_min": v.min(), f"{c}_max": v.max()}) if len(v) else {}


frows = []
for g, x in R.groupby(KEYS):
    rec = dict(zip(KEYS, g), sintetici=len(x))
    rec["pt_sdv_valutate_mediana"] = x.pt_sdv_valutate.median()
    rec["pt_sdv_valutate_min"] = x.pt_sdv_valutate.min()
    rec["pt_sdv_valutate_max"] = x.pt_sdv_valutate.max()
    rec["pt_sdv_coppie"] = x.pt_sdv_coppie.iloc[0]
    rec["pt_tutte_coppie"] = x.pt_tutte_coppie.iloc[0]
    rec["pt_tutte_valutate_min"] = x.pt_tutte_valutate.min()
    rec["pt_comune_coppie"] = x.pt_comune_coppie.iloc[0]
    rec["pt_comune_valutate_min"] = x.pt_comune_valutate.min()
    for c in ["quality", "column_shapes", "column_pair_trends", "pt_tutte", "pt_comune", "dist_auc", "pmse"]:
        rec.update(agg(x, c))
    est = x[x.logit_stimabile == True]  # noqa: E712
    rec["logit_stimabili"] = len(est)
    rec["logit_eventi_sint_mediana"] = x.logit_eventi_sint.median()
    for c in ["logit_concordanza_segno", "logit_spearman", "logit_mediana_absdiff"]:
        rec.update(agg(est, c))
    rec["logit_termini"] = x.logit_n_termini.median()
    rec["logit_absgt10_reale_mediana"] = x.logit_termini_absgt10_reale.median()
    rec["logit_absgt10_sint_mediana"] = est.logit_termini_absgt10_sint.median() if len(est) else np.nan
    frows.append(rec)
F = pd.DataFrame(frows)
F.to_csv(OUT / "t2_fedelta.csv", index=False)

# per variabile: column shapes e media dei pair trends delle coppie che contengono la variabile
S = pd.concat(shapes)
S.groupby(KEYS + ["Column", "Metric"]).Score.agg(["mean", "std", "min", "max", "count"]).reset_index() \
    .to_csv(OUT / "t3_column_shapes_per_variabile.csv", index=False)
T = pd.concat(trends)
T.to_csv(OUT / "column_pair_trends_tutte_le_coppie.csv.gz", index=False, compression="gzip")
TT = pd.concat([T.rename(columns={"Column 1": "Variabile"}), T.rename(columns={"Column 2": "Variabile"})])
TT.groupby(KEYS + ["Variabile"]).Score.agg(["mean", "count"]).reset_index() \
    .to_csv(OUT / "t4_pair_trends_per_variabile.csv", index=False)

# coefficienti logistici (5x): per termine, mediana fra gli split
C = pd.concat(coefs)
C.groupby(KEYS + ["termine"]).agg(beta_reale_mediana=("beta_reale", "median"), beta_sint_mediana=("beta_sint", "median"),
                                  split=("beta_reale", "size")).reset_index().to_csv(OUT / "t5_coef_logit_5x.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 500)
print(F[F.dim == "5x"].round(3).to_string(index=False))
