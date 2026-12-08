"""FASE 4: riepilogo finale (sola lettura dei risultati della fase 4).
- addestramenti completati per generatore, braccio, seed;
- tasso di rifiuto complessivo e per regola nei bracci con constraint (G1, G-TIMA);
- ricontrollo indipendente delle violazioni sui sintetici salvati (syn_1x/5x/10x.pkl), non solo sui done.json:
  bracci con constraint -> attese 0 violazioni sulle regole imposte;
  bracci senza constraint (G0, G-raw, G-cur) -> violazioni per regola e per classe (dominio, strutturali, cliniche).
Output: 02_generazione/riepilogo_fase4/*.csv
Uso: TIMA_THREADS=2 python fase4_report.py"""
import json

from tima_prep import *   # limiti di thread per primi
from tima_common import VIOL_STRUTTURALI, VIOL_CLINICHE_GIROC, VIOL_CLINICHE_COVID

GEN_ROOT = ROOT / "02_generazione"
OUT = GEN_ROOT / "riepilogo_fase4"
OUT.mkdir(exist_ok=True)
ARMS = {"covid": ["G0", "G1"], "giroc": ["G-raw", "G-cur", "G-TIMA"]}
COORTE = {a: c for c, l in ARMS.items() for a in l}
ENFORCED = {"G1": ["A"] + [f"B{i}" for i in range(1, 9)],
            "G-TIMA": ["A"] + [f"G{i}" for i in range(1, 15)]}


def rules_of(arm, d, train):
    if COORTE[arm] == "covid":
        return covid_rules(d)
    if arm == "G-raw":
        return raw_rules(d, set(train.ETA_FASCIA))
    r = giroc_rules(d, giroc_allowed_cats(train))
    r.update(cur_extra_rules(d))
    return r


def classes(arm):
    if COORTE[arm] == "covid":
        return {"dominio": ["A"], "strutturali": [], "cliniche": VIOL_CLINICHE_COVID}
    if arm == "G-raw":   # G1-G9 non valutabili nel grezzo; R1 equivale a G7+G8 (DEVIAZIONI 4/11)
        return {"dominio": ["A"], "strutturali": [], "cliniche": ["G10", "G11", "G12", "G13", "R1"]}
    return {"dominio": ["A"], "strutturali": VIOL_STRUTTURALI, "cliniche": VIOL_CLINICHE_GIROC}


runs, rows = [], []
for gen in ["CTGAN", "TVAE", "GC"]:
    for arm in COORTE:
        for d in sorted((GEN_ROOT / gen / arm).glob("r*f*_s*")):
            j = json.load(open(d / "done.json"))
            tipo = "primario" if j["seed"] == SEED else "sensibilità seed"
            runs.append(dict(gen=gen, braccio=arm, tipo=tipo, r=j["r"], f=j["f"], seed=j["seed"],
                             t_fit_min=j["t_fit_s"] / 60, rifiuto_pct=j["tasso_rifiuto_pct"],
                             **{f"rif_{k}": v for k, v in (j["rifiuto_per_regola_pct"] or {}).items()}))
            train = pd.read_pickle(GEN_ROOT / "dati_fold" / f"{COORTE[arm]}_r{j['r']}f{j['f']}" / f"train_{arm}.pkl")
            s10 = pd.read_pickle(d / "syn_10x.pkl")
            assert len(s10) == 10 * len(train), d
            for m in [1, 5, 10]:
                s = pd.read_pickle(d / f"syn_{m}x.pkl")
                assert len(s) == m * len(train) and s.equals(s10.head(m * len(train))), d
                rr = rules_of(arm, s.reset_index(drop=True), train)
                rec = dict(gen=gen, braccio=arm, tipo=tipo, r=j["r"], f=j["f"], seed=j["seed"], dim=f"{m}x", n=len(s))
                rec.update({k: 100 * v.mean() for k, v in rr.items()})
                for cl, ks in classes(arm).items():
                    rec[f"cl_{cl}"] = 100 * pd.concat([rr[k] for k in ks], axis=1).any(axis=1).mean() if ks else np.nan
                rec["cl_qualsiasi_sez4"] = 100 * pd.concat([rr[k] for k in rr if not k.startswith("R")], axis=1).any(axis=1).mean()
                if arm in ENFORCED:
                    rec["violazioni_imposte_n"] = int(pd.concat([rr[k] for k in ENFORCED[arm]], axis=1).any(axis=1).sum())
                rows.append(rec)

R = pd.DataFrame(runs)
V = pd.DataFrame(rows)
R.to_csv(OUT / "addestramenti.csv", index=False)
V.to_csv(OUT / "violazioni_per_sintetico.csv", index=False)

# 1. addestramenti
t1 = R.groupby(["gen", "braccio", "tipo"]).agg(n=("r", "size"), split=("r", lambda x: len(set(zip(x, R.loc[x.index, "f"])))),
                                               t_fit_min_mediana=("t_fit_min", "median")).reset_index()
t1.to_csv(OUT / "t1_addestramenti.csv", index=False)

# 2. rifiuto (bracci con constraint)
C = R[R.braccio.isin(ENFORCED)]
rif = []
for (g, a, t), x in C.groupby(["gen", "braccio", "tipo"]):
    rec = dict(gen=g, braccio=a, tipo=t, n=len(x), rifiuto_media=x.rifiuto_pct.mean(),
               rifiuto_min=x.rifiuto_pct.min(), rifiuto_max=x.rifiuto_pct.max())
    rec.update({k: x[f"rif_{k}"].mean() for k in ENFORCED[a]})
    rif.append(rec)
pd.DataFrame(rif).to_csv(OUT / "t2_rifiuto.csv", index=False)

# 3. verifica 0 violazioni (bracci con constraint)
VC = V[V.braccio.isin(ENFORCED)]
t3 = VC.groupby(["gen", "braccio", "tipo", "dim"]).agg(sintetici=("n", "size"), righe=("n", "sum"),
                                                       righe_con_violazioni=("violazioni_imposte_n", "sum"),
                                                       R1_media=("R1", "mean"), R2_media=("R2", "mean")).reset_index()
t3.to_csv(OUT / "t3_verifica_constraint.csv", index=False)

# 4. violazioni nei bracci senza constraint (% di righe; media sui sintetici, min-max)
VU = V[~V.braccio.isin(ENFORCED)]
rulecols = [c for c in V.columns if c in [f"B{i}" for i in range(1, 9)] + [f"G{i}" for i in range(1, 15)] + ["A", "R1", "R2"]]
clcols = ["cl_dominio", "cl_strutturali", "cl_cliniche", "cl_qualsiasi_sez4"]
t4 = []
for (g, a, t, dm), x in VU.groupby(["gen", "braccio", "tipo", "dim"]):
    rec = dict(gen=g, braccio=a, tipo=t, dim=dm, sintetici=len(x))
    for c in clcols + rulecols:
        if c in x and x[c].notna().any():
            rec[c] = x[c].mean(); rec[c + "_min"] = x[c].min(); rec[c + "_max"] = x[c].max()
    t4.append(rec)
pd.DataFrame(t4).to_csv(OUT / "t4_violazioni_senza_constraint.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
print(t1.round(1).to_string(index=False))
print(pd.DataFrame(rif).round(2).to_string(index=False))
print(t3.round(2).to_string(index=False))
print(pd.DataFrame(t4).round(2).to_string(index=False))
