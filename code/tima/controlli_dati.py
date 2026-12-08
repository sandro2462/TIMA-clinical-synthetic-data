"""CONTROLLI SUI DATI (17/11/2026). Solo conteggi di regole e di codifiche: nessuna analisi dell'esito, nessuna AUC.
  1. violazioni per classe: M0 5x (5 seed), reali di sviluppo multicentrici, G-cur CTGAN 5x (SANDON, 50 split),
     G0 CTGAN 5x (COVID, 50 split); scomposizione del dominio (regola A) per singolo limite
  2. IMAlt48H nel SANDON (curato, grezzo) e codifica di IMAlt48H in SALSANO.xlsx per centro
L'esito compare solo come colonna binaria nel controllo di dominio già previsto dalla regola A (valori in {0, 1}).
Output: logs/controlli_dati/*.csv"""
import numpy as np
import pandas as pd

from tima_common import *
from tima_common import _isint, _num, _between

OUT = ROOT / "logs" / "controlli_dati"
OUT.mkdir(parents=True, exist_ok=True)
G = ROOT / "02_generazione"
SEEDS6C = [20261113, 20261114, 20261115, 20261116, 20261117]
SPLITS = [(r, f) for r in range(1, 11) for f in range(1, 6)]
# classi chieste dal PI il 17/11 (G14 fra le strutturali) e classi registrate in DEVIAZIONI.md il 4/11 (G14 fra le cliniche)
STR_PI = ["G1", "G2", "G3", "G4", "G5", "G9", "G14"]
CLI_PI = ["G6", "G7", "G8", "G10", "G11", "G12", "G13"]
STR_REG, CLI_REG = VIOL_STRUTTURALI, VIOL_CLINICHE_GIROC


def dominio_giroc(d, cats):
    """Componenti della regola A di giroc_rules, una per limite."""
    c = {}
    for b in giroc_binaries(d.columns):
        c[f"{b} non 0/1"] = ~d[b].isin([0, 1])
    fe = _num(d.FE)
    c["FE mancante"] = fe.isna()
    c["FE non intera"] = fe.notna() & ~_isint(d.FE)
    c["FE < 10"] = fe < 10
    c["FE > 80"] = fe > 80
    le = _num(d.LOGISTIC_EUROSCORE)
    c["LOGISTIC_EUROSCORE mancante"] = le.isna()
    c["LOGISTIC_EUROSCORE < 0.7"] = le < 0.7
    c["LOGISTIC_EUROSCORE > 79"] = le > 79
    c["NUMERODIREDO fuori da 0-3"] = ~d.NUMERODIREDO.isin([0, 1, 2, 3])
    c["ACCESSO fuori dominio"] = ~d.ACCESSO.isin([0, 1, 2])
    for k, v in cats.items():
        c[f"{k} categoria non osservata nei reali"] = ~d[k].isin(v)
    return c


def dominio_covid(d):
    c = {}
    age = _num(d.Age)
    c["Age non intera o mancante"] = ~_isint(d.Age)
    c["Age < 24"] = age < 24
    c["Age > 99"] = age > 99
    bmi = _num(d.BMI)
    c["BMI < 17.3"] = bmi < 17.3
    c["BMI > 47.84"] = bmi > 47.84
    c["BMI mancante"] = bmi.isna()
    c["Sex fuori dominio"] = ~d.Sex.isin(["m", "f"])
    c["Ethnicity fuori dominio"] = ~d.Ethnicity.isin(ETHN)
    for b in COVID_BIN:
        c[f"{b} non 0/1"] = ~d[b].isin([0, 1])
    c[f"{LOBI} non intero o fuori da 0-5"] = ~(_isint(d[LOBI]) & _between(d[LOBI], 0, 5))
    c["CTScore non intero o fuori da 0-25"] = ~(_isint(d.CTScore) & _between(d.CTScore, 0, 25))
    leu = _num(d.Leukocytes)
    c["Leukocytes < 2.2"] = leu < 2.2
    c["Leukocytes > 43.0"] = leu > 43.0
    c["Leukocytes mancante"] = leu.isna()
    c["Neutrophil fuori da 0-100"] = ~_between(d.Neutrophil, 0, 100)
    c["Lymphocyt fuori da 0-100"] = ~_between(d.Lymphocyt, 0, 100)
    c["CRP <= 0 o mancante"] = ~(_num(d.CRP) > 0)
    c["CK <= 0 o mancante"] = ~(_num(d.CK) > 0)
    for k in ["AST", "ALT"]:
        c[f"{k} non intero"] = ~_isint(d[k])
        c[f"{k} <= 0"] = _num(d[k]) <= 0
    for k in ["HospitalDays", "ICUlength"]:
        c[f"{k} non intero"] = ~_isint(d[k])
        c[f"{k} < 0"] = _num(d[k]) < 0
    return c


def classi(R, coorte):
    """R: DataFrame booleano delle regole. Ritorna % di righe per classe."""
    R = R.fillna(False).astype(bool)
    o = {"n": len(R), "a_dominio": R["A"].mean()}
    if coorte == "giroc":
        for tag, S, C in [("PI", STR_PI, CLI_PI), ("reg", STR_REG, CLI_REG)]:
            o[f"b_strutturali_{tag}"] = R[S].any(axis=1).mean()
            o[f"c_cliniche_{tag}"] = R[C].any(axis=1).mean()
        o["d_strutturali_o_cliniche"] = R[STR_PI + CLI_PI].any(axis=1).mean()
    else:
        o["d_regole_B"] = R[VIOL_CLINICHE_COVID].any(axis=1).mean()
    o["e_almeno_una"] = R.any(axis=1).mean()
    for k in R.columns:
        o[f"regola_{k}"] = R[k].mean()
    return {k: (100 * v if k != "n" else v) for k, v in o.items()}


def check_dom(comp, A, nome):
    C = pd.concat(comp, axis=1).fillna(False).astype(bool)
    assert (C.any(axis=1).values == A.fillna(False).astype(bool).values).all(), f"scomposizione del dominio diversa da A: {nome}"
    return C


rows, dom = [], []
# ------------------------------------------------------------------ multicentrico: sviluppo reale e M0
import fase6c_job as J      # solo funzioni e costanti: l'import non esegue lavori
dev = pd.read_pickle(J.DATI / "sviluppo.pkl").reset_index(drop=True)
cats = giroc_allowed_cats(dev)


def giroc6c(d, nome, unita):
    d2 = d.copy()
    d2["ACCESSO"] = np.where(d.ACCESSO.astype(str).isin(set(dev.ACCESSO.astype(str))), 0, -1)   # come rules6c
    R = J.viol(d, dev)
    C = check_dom(dominio_giroc(d2, cats), R["A"], nome)
    rows.append(dict(insieme=nome, unita=unita, **classi(R, "giroc")))
    for k in C.columns:
        if C[k].any():
            dom.append(dict(insieme=nome, unita=unita, limite=k, righe=int(C[k].sum()), n=len(C)))
    return R, C


Rdev, Cdev = giroc6c(dev, "Multicentrico, reali di sviluppo", "-")
# dettaglio del dominio nei reali: valori osservati fuori limite
det = []
for col, lo, hi in [("FE", 10, 80), ("LOGISTIC_EUROSCORE", 0.7, 79)]:
    v = dev[col].astype(float)
    for lab, m in [(f"{col} < {lo}", v < lo), (f"{col} > {hi}", v > hi)]:
        if m.any():
            det.append(dict(limite=lab, righe=int(m.sum()), minimo=v[m].min(), massimo=v[m].max(),
                            valori=" ".join(f"{x:g}({n})" for x, n in v[m].value_counts().sort_index().items())))
pd.DataFrame(det).to_csv(OUT / "dominio_reali_sviluppo_valori.csv", index=False)
for s in SEEDS6C:
    giroc6c(pd.read_pickle(J.gdir("M0", s) / "syn_5x.pkl").reset_index(drop=True), "Multicentrico, M0 5x", f"s{s}")

# ------------------------------------------------------------------ SANDON G-cur e COVID G0 (CTGAN, seed primario, 5x)
for r, f in SPLITS:
    tr = pd.read_pickle(G / "dati_fold" / f"giroc_r{r}f{f}" / "train_G-cur.pkl").reset_index(drop=True)
    sy = pd.read_pickle(G / "CTGAN" / "G-cur" / f"r{r}f{f}_s{SEED}" / "syn_5x.pkl").reset_index(drop=True)
    ac = giroc_allowed_cats(tr)
    rr = giroc_rules(sy, ac)
    R = pd.concat([rr[k].rename(k) for k in ["A"] + [f"G{i}" for i in range(1, 15)]], axis=1)
    C = check_dom(dominio_giroc(sy, ac), R["A"], "G-cur")
    rows.append(dict(insieme="SANDON, G-cur CTGAN 5x", unita=f"r{r}f{f}", **classi(R, "giroc")))
    for k in C.columns:
        if C[k].any():
            dom.append(dict(insieme="SANDON, G-cur CTGAN 5x", unita=f"r{r}f{f}", limite=k, righe=int(C[k].sum()), n=len(C)))
    sy = pd.read_pickle(G / "CTGAN" / "G0" / f"r{r}f{f}_s{SEED}" / "syn_5x.pkl").reset_index(drop=True)
    rr = covid_rules(sy)
    R = pd.concat([rr[k].rename(k) for k in ["A"] + VIOL_CLINICHE_COVID], axis=1)
    C = check_dom(dominio_covid(sy), R["A"], "G0")
    rows.append(dict(insieme="COVID, G0 CTGAN 5x", unita=f"r{r}f{f}", **classi(R, "covid")))
    for k in C.columns:
        if C[k].any():
            dom.append(dict(insieme="COVID, G0 CTGAN 5x", unita=f"r{r}f{f}", limite=k, righe=int(C[k].sum()), n=len(C)))

T = pd.DataFrame(rows)
T.to_csv(OUT / "violazioni_per_file.csv", index=False)
num = [c for c in T.columns if c not in ("insieme", "unita")]
S = T.groupby("insieme", sort=False)[num].agg(["mean", "min", "max"])
S.columns = [f"{a}_{b}" for a, b in S.columns]
S.insert(0, "file", T.groupby("insieme", sort=False).size())
S.to_csv(OUT / "violazioni_riepilogo.csv")
Dm = pd.DataFrame(dom)
Dm.to_csv(OUT / "dominio_per_file.csv", index=False)
nfile = T.groupby("insieme").size()
Dr = Dm.groupby(["insieme", "limite"], sort=False).agg(righe=("righe", "sum"), file_con_violazioni=("unita", "nunique")).reset_index()
Dr["righe_totali"] = Dr.insieme.map(T.groupby("insieme").n.sum())
Dr["pct"] = 100 * Dr.righe / Dr.righe_totali
Dr = Dr.sort_values(["insieme", "righe"], ascending=[True, False])
Dr.to_csv(OUT / "dominio_riepilogo.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200, "display.max_colwidth", 120)
print(S.T.round(2).to_string())
print(Dr.round(3).to_string(index=False))
print(pd.DataFrame(det).to_string(index=False))

# ------------------------------------------------------------------ 2. IMAlt48H
COLS = ["PAZ_ID", "IMAlt48H", "IMAlt90GG", "SHOCK", "INTUBPRE", "ANGINAINST", "SCOMPENSO", "ENDOATTIVA"]
cur = pd.read_csv(F_GCUR, usecols=COLS)
raw = pd.read_csv(F_GRAW, usecols=["PAZ_ID", "IMAlt48H", "IMAlt90GG"], dtype=str, keep_default_na=False)
raw["PAZ_ID"] = raw.PAZ_ID.astype(int)
L = cur[cur.IMAlt48H == 1].merge(raw.rename(columns={"IMAlt48H": "IMAlt48H_grezzo", "IMAlt90GG": "IMAlt90GG_grezzo"}),
                                 on="PAZ_ID", how="left")[COLS + ["IMAlt48H_grezzo", "IMAlt90GG_grezzo"]]
L.to_csv(OUT / "ima48h_sandon_elenco.csv", index=False)
print("\nSANDON curato: n", len(cur), "| IMAlt48H:", cur.IMAlt48H.value_counts(dropna=False).to_dict(),
      "| IMAlt90GG:", cur.IMAlt90GG.value_counts(dropna=False).to_dict())
print("SANDON grezzo: n", len(raw), "| IMAlt48H:", {repr(k): v for k, v in raw.IMAlt48H.value_counts(dropna=False).items()},
      "| IMAlt90GG:", {repr(k): v for k, v in raw.IMAlt90GG.value_counts(dropna=False).items()})
m = cur.merge(raw, on="PAZ_ID", suffixes=("_cur", "_raw"))
print("curato x grezzo IMAlt48H:\n", pd.crosstab(m.IMAlt48H_cur, m.IMAlt48H_raw.map(repr)))
print(L.to_string(index=False))
print("fra i 29: ", {c: int(L[c].sum()) for c in COLS[2:]})
print("fra gli altri del curato: ", {c: int(cur[cur.IMAlt48H != 1][c].sum()) for c in COLS[2:]}, "n", int((cur.IMAlt48H != 1).sum()))

x = pd.read_excel(INPUT / "SALSANO.xlsx", "analisi2", dtype=str, keep_default_na=False, usecols=["CENTRO", "IMAlt48H", "IMAlt90GG"])
x["gruppo"] = np.where(x.CENTRO.str.strip() == "SANDON", "SANDON", "altri centri")
for c in ["IMAlt48H", "IMAlt90GG"]:
    t = x.groupby(["gruppo", x[c].map(repr)]).size().unstack(0, fill_value=0)
    t.to_csv(OUT / f"salsano_{c}_valori.csv")
    print(f"\nSALSANO {c}, valori esatti (repr):\n", t)
pc = x.assign(v=x.IMAlt48H.str.strip()).groupby(x.CENTRO.str.strip().replace("", "(centro vuoto)")).agg(
    n=("v", "size"), uno=("v", lambda s: (s == "1").sum()), zero=("v", lambda s: (s == "0").sum()),
    vuoto=("v", lambda s: (s == "").sum()), altro=("v", lambda s: (~s.isin(["0", "1", ""])).sum()))
pc["pct_1"] = 100 * pc.uno / pc.n
pc["pct_vuoto"] = 100 * pc.vuoto / pc.n
pc.sort_values("n", ascending=False).to_csv(OUT / "salsano_IMAlt48H_per_centro.csv")
print(pc.sort_values("n", ascending=False).round(1).to_string())
b = x.assign(a=x.IMAlt48H.str.strip(), b=x.IMAlt90GG.str.strip())
print("\nSALSANO IMAlt48H x IMAlt90GG:\n", pd.crosstab([b.gruppo, b.a.map(repr)], b.b.map(repr)))
