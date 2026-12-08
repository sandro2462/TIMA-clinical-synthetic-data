"""TEST DI REALISMO (piano, sezione 10): confronto fra bracci sintetici con modello logistico a effetti misti,
effetti casuali incrociati per valutatore e per profilo. statsmodels BinomialBayesMixedGLM.

STATO: script preparato e provato SOLO su risposte simulate (--simula). Nessuna risposta reale è stata letta.
SOSTITUITO (decisione del PI, 18/11/2026): nella prova simulata questo modello non è tarato. Per le risposte reali
si usa scripts/realismo_glmer.R (glmer di lme4). Questo script resta solo come documentazione della prova simulata.
Ambiente: GIANMARCONEJMAI_REALISMO (clone di GIANMARCONEJMAI + statsmodels 0.15.0).

Modello (analisi primaria, solo profili sintetici):
    logit P(risposta = "sintetico") = b0 + b1 * [braccio = confronto] + u_valutatore + v_profilo
    u ~ N(0, s_val^2), v ~ N(0, s_prof^2), incrociati (ogni valutatore giudica ogni profilo).
  b1 < 0: i profili del braccio di confronto sono riconosciuti come sintetici meno spesso di quelli di riferimento.
  Priori: b ~ N(0, FE_P^2); log(s) ~ N(0, VCP_P^2). VCP_P = 0.5 come suggerito dalla documentazione di statsmodels
  per la famiglia binomiale.
  Stima: approssimazione di Laplace (fit_map) e variational Bayes (fit_vb); si riportano entrambe.
  Il modello è bayesiano: si riportano media e DS a posteriori di b1, odds ratio, intervallo al 95%
  (media ± 1,96 DS) e probabilità a posteriori che b1 < 0. Non produce un P frequentista.
Con --con-reali il modello usa tutti i profili, con il tipo a tre livelli (reale come riferimento).

File delle risposte (CSV, una riga per valutatore e profilo):
    valutatore, profilo, tipo, risposta[, confidenza]
    tipo      = reale | <braccio di riferimento> | <braccio di confronto>   (nomi liberi, passati con --rif e --conf)
    risposta  = reale | sintetico

Uso:
  python realismo_misto.py --simula [--rep 500]            prova su risposte simulate, scrive 06_realismo/simulazione/
  python realismo_misto.py risposte.csv --rif NOME --conf NOME [--con-reali] [--out cartella]"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
from scipy.stats import norm
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

ROOT = Path(__file__).resolve().parents[1]
VCP_P, FE_P = 0.5, 2.0
SEED_SIM = 20261118          # solo per le risposte simulate


# ------------------------------------------------------------------ lettura e controlli
def leggi(path, rif, conf):
    d = pd.read_csv(path, dtype=str)
    need = {"valutatore", "profilo", "tipo", "risposta"}
    if not need <= set(d.columns):
        raise SystemExit(f"colonne mancanti: {sorted(need - set(d.columns))}")
    for c in need:
        d[c] = d[c].str.strip()
    if d[list(need)].isna().any().any():
        raise SystemExit("valori mancanti: decidere prima come trattarli (non previsto dal piano)")
    if d.duplicated(["valutatore", "profilo"]).any():
        raise SystemExit("coppie valutatore-profilo ripetute")
    if d.groupby("profilo").tipo.nunique().max() > 1:
        raise SystemExit("un profilo ha più di un tipo")
    bad = set(d.risposta) - {"reale", "sintetico"}
    if bad:
        raise SystemExit(f"risposte non previste: {bad}")
    bad = set(d.tipo) - {"reale", rif, conf}
    if bad:
        raise SystemExit(f"tipi non previsti: {bad}")
    d["y"] = (d.risposta == "sintetico").astype(int)
    return d


# ------------------------------------------------------------------ modello
def fit(d, rif, conf, con_reali=False):
    """d: colonne valutatore, profilo, tipo, y. Ritorna una riga per metodo (map, vb) sul contrasto conf - rif."""
    if con_reali:
        d = d.copy()
        d["x_rif"] = (d.tipo == rif).astype(float)
        d["x_conf"] = (d.tipo == conf).astype(float)
        formula = "y ~ x_rif + x_conf"
    else:
        d = d[d.tipo.isin([rif, conf])].copy()
        d["x_conf"] = (d.tipo == conf).astype(float)
        formula = "y ~ x_conf"
    vc = {"valutatore": "0 + C(valutatore)", "profilo": "0 + C(profilo)"}
    out = []
    for metodo in ("map", "vb"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = BinomialBayesMixedGLM.from_formula(formula, vc, d, vcp_p=VCP_P, fe_p=FE_P)
            r = m.fit_map() if metodo == "map" else m.fit_vb(rng=0)
        fe = dict(zip(m.fep_names, zip(r.fe_mean, r.fe_sd)))
        if con_reali:   # contrasto conf - rif: serve la covarianza, disponibile solo con Laplace
            i, j = m.fep_names.index("x_conf"), m.fep_names.index("x_rif")
            b = r.fe_mean[i] - r.fe_mean[j]
            if metodo == "map":
                cov = r.cov_params()
                cov = np.asarray(cov)
                sd = float(np.sqrt(cov[i, i] + cov[j, j] - 2 * cov[i, j]))
            else:       # campo medio: componenti indipendenti per costruzione
                sd = float(np.sqrt(r.fe_sd[i] ** 2 + r.fe_sd[j] ** 2))
        else:
            b, sd = fe["x_conf"]
        vcp = dict(zip(m.vcp_names, r.vcp_mean))
        out.append(dict(metodo=metodo, n_risposte=len(d), n_valutatori=d.valutatore.nunique(),
                        n_profili=d.profilo.nunique(), b1=b, b1_ds=sd, odds_ratio=np.exp(b),
                        or_lo=np.exp(b - 1.96 * sd), or_hi=np.exp(b + 1.96 * sd), prob_b1_neg=norm.cdf(-b / sd),
                        intercetta=fe["Intercept"][0], ds_valutatore=np.exp(vcp["valutatore"]),
                        ds_profilo=np.exp(vcp["profilo"])))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ risposte simulate
def simula(rng, n_val, n_rif, n_conf, n_reali, b0, b1, s_val, s_prof, b_reali=-1.0):
    prof = ([("reale", f"R{i:03d}") for i in range(n_reali)] + [("rif", f"A{i:03d}") for i in range(n_rif)]
            + [("conf", f"B{i:03d}") for i in range(n_conf)])
    u = rng.normal(0, s_val, n_val)
    rows = []
    for tipo, p in prof:
        v = rng.normal(0, s_prof)
        mu = b0 + (b1 if tipo == "conf" else b_reali if tipo == "reale" else 0.0)
        for k in range(n_val):
            pr = 1 / (1 + np.exp(-(mu + u[k] + v)))
            rows.append((f"V{k:02d}", p, tipo, int(rng.uniform() < pr)))
    return pd.DataFrame(rows, columns=["valutatore", "profilo", "tipo", "y"])


def prova(rep):
    out = ROOT / "06_realismo" / "simulazione"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED_SIM)
    DIS = {"Appendice (10 valutatori; 30 + 30 sintetici, 40 reali)": dict(n_val=10, n_rif=30, n_conf=30, n_reali=40),
           "Piano §10 (5 valutatori; 60 + 60 sintetici, 60 reali)": dict(n_val=5, n_rif=60, n_conf=60, n_reali=60)}
    PAR = dict(b0=0.4, s_val=0.5, s_prof=0.7)
    res, t0 = [], time.time()
    # 1) recupero dei parametri su un dataset grande
    big = simula(rng, 40, 300, 300, 0, b1=-0.8, **PAR)
    g = fit(big, "rif", "conf")
    g.insert(0, "prova", "dataset grande (40 valutatori, 300 + 300 profili), b1 vero = -0.8, DS vere 0.5 e 0.7")
    g.to_csv(out / "SIMULATO_recupero_parametri.csv", index=False)
    # 2) taratura alle dimensioni dei due disegni
    for dis, kw in DIS.items():
        for b1 in (0.0, -0.8):
            for i in range(rep):
                d = simula(rng, b1=b1, **kw, **PAR)
                f = fit(d, "rif", "conf")
                f["disegno"], f["b1_vero"], f["rep"] = dis, b1, i
                res.append(f)
            print(f"{dis} | b1 = {b1}: {rep} repliche, {time.time() - t0:.0f} s", flush=True)
    R = pd.concat(res, ignore_index=True)
    R.to_csv(out / "SIMULATO_repliche.csv", index=False)
    R["lo"], R["hi"] = R.b1 - 1.96 * R.b1_ds, R.b1 + 1.96 * R.b1_ds
    R["copre"] = (R.lo <= R.b1_vero) & (R.b1_vero <= R.hi)
    R["esclude0"] = (R.lo > 0) | (R.hi < 0)
    S = R.groupby(["disegno", "b1_vero", "metodo"], sort=False).agg(
        repliche=("b1", "size"), b1_media=("b1", "mean"), ds_empirica_di_b1=("b1", "std"),
        ds_posteriori_media=("b1_ds", "mean"), copertura_IC95=("copre", "mean"), IC95_esclude_0=("esclude0", "mean"),
        ds_valutatore_media=("ds_valutatore", "mean"), ds_profilo_media=("ds_profilo", "mean")).reset_index()
    S.to_csv(out / "SIMULATO_taratura.csv", index=False)

    def tab(df, cols, fmt):
        h = "| " + " | ".join(cols.values()) + " |\n|" + "---|" * len(cols) + "\n"
        return h + "\n".join("| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |"
                             for _, r in df.iterrows())
    f3 = "{:.3f}"
    t_rec = tab(g, dict(metodo="Metodo", b1="b1", b1_ds="DS", odds_ratio="OR", or_lo="IC inf.", or_hi="IC sup.",
                        intercetta="Intercetta", ds_valutatore="DS valutatore", ds_profilo="DS profilo"),
                {c: f3 for c in g.columns if c not in ("metodo", "prova")})
    t_tar = tab(S, dict(disegno="Disegno", b1_vero="b1 vero", metodo="Metodo", b1_media="b1 medio",
                        ds_empirica_di_b1="DS empirica di b1", ds_posteriori_media="DS a posteriori media",
                        copertura_IC95="Copertura IC 95%", IC95_esclude_0="IC 95% esclude 0",
                        ds_valutatore_media="DS valutatore", ds_profilo_media="DS profilo"),
                {c: f3 for c in S.columns if c not in ("disegno", "metodo", "repliche", "b1_vero")})
    md = f"""# Test di realismo: prova del modello misto su risposte SIMULATE

**Tutti i numeri di questo file vengono da risposte simulate (seed {SEED_SIM}). Nessuna risposta reale è stata letta e nessun risultato dello studio è riportato qui.**

Script `scripts/realismo_misto.py`; ambiente `GIANMARCONEJMAI_REALISMO`; Python {sys.version.split()[0]}, statsmodels {statsmodels.__version__}.

## Modello

- `BinomialBayesMixedGLM` di statsmodels: logit P(risposta = "sintetico") = b0 + b1·[braccio di confronto] + effetto casuale del valutatore + effetto casuale del profilo, incrociati.
- Analisi primaria sui soli profili sintetici; b1 è il log odds ratio fra il braccio di confronto e quello di riferimento.
- Priori: effetti fissi N(0, {FE_P}²); log della DS degli effetti casuali N(0, {VCP_P}²).
- Due stime: Laplace (`fit_map`) e variational Bayes a campo medio (`fit_vb`).
- Il modello è bayesiano: dà media e DS a posteriori, non un P frequentista. Intervallo al 95% = media ± 1,96 DS.

## Risposte simulate

Valori veri: intercetta {PAR['b0']}, DS del valutatore {PAR['s_val']}, DS del profilo {PAR['s_prof']}; b1 = 0 (nessuna differenza) oppure b1 = −0,8 (OR 0,45). {rep} repliche per scenario.

## 1. Recupero dei parametri (un dataset grande: 40 valutatori, 300 + 300 profili, b1 vero −0,8)

{t_rec}

## 2. Taratura alle dimensioni dei due disegni

{t_tar}

- **Copertura IC 95%:** quota di repliche in cui l'intervallo contiene il b1 vero (atteso 0,95).
- **IC 95% esclude 0:** con b1 vero = 0 è il tasso di falsi positivi (atteso 0,05); con b1 vero = −0,8 è la potenza.
- **DS empirica** e **DS a posteriori media** dovrebbero coincidere se l'incertezza è stimata bene.

**File:** `SIMULATO_recupero_parametri.csv`, `SIMULATO_taratura.csv`, `SIMULATO_repliche.csv`.
"""
    (out / "REALISMO_PROVA_SIMULATA.md").write_text(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("risposte", nargs="?")
    ap.add_argument("--simula", action="store_true")
    ap.add_argument("--rep", type=int, default=500)
    ap.add_argument("--rif")
    ap.add_argument("--conf")
    ap.add_argument("--con-reali", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.simula:
        prova(a.rep)
    else:
        if not (a.risposte and a.rif and a.conf):
            ap.error("servono il file delle risposte, --rif e --conf (oppure --simula)")
        d = leggi(a.risposte, a.rif, a.conf)
        r = fit(d, a.rif, a.conf, a.con_reali)
        o = Path(a.out) if a.out else ROOT / "06_realismo"
        o.mkdir(parents=True, exist_ok=True)
        r.to_csv(o / ("modello_misto_con_reali.csv" if a.con_reali else "modello_misto.csv"), index=False)
        print(r.to_string(index=False))
