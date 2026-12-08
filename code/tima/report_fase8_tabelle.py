"""Tabelle in markdown e CSV per REPORT_FASE_8.md, lette da 04_predizione/fase8/riepilogo (solo formattazione).
Output: 07_tabelle_figure/fase8_tabelle_report.md e T8_*.csv."""
import pandas as pd
from tima_common import ROOT

R = ROOT / "04_predizione" / "fase8" / "riepilogo"
OUT = ROOT / "07_tabelle_figure"
ORD = ["G0", "G1", "G0n", "G0n-filt", "G-raw", "G-cur", "G-TIMA", "G-base-TIMA"]
NOME = {"G0": "G0 (No rules)", "G1": "G1 (TIMA)", "G0n": "G0n", "G0n-filt": "G0n-filt", "G-raw": "G-raw",
        "G-cur": "G-cur", "G-TIMA": "G-TIMA", "G-base-TIMA": "G-base-TIMA"}


def f(x, d=2):
    return "–" if pd.isna(x) else f"{x:.{d}f}".replace(".", ",")


def to_md(T):
    h = "| " + " | ".join(map(str, T.columns)) + " |\n|" + "---|" * len(T.columns) + "\n"
    return h + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in T.itertuples(index=False))


md, out = [], {}
# T8.1 Spearman
s = pd.read_csv(R / "t1_spearman_riassunto.csv")
s["_o"] = s.braccio.map(ORD.index)
rows = []
for _, r in s.sort_values(["modello", "_o"]).iterrows():
    rows.append({"Modello": r.modello, "Coorte": r.coorte, "Braccio TSTR": NOME[r.braccio], "Riferimento": r.riferimento,
                 "Split": int(r.n_split), "Media": f(r.media), "Mediana": f(r.mediana),
                 "Min–max": f"{f(r.minimo)} – {f(r.massimo)}"})
out["T8_1_spearman_SHAP"] = pd.DataFrame(rows)
# T8.2 segno
g = pd.read_csv(R / "t2_segno_riassunto.csv")
g["_o"] = g.braccio.map(ORD.index)
out["T8_2_concordanza_segno_EN"] = pd.DataFrame([
    {"Coorte": r.coorte, "Braccio TSTR": NOME[r.braccio], "Riferimento": r.riferimento, "Split": int(r.n_split),
     "Media": f(r.media), "Mediana": f(r.mediana), "Min–max": f"{f(r.minimo)} – {f(r.massimo)}"}
    for _, r in g.sort_values("_o").iterrows()])
# T8.3 ranghi delle prime 10 variabili del TRTR
t3 = pd.read_csv(R / "t3_importanza_media.csv")
for m in ("LR", "XGB"):
    for coorte, ref, arms in [("COVID", "G0", ["G0", "G1", "G0n", "G0n-filt"]),
                              ("GIROC", "G-cur", ["G-cur", "G-TIMA", "G-base-TIMA"]), ("GIROC", "G-raw", ["G-raw"])]:
        base = t3[(t3.regime == "TRTR") & (t3.braccio == ref) & (t3.modello == m)].sort_values("rango").head(10)
        T = pd.DataFrame({"Variabile": base.variabile.values, f"TRTR {ref}: rango (importanza)":
                          [f"{int(a)} ({f(b, 3)})" for a, b in zip(base.rango, base.imp_media)]})
        for a in arms:
            x = t3[(t3.regime == "TSTR") & (t3.braccio == a) & (t3.modello == m)].set_index("variabile")
            T[f"TSTR {NOME[a]}"] = [str(int(x.rango[v])) if v in x.index else "–" for v in base.variabile]
        out[f"T8_3_ranghi_{m}_{coorte}_TRTR_{ref}"] = T
# T8.4 equità
e = pd.read_csv(R / "t4_equita.csv")
e["reg"] = e.regime + " " + e.braccio
for m in ("LR", "XGB", "RF"):
    for coorte, regs in [("COVID", ["TRTR G0", "TSTR G0", "TSTR G1", "TSTR G0n", "TSTR G0n-filt"]),
                         ("GIROC", ["TRTR G-raw", "TRTR G-cur", "TSTR G-raw", "TSTR G-cur", "TSTR G-TIMA",
                                    "TSTR G-base-TIMA"])]:
        for met in ("auc", "cal_intercept", "cal_slope"):
            x = e[(e.modello == m) & (e.metrica == met) & e.reg.isin(regs)]
            if x.empty:
                continue
            T = x.drop_duplicates(["variabile", "livello"])[["variabile", "livello", "n", "eventi"]].copy()
            T["Sottogruppo"] = T.variabile + ": " + T.livello + T.eventi.map(lambda v: " †" if v < 10 else "")
            T = T[["Sottogruppo", "n", "eventi"]].rename(columns={"n": "N", "eventi": "Eventi"}).reset_index(drop=True)
            for rg in regs:
                y = x[x.reg == rg].set_index(["variabile", "livello"])
                key = x.drop_duplicates(["variabile", "livello"])[["variabile", "livello"]].itertuples(index=False)
                T[rg] = [f"{f(y.stima[k])} ({f(y.ic_inf[k])}–{f(y.ic_sup[k])})" if k in y.index else "–"
                         for k in map(tuple, key)]
            out[f"T8_4_equita_{m}_{coorte}_{met}"] = T
for k, T in out.items():
    T.to_csv(OUT / f"{k}.csv", index=False)
    md.append(f"### {k}\n\n" + to_md(T) + "\n")
(OUT / "fase8_tabelle_report.md").write_text("\n".join(md))
print(f"ok: {len(out)} tabelle")
