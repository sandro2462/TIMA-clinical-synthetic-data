"""Tabelle in markdown per REPORT_FASE_7.md, lette da 05_privacy/riepilogo_fase7 (nessun nuovo calcolo, solo formattazione).
Versione primaria: COVID (a) = (b); GIROC (b) colonne di base (PI 4/11). Output: 07_tabelle_figure/fase7_tabelle_report.md
e CSV per il supplemento."""
import pandas as pd
from tima_common import ROOT

R = ROOT / "05_privacy" / "riepilogo_fase7"
OUT = ROOT / "07_tabelle_figure"
t = pd.read_csv(R / "t6_privacy_per_braccio.csv")
s = pd.read_csv(R / "t6b_privacy_seed_sensibilita.csv")
ARM = {"G0": "G0 (No rules)", "G1": "G1 (TIMA)", "G-raw": "G-raw", "G-cur": "G-cur", "G-TIMA": "G-TIMA"}


def f(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def rng(row, m, d=3):
    return f"{f(row[m + '_media'], d)} [{f(row[m + '_min'], d)}–{f(row[m + '_max'], d)}]"


def tab(x, gen_col=False):
    rows = []
    for _, r in x.iterrows():
        rows.append({**({"Generatore": r.generatore} if gen_col else {}),
                     "Coorte": r.coorte.upper(), "Braccio": ARM.get(r.braccio, r.braccio), "Dim.": r.dim, "File": r.n_file,
                     "DCR sint. mediana": rng(r, "DCR_syn_mediana"), "DCR rif. mediana": f(r.DCR_ref_mediana_media),
                     "Rapporto mediane": rng(r, "rapporto_mediane"),
                     "DCR sint. p5": f(r.DCR_syn_p5_media), "DCR rif. p5": f(r.DCR_ref_p5_media),
                     "NNDR sint.": f(r.NNDR_syn_mediana_media), "NNDR rif.": f(r.NNDR_ref_mediana_media),
                     "MIA AUC": rng(r, "MIA_AUC"),
                     "File con copie (copie)": f"{int(r.file_con_copie)} ({int(r.copie_totali)})",
                     "Crit. b (p5)": int(r.file_crit_b_p5), "Crit. c (rapporto < 0,8)": int(r.file_crit_c_rapporto)})
    return pd.DataFrame(rows)


def prim(x):
    return x[((x.coorte == "covid") & (x.versione == "a")) | ((x.coorte == "giroc") & (x.versione == "b"))]


def to_md(T):
    h = "| " + " | ".join(T.columns) + " |\n|" + "---|" * len(T.columns) + "\n"
    return h + "".join("| " + " | ".join(str(v) for v in r) + " |\n" for r in T.itertuples(index=False))


md = []
T1 = tab(prim(t[(t.generatore == "CTGAN") & (t.dim == "5x")]))
T2 = tab(t[(t.generatore == "CTGAN") & (t.dim == "5x") & (t.coorte == "giroc") & (t.versione == "a")])
T3 = tab(prim(t[t.generatore != "CTGAN"]).sort_values(["coorte", "generatore", "dim"]), gen_col=True)
T4 = tab(prim(t[(t.generatore == "CTGAN") & (t.dim != "5x")]).sort_values(["coorte", "dim"]))
T5 = tab(prim(s[s.dim == "5x"]).sort_values(["coorte", "generatore"]), gen_col=True)
for name, T in [("T7_1_CTGAN_5x_primaria", T1), ("T7_2_CTGAN_5x_GIROC_versione_a", T2), ("T7_3_TVAE_GC", T3),
                ("T7_4_CTGAN_1x_10x", T4), ("T7_5_CTGAN_seed_sensibilita_5x", T5)]:
    T.to_csv(OUT / f"{name}.csv", index=False)
    md.append(f"### {name}\n\n" + to_md(T) + "\n")
(OUT / "fase7_tabelle_report.md").write_text("\n".join(md))
print("ok")
