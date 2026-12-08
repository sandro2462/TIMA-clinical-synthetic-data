"""FASE 7: tabelle di riepilogo della privacy (solo descrittive, nessun test: il piano non ne prevede per il §8.4).
Per generatore × braccio × dimensione × versione: numero di file, media, mediana, minimo e massimo fra i file di
ogni metrica; numero di file con copie esatte e copie totali; numero di file in cui scatta ciascun criterio di
memorizzazione del pilota (fissato dal PI il 4/11/2026), riportato come descrittivo.
CTGAN: tabella principale con il seed primario (50 split); i seed di sensibilità (ripetizione 1) in tabella a parte,
come nelle fasi 4-6. Output: 05_privacy/riepilogo_fase7/ (o 05_privacy/_test/riepilogo_fase7/ con --test)."""
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from tima_common import ROOT, SEED

TEST = "--test" in sys.argv
BASE = ROOT / "05_privacy" / ("_test" if TEST else "")
OUT = BASE / "riepilogo_fase7"
OUT.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in BASE.glob("*/*/r*f*_s*/privacy.csv") if "riepilogo" not in str(p))
d = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
d.to_csv(OUT / "fase7_per_file.csv", index=False)
METR = ["DCR_syn_mediana", "DCR_syn_p5", "DCR_ref_mediana", "DCR_ref_p5", "rapporto_mediane",
        "NNDR_syn_mediana", "NNDR_ref_mediana", "MIA_AUC", "MIA_dist_membri_mediana", "MIA_dist_nonmembri_mediana"]
KEY = ["coorte", "generatore", "braccio", "dim", "versione"]
ORD_ARM = {"G0": 0, "G1": 1, "G-raw": 2, "G-cur": 3, "G-TIMA": 4}


def summarize(x):
    g = x.groupby(KEY)
    t = g.size().rename("n_file").to_frame()
    for m in METR:
        a = g[m].agg(["mean", "median", "min", "max"])
        a.columns = [f"{m}_{c}" for c in ["media", "mediana", "min", "max"]]
        t = t.join(a)
    t["file_con_copie"] = g["copie_esatte"].apply(lambda s: int((s > 0).sum()))
    t["copie_totali"] = g["copie_esatte"].sum()
    t["righe_sint_totali"] = g["n_syn"].sum()
    for c in ["crit_a_copie", "crit_b_p5", "crit_c_rapporto"]:
        t[f"file_{c}"] = g[c].sum().astype(int)
    t = t.reset_index()
    t["_o"] = t.braccio.map(ORD_ARM)
    return t.sort_values(["coorte", "generatore", "versione", "dim", "_o"]).drop(columns="_o")


prim = d[(d.generatore != "CTGAN") | (d.seed == SEED)]
summarize(prim).to_csv(OUT / "t6_privacy_per_braccio.csv", index=False)
sens = d[(d.generatore == "CTGAN") & (d.r == 1)].copy()
sens["generatore"] = "CTGAN_s" + sens.seed.astype(str)
summarize(sens).to_csv(OUT / "t6b_privacy_seed_sensibilita.csv", index=False)
print(f"riepilogo fase 7: {len(files)} file, {len(d)} righe -> {OUT}")
