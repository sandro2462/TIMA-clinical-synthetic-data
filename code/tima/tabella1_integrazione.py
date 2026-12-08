"""Integrazione della TABELLA 1 (richiesta del PI, 06/12/2026). Sola descrizione, nessun esito e nessuna AUC.
Coorti: (1) GIROC SANDON curato (303); (2) sviluppo 6c (3595) e (3) test esterno 6c (1225), con le esclusioni e lo split
della fase 6c (fase6c_armonizza.armonizza(), split_pazienti.csv).
Valori osservati prima dell'imputazione:
  - SANDON: FE come nel file (0 mancanti); LOGISTIC_EUROSCORE con EUROSCORE_IMPUTATO = 1 considerato mancante (65).
  - 6c: FE e LOGISTIC_EUROSCORE armonizzati come nella 6c prima della MICE (FE < 5 o > 90 -> mancante, nessun caso;
    LOGISTIC_EUROSCORE "missing", vuoto, 0 o > 100 -> mancante).
  - EuroSCORE riscalato (solo descrittivo): nei centri TV e Molinette x100 i soli valori < 1; i valori >= 1 restano.
Streptococchi: solo "qualsiasi streptococco" = unione delle colonne 0/1 'streptococci', 'streptococci viridanti',
'nutritional variant streptococci' (vuoto = 0); nessuna riclassificazione dal testo PATOGENO (decisione PI 06/12/2026).
L'esito DECESSO_EARLY non viene letto qui, salvo quanto armonizza() fa per definire la coorte 6c."""
import sys
from pathlib import Path

from tima_common import *
from fase6c_armonizza import armonizza
import numpy as np
import pandas as pd

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "07_tabelle_figure" / "TABELLA_1_INTEGRAZIONE.csv"
S, V, N = "streptococci", "streptococci viridanti", "nutritional variant streptococci"
BOVIS = (r"bovis|gall?o[lt]?[iy]?[lt]?[iy]?c|gllol|infantar|equinus|equinis|alactoly|gruppo d|streptococco d$")

# ---------------------------------------------------------------- coorti
g = load_giroc_cur()
sandon = pd.DataFrame({"FE": g.FE.astype(float),
                       "LE": g.LOGISTIC_EUROSCORE.where(g.EUROSCORE_IMPUTATO == 0).astype(float),
                       "CENTRO": "SANDON", S: g[S] == 1, V: g[V] == 1, N: g[N] == 1,
                       "vuoti_" + S: 0, "vuoti_" + V: 0, "vuoti_" + N: 0, "BOVIS": np.nan})

h, *_ = armonizza()
raw = pd.read_excel(INPUT / "SALSANO.xlsx", "analisi2", dtype=str, keep_default_na=False)
raw.insert(0, "PAZ_ID", np.arange(1, len(raw) + 1))
r = raw.set_index("PAZ_ID").loc[h.PAZ_ID].apply(lambda s: s.str.strip())
r.index = h.index
mc = pd.DataFrame({"FE": h.FE, "LE": h.LOGISTIC_EUROSCORE, "CENTRO": r.CENTRO, "GRUPPO": h.GRUPPO})
for c in (S, V, N):
    mc[c] = r[c] == "1"
    mc["vuoti_" + c] = (r[c] == "").astype(int)
mc["BOVIS"] = r.PATOGENO.str.lower().str.contains(BOVIS, regex=True)
coorti = [("GIROC SANDON curato", sandon), ("Sviluppo 6c", mc[mc.GRUPPO == "sviluppo"]),
          ("Test esterno 6c", mc[mc.GRUPPO == "test"])]
assert [len(d) for _, d in coorti] == [303, 3595, 1225]


def msd(x):
    x = x.dropna()
    return f"{x.mean():.1f} ({x.std(ddof=1):.1f})"


def miqr(x):
    x = x.dropna()
    return f"{x.median():.2f} [{x.quantile(.25):.2f}-{x.quantile(.75):.2f}]"


def npct(b, n):
    return f"{int(b.sum())} ({100 * b.sum() / n:.1f})"


rows = []


def add(var, stat, f, note=""):
    rows.append(dict(variabile=var, statistica=stat, **{k: f(d) for k, d in coorti}, note=note))


add("Frazione di eiezione (%)", "media (DS)", lambda d: msd(d.FE),
    "valori osservati; nessun valore fuori 5-90 nei multicentrici")
add("Frazione di eiezione (%)", "mancanti, n", lambda d: str(int(d.FE.isna().sum())))
add("EuroSCORE logistico, come registrato", "mediana [IQR]", lambda d: miqr(d.LE),
    "SANDON: esclusi i 65 imputati; 6c: 'missing', vuoto, 0 o >100 = mancante")
add("EuroSCORE logistico, come registrato", "mancanti, n", lambda d: str(int(d.LE.isna().sum())))
FRAZ = ["TV", "Molinette - Torino"]          # decisione PI 06/12/2026: x100 solo i valori < 1 (solo tabella descrittiva)
resc = lambda d: d.CENTRO.isin(FRAZ) & (d.LE < 1)
le100 = lambda d: d.LE.where(~resc(d), d.LE * 100)
add("EuroSCORE logistico, TV e Molinette: valori < 1 x100", "mediana [IQR]", lambda d: miqr(le100(d)),
    "solo tabella descrittiva; le analisi restano sui valori registrati")
add("EuroSCORE logistico, TV e Molinette: valori < 1 x100", "mancanti, n", lambda d: str(int(d.LE.isna().sum())))
add("Qualsiasi streptococco", "n (%)", lambda d: npct(d[S] | d[V] | d[N], len(d)),
    "unione di 'streptococci', 'streptococci viridanti', 'nutritional variant streptococci'; cella vuota = 0")
add("N pazienti", "n", lambda d: str(len(d)))

t = pd.DataFrame(rows)
OUT.parent.mkdir(parents=True, exist_ok=True)
t.to_csv(OUT, index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(t.drop(columns="note").to_string(index=False))
for c in FRAZ:
    d = mc[mc.CENTRO == c]
    print(f"{c} ({d.GRUPPO.iloc[0]}): {len(d)} pazienti, {int(d.LE.notna().sum())} EuroSCORE osservati, "
          f"{int(resc(d).sum())} riscalati, {int((d.LE >= 1).sum())} gia' >= 1 lasciati invariati")
