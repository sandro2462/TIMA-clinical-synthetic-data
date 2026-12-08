"""FASE 6c: tabella PROVVISORIA dello sviluppo, solo per la misura dei tempi (fase6c_tempi.py). Non è l'armonizzazione
definitiva, che attende le decisioni del PI. Nessun uso dell'esito oltre alla sua presenza come colonna."""
from tima_common import *
from tima_prep import derive_valves  # noqa
import numpy as np
import pandas as pd

PREP = ROOT / "02_generazione" / "fase6c" / "preparazione"
BANDS = [(18, 29)] + [(a, a + 4) for a in range(30, 80, 5)]


def eta_fascia(x):
    try:
        e = float(str(x).replace(",", "."))
    except ValueError:
        return "DA_DECIDERE"
    if e >= 80:
        return "80+"
    for a, b in BANDS:
        if a <= e <= b:
            return f"{a}-{b}"
    return "DA_DECIDERE"


def provisional_dev():
    d = pd.read_excel(INPUT / "SALSANO.xlsx", "analisi2", dtype=str, keep_default_na=False)
    d.insert(0, "PAZ_ID", np.arange(1, len(d) + 1))
    for c in d.columns:
        if c != "PAZ_ID":
            d[c] = d[c].str.strip()
    sp = pd.read_csv(PREP / "split_pazienti.csv")
    d = d[d.PAZ_ID.isin(sp.loc[sp.GRUPPO == "sviluppo", "PAZ_ID"])].copy()
    tab = pd.read_csv(PREP / "tabella_conversione_patologia_SANDON.csv")
    tt = {r.codice: (r.valvola, r.lesione) for r in tab.itertuples()}
    les = {v: [] for v in VALV}
    for x in d.PATOLOGIADERIVATADALLENDOCARDITE:
        toks = [t.strip() for t in x.split("+")]
        cur = {v: "nessuna" for v in VALV}
        if any(t not in tt for t in toks) or len({tt[t][0] for t in toks}) < len(toks):
            cur = {v: "DA_DECIDERE" for v in VALV}
        else:
            for t in toks:
                cur[tt[t][0]] = tt[t][1]
        for v in VALV:
            les[v].append(cur[v])
    for v in VALV:
        d[f"LESIONE_{v}"] = les[v]
    neo = {"1": "1", "SI": "1", "Si": "1", "si": "1", "0": "0", "NO": "0", "No": "0", "no": "0", "": "0"}
    d["NEOPLASIA_DER"] = d.NEOPLASIA.map(neo).fillna("DA_DECIDERE")
    pp = {"B": "biologica", "M": "meccanica", "U": "U (non decodificato)", "SI": "non specificato", "Si": "non specificato",
          "si": "non specificato", "0": "nessuna", "NO": "nessuna", "No": "nessuna", "no": "nessuna", "": "nessuna"}
    d["TIPO_PREGRESSAPROTESI_DER"] = d.PREGRESSAPROTESI.map(pp).fillna("DA_DECIDERE")
    d["ETA_FASCIA"] = d.ETA.map(eta_fascia)
    for c in ["FE", "LOGISTIC_EUROSCORE"]:
        d[c] = pd.to_numeric(d[c].str.replace(",", "."), errors="coerce")
    d["DECESSO_EARLY"] = d.DECESSO_EARLY.astype(int)
    gc = pd.read_csv(F_GCUR, nrows=1)
    excl = [f"IE_{v}" for v in VALV] + [f"PROTESI_{v}_TESTUALE" for v in VALV] + \
        ["N_VALVOLE_COINVOLTE", "IE_MULTIVALVOLARE", "SEDE_IE", "PREGRESSAPROTESI_DER", "EUROSCORE_IMPUTATO", "VALVOLE_IMPUTATE"]
    base = [c for c in gc.columns if c not in excl]
    return d[base].reset_index(drop=True)
