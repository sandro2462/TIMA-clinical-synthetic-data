"""TIMA: funzioni comuni (percorsi, caricamento dati, regole della sezione 4, logging).

Le regole restituiscono, per ogni riga, True se la riga VIOLA la regola.
Nessuna funzione qui modifica i file di input.
"""
import os

# CPU condivisa: al massimo metà dei core in totale. TIMA_THREADS (impostato dal lanciatore dei processi
# paralleli) divide questo budget fra i processi. Deve precedere l'import di numpy/torch.
_THREADS = os.environ.get("TIMA_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = _THREADS

import hashlib
import logging
from pathlib import Path

from threadpoolctl import threadpool_limits
threadpool_limits(int(_THREADS))

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "00_input"
SEED = 20261104
N_CORES_MAX = max(1, (os.cpu_count() or 2) // 2)   # CPU condivisa: al massimo metà dei core

F_COVID = INPUT / "covid_TIMA_clean.csv"
F_GCUR = INPUT / "GIROC_SANDON_FINALE.csv"
F_GRAW = INPUT / "GIROC_CENTRO_ANONIMIZZATO.csv"
F_SUMS = INPUT / "SHA256SUMS_INPUT.txt"
GRAW_EXCLUDED = []  # [REDACTED: 2 record IDs excluded by the PI; held on the PI workstation]

OUTCOME = {"covid": "Death", "giroc": "DECESSO_EARLY"}


def get_logger(name, logfile):
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    if not lg.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        for h in (logging.FileHandler(ROOT / "logs" / logfile, mode="a", encoding="utf-8"), logging.StreamHandler()):
            h.setFormatter(fmt)
            lg.addHandler(h)
    return lg


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- caricamento
def load_covid():
    return pd.read_csv(F_COVID)


def load_giroc_cur():
    return pd.read_csv(F_GCUR)


def load_giroc_raw_strings():
    """Grezzo letto come stringhe, nessuna conversione."""
    return pd.read_csv(F_GRAW, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- regole COVID (4.1)
COVID_BIN = ["Hypertension", "Hypercholesterolemia", "Diabetes", "COPD", "Asthma", "StatinsPreH",
             "Anticoagulants", "ACE.i", "ARB.s", "Cough", "Dyspnea", "ThoracicPain", "Anosmia",
             "TempGT37.3", "Myalgia", "Fatigue", "Rhinitis", "ThroatPain", "Headache", "Anorexia",
             "Diarrhea", "Confusion", "Vertigo", "Vomiting", "StatinsDuringH", "Hydroxychloroquine",
             "eGFRlt60", "Death", "Intubation"]
LOBI = "Affected.lung.lobes.CT"
ETHN = ["Caucasian", "Arab", "African", "Turk", "Asian", "Hispanic"]


def _isint(s):
    s = pd.to_numeric(s, errors="coerce")
    return s.notna() & np.isclose(s, np.round(s))


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _between(s, lo, hi):
    s = _num(s)
    return s.notna() & (s >= lo) & (s <= hi)


def covid_rules(d):
    """Dict nome_regola -> Series booleana (True = violazione)."""
    r = {}
    a = pd.Series(False, index=d.index)
    a |= ~(_isint(d.Age) & _between(d.Age, 24, 99))
    a |= ~_between(d.BMI, 17.3, 47.84)
    a |= ~d.Sex.isin(["m", "f"])
    a |= ~d.Ethnicity.isin(ETHN)
    for c in COVID_BIN:
        a |= ~d[c].isin([0, 1])
    a |= ~(_isint(d[LOBI]) & _between(d[LOBI], 0, 5))
    a |= ~(_isint(d.CTScore) & _between(d.CTScore, 0, 25))
    a |= ~_between(d.Leukocytes, 2.2, 43.0)
    a |= ~_between(d.Neutrophil, 0, 100)
    a |= ~_between(d.Lymphocyt, 0, 100)
    a |= ~(_num(d.CRP) > 0)
    a |= ~(_num(d.CK) > 0)
    for c in ["AST", "ALT"]:
        a |= ~(_isint(d[c]) & (_num(d[c]) > 0))
    for c in ["HospitalDays", "ICUlength"]:
        a |= ~(_isint(d[c]) & (_num(d[c]) >= 0))
    r["A"] = a
    r["B1"] = (d.Intubation == 1) & ~(_num(d.ICUlength) >= 1)
    r["B2"] = ~((_num(d.Neutrophil) + _num(d.Lymphocyt)) <= 100)
    r["B3"] = (_num(d[LOBI]) == 0) != (_num(d.CTScore) == 0)
    r["B4"] = ~((_num(d[LOBI]) <= _num(d.CTScore)) & (_num(d.CTScore) <= 5 * _num(d[LOBI])))
    r["B5"] = ~((_num(d["ACE.i"]) + _num(d["ARB.s"])) <= 1)
    r["B6"] = (d.StatinsPreH == 1) & ~((d.Hypercholesterolemia == 1) | (d.Diabetes == 1))
    r["B7"] = (d.Death == 1) & ~(_num(d.HospitalDays) >= 1)
    r["B8"] = ~(_num(d.HospitalDays) >= _num(d.ICUlength))
    return r


# ---------------------------------------------------------------- regole GIROC (4.2)
VALV = {"AORTICA": "A", "MITRALICA": "M", "TRICUSPIDALE": "T", "POLMONARE": "Pol"}
PATOGENI = ["S.aureus", "Coagulasi-negative staphylococci", "streptococci", "streptococci viridanti",
            "nutritional variant streptococci", "gram-negative bacteria (NON-HACEK)", "Candida spp",
            "other organism"]
GIROC_CAT_OBS = ["ETA_FASCIA", "SEDE_IE", "LESIONE_AORTICA", "LESIONE_MITRALICA", "LESIONE_TRICUSPIDALE",
                 "LESIONE_POLMONARE", "TIPO_PREGRESSAPROTESI_DER"]
GIROC_NONBIN = {"PAZ_ID", "FE", "LOGISTIC_EUROSCORE", "NUMERODIREDO", "ACCESSO", "N_VALVOLE_COINVOLTE"} | set(GIROC_CAT_OBS)


def giroc_binaries(cols):
    return [c for c in cols if c not in GIROC_NONBIN]


def giroc_rules(d, allowed_cats):
    """allowed_cats: dict colonna -> insieme di categorie osservate nei reali (dominio A)."""
    r = {}
    a = pd.Series(False, index=d.index)
    for c in giroc_binaries(d.columns):
        a |= ~d[c].isin([0, 1])
    a |= ~(_isint(d.FE) & _between(d.FE, 10, 80))
    a |= ~_between(d.LOGISTIC_EUROSCORE, 0.7, 79)
    a |= ~d.NUMERODIREDO.isin([0, 1, 2, 3])
    a |= ~d.ACCESSO.isin([0, 1, 2])
    for c, cats in allowed_cats.items():
        a |= ~d[c].isin(cats)
    r["A"] = a
    ie = [f"IE_{v}" for v in VALV]
    nsum = d[ie].apply(_num).sum(axis=1)
    nv = _num(d.N_VALVOLE_COINVOLTE)
    r["G1"] = ~(nv == nsum)
    r["G2"] = ~(nv >= 1)
    r["G3"] = (d.IE_MULTIVALVOLARE == 1) != (nv >= 2)
    sede = d[ie].apply(lambda row: "+".join(VALV[k[3:]] for k in ie if row[k] == 1), axis=1)
    r["G4"] = d.SEDE_IE.astype(str) != sede
    r["G5"] = pd.Series(False, index=d.index)
    for v in VALV:
        r["G5"] |= (d[f"LESIONE_{v}"] == "nessuna") != (d[f"IE_{v}"] == 0)
    r["G6"] = pd.Series(False, index=d.index)
    for v in VALV:
        r["G6"] |= (d[f"PROTESI_{v}_TESTUALE"] == 1) & (d[f"IE_{v}"] != 1)
    anyprot = (d[[f"PROTESI_{v}_TESTUALE" for v in VALV]] == 1).any(axis=1)
    r["G7"] = anyprot & (d.PREGRESSAPROTESI_DER != 1)
    r["G8"] = (d.PREGRESSAPROTESI_DER == 1) & (d.REDOSI_NO != 1)
    r["G9"] = (d.TIPO_PREGRESSAPROTESI_DER == "nessuna") != (d.PREGRESSAPROTESI_DER == 0)
    r["G10"] = (d.ND == 1) & (d[PATOGENI] == 1).any(axis=1)
    r["G11"] = (d.REDOSI_NO == 0) != (d.NUMERODIREDO == 0)
    r["G12"] = (d.DIALISI == 1) & (d.irc != 1)
    r["G13"] = ~((_num(d.IMAlt48H) + _num(d.IMAlt90GG)) <= 1)
    # G14 (PI 4/11/2026 sera, deviazione registrata): LESIONE_X = "non specificata" <=> PROTESI_X_TESTUALE = 1
    r["G14"] = pd.Series(False, index=d.index)
    for v in VALV:
        r["G14"] |= (d[f"LESIONE_{v}"] == "non specificata") != (d[f"PROTESI_{v}_TESTUALE"] == 1)
    return r


VIOL_STRUTTURALI = ["G1", "G2", "G3", "G4", "G5", "G9"]
VIOL_CLINICHE_GIROC = ["G6", "G7", "G8", "G10", "G11", "G12", "G13", "G14"]
VIOL_CLINICHE_COVID = [f"B{i}" for i in range(1, 9)]


def giroc_allowed_cats(real):
    return {c: set(real[c].dropna().unique()) for c in GIROC_CAT_OBS}


def summarize_rules(rules):
    out = {k: int(v.sum()) for k, v in rules.items()}
    anyv = pd.concat(rules, axis=1).any(axis=1)
    out["ANY"] = int(anyv.sum())
    return out, anyv
