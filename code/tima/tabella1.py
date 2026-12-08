"""TABELLA 1: caratteristiche delle coorti reali (sola descrizione, nessun test).
Fonti (gli stessi file usati nelle analisi):
  COVID            00_input/covid_TIMA_clean.csv                      (238 pazienti)
  GIROC SANDON     00_input/GIROC_SANDON_FINALE.csv                   (303; EuroSCORE imputato in 65, MICE)
  GIROC multicentr. 02_generazione/fase6c/dati/sviluppo.pkl e test.pkl (3595 e 1225; FE e EuroSCORE imputati, MICE)
Continue: età, BMI e FE come media (DS); le altre come mediana [IQR]. Categoriche: n (%).
Nel GIROC l'età è disponibile solo in fasce. Output: 07_tabelle_figure/TABELLA_1.csv"""
import numpy as np
import pandas as pd

from tima_common import ROOT

cov = pd.read_csv(ROOT / "00_input" / "covid_TIMA_clean.csv")
san = pd.read_csv(ROOT / "00_input" / "GIROC_SANDON_FINALE.csv")
dev = pd.read_pickle(ROOT / "02_generazione" / "fase6c" / "dati" / "sviluppo.pkl")
tst = pd.read_pickle(ROOT / "02_generazione" / "fase6c" / "dati" / "test.pkl")
COLS = ["COVID", "GIROC SANDON", "GIROC multicentrico sviluppo", "GIROC multicentrico test esterno"]
rows = []


def add(sez, var, stat, vals):
    rows.append(dict(sezione=sez, variabile=var, statistica=stat, **dict(zip(COLS, vals))))


def mean_sd(x):
    return f"{x.mean():.1f} ({x.std():.1f})"


def med_iqr(x, dec=1):
    q = x.quantile([.25, .5, .75])
    return f"{q[.5]:.{dec}f} [{q[.25]:.{dec}f}-{q[.75]:.{dec}f}]"


def npct(mask):
    mask = pd.Series(mask)
    return f"{int(mask.sum())} ({100 * mask.mean():.1f})"


def row_cont(sez, var, col, fun, which, label=None):
    stat = "media (DS)" if fun is mean_sd else "mediana [IQR]"
    dd = [cov, san, dev, tst]
    add(sez, label or var, stat, [fun(d[col].astype(float)) if i in which else "" for i, d in enumerate(dd)])


def row_bin(sez, var, col, which, value=1):
    dd = [cov, san, dev, tst]
    add(sez, var, "n (%)", [npct(d[col] == value) if i in which else "" for i, d in enumerate(dd)])


C, G, ALL = [0], [1, 2, 3], [0, 1, 2, 3]
add("Coorte", "Pazienti", "n", [len(cov), len(san), len(dev), len(tst)])
add("Coorte", "Centri", "n", [1, 1, "17 (+ centro non registrato)", 5])

# età
row_cont("Demografia", "Età, anni", "Age", mean_sd, C)
row_cont("Demografia", "Età, anni", "Age", med_iqr, C)
BANDS = [("18-49", ["18-29", "30-34", "35-39", "40-44", "45-49"]), ("50-64", ["50-54", "55-59", "60-64"]),
         ("65-74", ["65-69", "70-74"]), ("≥75", ["75-79", "80+"])]
for lab, fs in BANDS:
    lo, hi = {"18-49": (0, 49), "50-64": (50, 64), "65-74": (65, 74), "≥75": (75, 200)}[lab]
    add("Demografia", f"Età {lab} anni", "n (%)",
        [npct(cov.Age.between(lo, hi))] + [npct(d.ETA_FASCIA.isin(fs)) for d in (san, dev, tst)])
add("Demografia", "Sesso femminile", "n (%)",
    [npct(cov.Sex == "f")] + [npct(d.female == 1) for d in (san, dev, tst)])
row_cont("Demografia", "BMI, kg/m²", "BMI", mean_sd, C)
for e in ["Caucasian", "Arab", "African", "Turk", "Asian", "Hispanic"]:
    add("Demografia", f"Etnia: {e}", "n (%)", [npct(cov.Ethnicity == e), "", "", ""])

# comorbilità COVID
for lab, col in [("Ipertensione", "Hypertension"), ("Ipercolesterolemia", "Hypercholesterolemia"),
                 ("Diabete", "Diabetes"), ("BPCO", "COPD"), ("Asma", "Asthma"), ("eGFR < 60", "eGFRlt60"),
                 ("Statine prima del ricovero", "StatinsPreH"), ("Anticoagulanti", "Anticoagulants"),
                 ("ACE-inibitori", "ACE.i"), ("Sartani", "ARB.s")]:
    row_bin("COVID: comorbilità e terapie", lab, col, C)
for lab, col in [("Dispnea", "Dyspnea"), ("Tosse", "Cough"), ("Febbre > 37,3 °C", "TempGT37.3"),
                 ("Confusione", "Confusion")]:
    row_bin("COVID: presentazione", lab, col, C)
row_cont("COVID: presentazione", "Lobi polmonari coinvolti alla TC", "Affected.lung.lobes.CT", med_iqr, C)
row_cont("COVID: presentazione", "CT score", "CTScore", med_iqr, C)
for lab, col in [("Leucociti, ×10³/µL", "Leukocytes"), ("Neutrofili, %", "Neutrophil"), ("Linfociti, %", "Lymphocyt"),
                 ("PCR, mg/L", "CRP"), ("CK, U/L", "CK"), ("AST, U/L", "AST"), ("ALT, U/L", "ALT")]:
    row_cont("COVID: laboratorio", lab, col, med_iqr, C)

# GIROC
for lab, col in [("Ipertensione", "IPERTENSIONE"), ("Diabete", "DIABETE"), ("Obesità", "OBESITA"), ("BPCO", "BPCO"),
                 ("Insufficienza renale cronica", "irc"), ("Dialisi", "DIALISI"), ("Cirrosi", "CIRROSI"),
                 ("Arteriopatia periferica", "ARTERIOPATIAPERIFERICA"),
                 ("Patologia neurologica precedente", "PATNEUROLOGICAPRECEDENTE"), ("Neoplasia", "NEOPLASIA_DER"),
                 ("Tossicodipendenza", "TOSSICODIPENDENTE"), ("Pacemaker", "PMK")]:
    row_bin("GIROC: comorbilità", lab, col, G)
for lab, col in [("Scompenso cardiaco", "SCOMPENSO"), ("Shock", "SHOCK"), ("Intubazione preoperatoria", "INTUBPRE"),
                 ("IABP preoperatorio", "IABP_PRE"), ("Angina instabile", "ANGINAINST"),
                 ("IMA < 48 h", "IMAlt48H"), ("IMA < 90 giorni", "IMAlt90GG"), ("PAPs > 50 mmHg", "PAPSgt50"),
                 ("Endocardite attiva", "ENDOATTIVA"), ("Reintervento (redo)", "REDOSI_NO")]:
    row_bin("GIROC: stato preoperatorio", lab, col, G)
for lab, v in [("Pregressa protesi: biologica", "biologica"), ("Pregressa protesi: meccanica", "meccanica"),
               ("Pregressa protesi: tipo non specificato", "non specificato"),
               ("Pregressa protesi: U (non decodificato)", "U (non decodificato)")]:
    add("GIROC: stato preoperatorio", lab, "n (%)",
        [""] + [npct(d.TIPO_PREGRESSAPROTESI_DER == v) for d in (san, dev, tst)])
row_cont("GIROC: stato preoperatorio", "Frazione di eiezione, %", "FE", mean_sd, G)
row_cont("GIROC: stato preoperatorio", "EuroSCORE logistico, %", "LOGISTIC_EUROSCORE", med_iqr, G)
for lab, col in [("Valvola aortica", "IE_AORTICA"), ("Valvola mitrale", "IE_MITRALICA"),
                 ("Valvola tricuspide", "IE_TRICUSPIDALE"), ("Valvola polmonare", "IE_POLMONARE"),
                 ("Più valvole", "IE_MULTIVALVOLARE"), ("Ascesso", "ASCESSO"), ("Vegetazioni", "VEGETAZIONI"),
                 ("Perforazione di lembo", "PERFORAZIONELEMBO"), ("Distacco protesico", "DISTACCO")]:
    row_bin("GIROC: endocardite", lab, col, G)
for lab, col in [("Emocoltura negativa", "Emocoltura_negativa"), ("S. aureus", "S.aureus"),
                 ("Stafilococchi coagulasi-negativi", "Coagulasi-negative staphylococci"),
                 ("Streptococchi", "streptococci"), ("Streptococchi viridanti", "streptococci viridanti"),
                 ("Gram-negativi non HACEK", "gram-negative bacteria (NON-HACEK)"), ("Candida", "Candida spp")]:
    row_bin("GIROC: microbiologia", lab, col, G)

# esiti
add("Esito", "Decesso (COVID: Death; GIROC: DECESSO_EARLY)", "n (%)",
    [npct(cov.Death == 1)] + [npct(d.DECESSO_EARLY == 1) for d in (san, dev, tst)])
row_bin("Esito", "Intubazione", "Intubation", C)
row_cont("Esito", "Degenza, giorni", "HospitalDays", med_iqr, C)

NOTE = ["Fonti: gli stessi file usati nelle analisi (COVID covid_TIMA_clean.csv; SANDON GIROC_SANDON_FINALE.csv; multicentrico fase 6c sviluppo.pkl e test.pkl). SANDON escluso dalla coorte multicentrica.",
        "GIROC: età disponibile solo in fasce di 5 anni; fasce raggruppate come in tabella.",
        "SANDON: EuroSCORE logistico imputato (MICE) in 65 pazienti; nessun altro mancante.",
        "Multicentrico: valori dopo armonizzazione e MICE della fase 6c (imputati FE 29 e EuroSCORE logistico 1277 pazienti, sviluppo + test); il test è imputato con il modello dello sviluppo senza outcome.",
        "Multicentrico, centri di sviluppo: 17 centri più i pazienti con centro non registrato; test: CUNEO, SACCO, Molinette, VA, BG.",
        "Sole statistiche descrittive, nessun test di confronto fra coorti."]
for i, n in enumerate(NOTE, 1):
    add("Note", f"Nota {i}", "", [n, "", "", ""])
t = pd.DataFrame(rows)
assert dev.PAZ_ID.isin(tst.PAZ_ID).sum() == 0
out = ROOT / "07_tabelle_figure" / "TABELLA_1.csv"
t.to_csv(out, index=False, encoding="utf-8-sig")
print(t.to_string())
print("->", out)
