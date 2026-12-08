"""FASE 6c: armonizzazione di SALSANO.xlsx nello schema del curato SANDON (decisioni del PI del 15/11/2026, DEVIAZIONI.md).
Nessun uso dell'esito oltre all'esclusione dei mancanti e alla sua presenza come colonna.
armonizza() -> (dati armonizzati con le colonne del curato senza G_TECH, tabella delle esclusioni, tabelle di conversione)."""
import re

from tima_common import *
from tima_prep import G_TECH, G_DERIVED, derive_valves
import numpy as np
import pandas as pd

PREP = ROOT / "02_generazione" / "fase6c" / "preparazione"
VK = list(VALV)
BANDS = [(18, 29)] + [(a, a + 4) for a in range(30, 80, 5)]

# ------------------------------------------------------------------ a) PATOLOGIA
TAB = {"IAO": ("AORTICA", "insufficienza"), "SAO": ("AORTICA", "stenosi"), "SIAO": ("AORTICA", "stenoinsufficienza"),
       "PAO": ("AORTICA", "non specificata"), "IM": ("MITRALICA", "insufficienza"), "SM": ("MITRALICA", "stenosi"),
       "SIM": ("MITRALICA", "stenoinsufficienza"), "PM": ("MITRALICA", "non specificata"),
       "IT": ("TRICUSPIDALE", "insufficienza"), "IP": ("POLMONARE", "insufficienza"), "PP": ("POLMONARE", "non specificata")}
LES = {"I": "insufficienza", "S": "stenosi", "SI": "stenoinsufficienza", "S/I": "stenoinsufficienza", "P": "non specificata"}
VAL = {"AO": "AORTICA", "A": "AORTICA", "M": "MITRALICA", "T": "TRICUSPIDALE", "TR": "TRICUSPIDALE", "P": "POLMONARE"}
RX = re.compile(r"^(S/I|SI|I|S|P)(AO|TR|A|M|T|P)$")
# sostituzioni di testo intero (dopo maiuscole e rimozione degli spazi), decisioni a.3 e precisazioni del 15/11
SOST = [("HOMOGRAFT-A", "PAO"), ("AUTOGRAFT-A", "PAO"), ("HOMOGRAFT-P", "HOMOGRAFTP"),
        ("STENO-INSUFFAORTICA", "SIAO"), ("IM(ENDOCARDITE)", "IM")]
QUALIF = {"IAOLIEVE": "IAO", "IAOREDO": "IAO", "IPAO": "PAO"}
AMBIGUE = {"PAP"}


def tok(t):
    t = QUALIF.get(t, t)
    if t in AMBIGUE:
        return None
    if t in TAB:
        return TAB[t]
    m = RX.match(t)
    return (VAL[m.group(2)], LES[m.group(1)]) if m else None


def parse_pat(x):
    """-> (dict valvola -> lesione, None) oppure (None, motivo di esclusione); terzo elemento: token ignorati."""
    s = x.upper().replace(" ", "").replace("\n", "")
    for a, b in SOST:
        s = s.replace(a, b)
    toks = [t for t in re.split(r"[+,\-]", s) if t != ""]
    if not toks:
        return None, "PATOLOGIA vuota", []
    les, ign = {}, []
    for t in toks:
        v = tok(t)
        if v is None:
            ign.append(t)
            continue
        les.setdefault(v[0], set()).add(v[1])
    if not les:
        motivo = ("PATOLOGIA = 0" if toks == ["0"] else "PATOLOGIA = ENDOCARDITE" if toks == ["ENDOCARDITE"]
                  else "PATOLOGIA = HOMOGRAFT-P" if toks == ["HOMOGRAFTP"] else "PATOLOGIA sigla ambigua" if toks[0] in AMBIGUE
                  else "PATOLOGIA testo libero non riconducibile a una sigla")
        return None, motivo, ign
    out = {}
    for v, s_ in les.items():
        if len(s_) == 1:
            out[v] = next(iter(s_))
        elif "non specificata" in s_:
            return None, f"PATOLOGIA protesi e lesione sulla stessa valvola ({v}): non prevista", ign
        else:
            out[v] = "stenoinsufficienza"                       # a.4
    return out, None, ign


# ------------------------------------------------------------------ b) NEOPLASIA, PREGRESSAPROTESI
SI_V, NO_V = {"SI", "Si", "si", "sì", "Sì"}, {"NO", "No", "no"}
NEO_EXTRA = {  # neoplasia nominata -> 1; incerti, numerici fuori dominio, benigne/premaligne (15/11) -> 0
    "1 ematologica": 1, "non escludibile": 0, "Poliposi colon": 0, "Ca prostata": 1, "Ca colon": 1, "Ca  colon": 1,
    "Leucemia": 1, "-": 0, "1 (prostata, trattato)": 1, "1 (ependimoma cerebellare sott": 1,
    "amartoma polmonare destro": 0, "k tiroide pregresso": 1, "Gammapatia monoclonale": 0, "Ca polmone": 1,
    "Ca utero": 1, "Ca epatico": 1, "1 MENINGIOMA": 1, "Si Ca Colon": 1,
    "Ca colon, ca papillifero tiroide, linfoma di Hodgkin": 1, "Ca pene": 1, "k rene": 1,
    "Ca colon con carcinosi peritoneale": 1, "Mieloma multiplo": 1, "Sindrome mielodisplatica": 1,
    "ADENOK PROSTATICO, ADENOMA PARATIROIDEO": 1, "9": 0, "10": 0, "12": 0}


def neo(x):
    if x == "1" or x in SI_V:
        return 1
    if x == "0" or x in NO_V or x == "":
        return 0
    return NEO_EXTRA[x]


B, M, NS, NE = "biologica", "meccanica", "non specificato", "nessuna"
PROT_EXTRA = {
    "1": NS, "bioprotes": B, "Anello": NS, "SVAO": NS, "SOST PROT": NS, "protesi a": NS, "aortica C": NS, "H": B,
    "mitralica": NS, "protesi m": NS, "aortica S": NS, "aortica B": B, "protesi t": NS, "m": M, "missing": NE,
    "SPAo CE P": B, "SVAO+SVM": NS, "protesi v": NS, "o": NE, "Bentall m": NS, "PROT M": NS, "SPM (CE P": B,
    "SVAO+SVM+": NS, "SAA": NS, "aortica T": NS, "Bentall": NS, "SPAo MEDT": NS, "Biocondui": B, "Mosaic 29": B,
    "M + Homograft": NS, "SI valvul": NS, "St Jude 2": NS, "Plastica valvolare aortica": NE, "Homograft": B,
    "SVM, SVAO": NS, "SVAO CE M": B, "1989 prot": NS, "2001 prot": NS, "SVAO con": NS, "AUTOGRAFT": B,
    "angel shi": NE, "ANELLO FB": NS, "SPAO+SPT": NS, "1 (aortic": NS, "aortica M": M, "aortica L": NS,
    "Vascolare": NS, "SOST RADI": NS, "SPAo (CEP": B, "aortica m": M, "SPAo+TUBO": NS, "B e M": NS, "NESSUNA": NE,
    "Ozaki": NE, "Anuloplastica subcommissurale + AO ASC": NE, "PLA": NE, "pregressa Magna Ease": B,
    "pregr SJM supra 23": NS, "pregre cosgrove 32": NS, "pregr SJM mecc 29 Mitr": M, "preg SJM epic 27 Mitr": B,
    "pregr CE 31 Mitr": B, "PLM": NE, "pregr Mitroflow Sorin 25 Ao": B,
    "preg bioprotesi St Jude Epic n° 29 mitralica e \nMitroflow 25 Ao.": B, "preg svm st jude 29": NS,
    "bioprotesi ao non precisata": B, "preg svao biol non precisata": B, "preg svao st jude trifecta 21": B,
    "preg svm biopr non precisata": B, "preg svao perimount 23": B, "svm protesi st jude 29": NS,
    "SVAO PERIMOUNT 19": B, "SVM INALTRA SEDE MANCA ATTO": NS, "PREG tavi sapient": B,
    "Preg svao st jude trifecta 23": B, "preg svao ce 29 2006": B, "?": NE, "TAVI Edwards Ultra 26": B}


def prot(x):
    """x: valore già senza spazi esterni (eccetto lo "\n" interno, come nel file)."""
    if x in ("B", "M", "U"):
        return {"B": B, "M": M, "U": "U (non decodificato)"}[x]
    if x in SI_V:
        return NS
    if x == "0" or x in NO_V or x == "":
        return NE
    return PROT_EXTRA[x]


# ------------------------------------------------------------------ d) altre colonne
def eta_fascia(e):
    if e >= 80:
        return "80+"
    return next(f"{a}-{b}" for a, b in BANDS if a <= e < b + 1)


def num(s):
    return pd.to_numeric(s.str.replace(",", "."), errors="coerce")


def armonizza():
    raw = pd.read_excel(INPUT / "SALSANO.xlsx", "analisi2", dtype=str, keep_default_na=False)
    raw.insert(0, "PAZ_ID", np.arange(1, len(raw) + 1))
    d = raw.copy()
    for c in d.columns:
        if c != "PAZ_ID":
            d[c] = d[c].str.strip()
    sp = pd.read_csv(PREP / "split_pazienti.csv").set_index("PAZ_ID")
    d = d[d.PAZ_ID.isin(sp.index)].set_index("PAZ_ID", drop=False)       # coorte 6c (senza SANDON e senza esito mancante)
    d["GRUPPO"] = sp.loc[d.index, "GRUPPO"]
    gc = pd.read_csv(F_GCUR, nrows=5)
    cols = [c for c in gc.columns if c not in G_TECH]

    # esclusioni
    eta = num(d.ETA)
    pat = d.PATOLOGIADERIVATADALLENDOCARDITE.map(parse_pat)
    motivo = pd.Series("", index=d.index)
    motivo[eta.isna()] = "ETA mancante"
    motivo[(motivo == "") & (eta < 18)] = "ETA < 18"
    pm = pat.map(lambda p: p[1] or "")
    motivo[(motivo == "") & (pm != "")] = pm[(motivo == "") & (pm != "")]
    escl = pd.DataFrame({"PAZ_ID": d.PAZ_ID, "GRUPPO": d.GRUPPO, "motivo": motivo,
                         "PATOLOGIA": d.PATOLOGIADERIVATADALLENDOCARDITE, "ETA": d.ETA})
    escl = escl[escl.motivo != ""]
    ok = motivo == ""
    d, pat, eta = d[ok].copy(), pat[ok], eta[ok]

    h = pd.DataFrame(index=d.index)
    h["PAZ_ID"] = d.PAZ_ID
    h["ETA_FASCIA"] = eta.map(eta_fascia)
    binc = [c for c in cols if c not in {"PAZ_ID", "ETA_FASCIA", "FE", "LOGISTIC_EUROSCORE", "NUMERODIREDO", "ACCESSO",
                                         "DECESSO_EARLY", "TIPO_PREGRESSAPROTESI_DER", "NEOPLASIA_DER",
                                         "PREGRESSAPROTESI_DER", "SEDE_IE", "N_VALVOLE_COINVOLTE", "IE_MULTIVALVOLARE"}
            and not c.startswith(("LESIONE_", "IE_", "PROTESI_"))]
    for c in binc:
        h[c] = (d[c] == "1").astype(int)                              # d: vuoto e valori diversi da 0/1 -> 0
    fe = num(d.FE)
    h["FE"] = fe.where((fe >= 5) & (fe <= 90))
    le = num(d.LOGISTIC_EUROSCORE)                                    # "missing" -> NaN
    h["LOGISTIC_EUROSCORE"] = le.where((le > 0) & (le <= 100))
    nr = pd.to_numeric(d.NUMERODIREDO, errors="coerce")
    nr = nr.where(nr.isna(), nr.clip(upper=3))
    nr = nr.where(nr.notna(), np.where(h.REDOSI_NO == 1, 1, 0))       # decisione PI 15/11
    h["NUMERODIREDO"] = nr.astype(int)
    acc = d.ACCESSO.map(lambda x: x if x in ("0", "1", "2") else "1" if re.match(r"^1\s*\(", x) else
                        "PERCUTANEO" if x == "PERCUTANEO" else "non riportato")
    h["ACCESSO"] = acc
    h["NEOPLASIA_DER"] = d.NEOPLASIA.map(neo).astype(int)
    for v in VK:
        h[f"LESIONE_{v}"] = pat.map(lambda p: p[0].get(v, "nessuna"))
    tipo = d.PREGRESSAPROTESI.map(prot)
    anyprot = (h[[f"LESIONE_{v}" for v in VK]] == "non specificata").any(axis=1)
    regola_c = (d.PREGRESSAPROTESI == "") & anyprot
    tipo[regola_c] = NS                                               # c: regola del curato SANDON
    h["TIPO_PREGRESSAPROTESI_DER"] = tipo
    h["DECESSO_EARLY"] = d.DECESSO_EARLY.astype(int)
    for v in VK:
        h[f"IE_{v}"] = (h[f"LESIONE_{v}"] != "nessuna").astype(int)
        h[f"PROTESI_{v}_TESTUALE"] = (h[f"LESIONE_{v}"] == "non specificata").astype(int)
    h["PREGRESSAPROTESI_DER"] = (h.TIPO_PREGRESSAPROTESI_DER != "nessuna").astype(int)
    h = derive_valves(h)
    h = h[cols]
    h.insert(len(cols), "GRUPPO", d.GRUPPO)

    # tabelle di conversione finali (valore originale -> valore armonizzato, frequenze, nessun esito)
    conv = []
    for x, n in d.PATOLOGIADERIVATADALLENDOCARDITE.value_counts().items():
        p = parse_pat(x)
        conv.append(dict(colonna="PATOLOGIADERIVATADALLENDOCARDITE", valore=x, frequenza=int(n),
                         convertito="; ".join(f"{v}={l}" for v, l in sorted(p[0].items())),
                         token_ignorati=", ".join(p[2])))
    for x, n in escl.groupby("PATOLOGIA").size().items():
        if parse_pat(x)[0] is None:
            conv.append(dict(colonna="PATOLOGIADERIVATADALLENDOCARDITE", valore=x, frequenza=int(n),
                             convertito="ESCLUSO: " + parse_pat(x)[1], token_ignorati=""))
    for col, fn in [("NEOPLASIA", neo), ("PREGRESSAPROTESI", prot)]:
        for x, n in d[col].value_counts().items():
            extra = " (regola c: non specificato se vuoto con sigla di protesi, %d pazienti)" % int(regola_c.sum()) \
                if col == "PREGRESSAPROTESI" and x == "" else ""
            conv.append(dict(colonna=col, valore=x, frequenza=int(n), convertito=str(fn(x)) + extra, token_ignorati=""))
    for x, n in d.ACCESSO.value_counts().items():
        conv.append(dict(colonna="ACCESSO", valore=x, frequenza=int(n), convertito=acc[d.ACCESSO == x].iloc[0],
                         token_ignorati=""))
    for x, n in d.NUMERODIREDO.value_counts().items():
        conv.append(dict(colonna="NUMERODIREDO", valore=x, frequenza=int(n),
                         convertito="0 se REDOSI_NO=0, 1 se REDOSI_NO=1" if x == "" else str(min(int(x), 3)),
                         token_ignorati=""))
    for c in binc:
        for x, n in d[c].value_counts().items():
            if x not in ("0", "1"):
                conv.append(dict(colonna=c, valore=x, frequenza=int(n), convertito="0", token_ignorati=""))
    info = dict(fe_mancanti=int(h.FE.isna().sum()), logistic_mancanti=int(h.LOGISTIC_EUROSCORE.isna().sum()),
                regola_c=int(regola_c.sum()), numerodiredo_vuoto_redo=int((d.NUMERODIREDO.eq("") & (h.REDOSI_NO == 1)).sum()))
    return h, escl, pd.DataFrame(conv), info
