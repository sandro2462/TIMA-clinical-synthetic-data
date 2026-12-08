"""FASE 6c (ADDENDUM_FASE_6C.md, SHA256 64f5655c...): SOLA PREPARAZIONE della sezione 7, autorizzata dal PI il 13/11/2026.
Nessuna generazione definitiva, nessuna associazione con l'esito. L'esito si usa solo per (a) escludere i pazienti con
DECESSO_EARLY mancante e (b) contare gli eventi per gruppo dello split (addendum, sezione 3).
Fa:
  1. coorte: SALSANO.xlsx, foglio analisi2, senza SANDON e senza DECESSO_EARLY mancante; PAZ_ID = numero di riga nel
     foglio (1..5255; NUMERO e IDpartenza non sono univoci);
  2. split esterno per centro (sezione 3): CENTRO normalizzato con strip; "" e "NA" = centro vuoto, sempre nello
     sviluppo; i 22 centri con nome in ordine alfabetico, poi permutati con numpy.random.default_rng(20261113);
     test = primi centri fino ad almeno 1200 pazienti; se meno di 100 eventi si aggiunge il centro successivo;
  3. armonizzazione automatica delle sole regole scritte nell'addendum (sezione 2.1) e tabella di conversione dei
     codici di PATOLOGIADERIVATADALLENDOCARDITE ricavata dal SANDON (curato contro grezzo, per PAZ_ID);
  4. elenchi per il PI, solo frequenze, senza esito: codici di PATOLOGIA non presenti nella tabella; valori di NEOPLASIA e
     PREGRESSAPROTESI non coperti dalla regola automatica; valori fuori dominio o mancanti nelle altre colonne di base.
Output: 02_generazione/fase6c/preparazione/"""
import collections
import json

from tima_common import *
import numpy as np
import pandas as pd

OUT = ROOT / "02_generazione" / "fase6c" / "preparazione"
OUT.mkdir(parents=True, exist_ok=True)
SEED6C = 20261113
F = INPUT / "SALSANO.xlsx"
VK = list(VALV)
SIG = {"AO": "AORTICA", "M": "MITRALICA", "T": "TRICUSPIDALE", "P": "POLMONARE"}

# ------------------------------------------------------------------ 1. coorte
raw = pd.read_excel(F, "analisi2", dtype=str, keep_default_na=False)
raw.insert(0, "PAZ_ID", np.arange(1, len(raw) + 1))
d = raw.copy()
for c in d.columns:
    if c != "PAZ_ID":
        d[c] = d[c].str.strip()
n_file = len(d)
sandon = d.CENTRO == "SANDON"
miss_y = ~d.DECESSO_EARLY.isin(["0", "1"])
k = d[~sandon & ~miss_y].copy()
k["DECESSO_EARLY"] = k.DECESSO_EARLY.astype(int)
k["CENTRO_VUOTO"] = k.CENTRO.isin(["", "NA"])
coorte = dict(file=str(F.relative_to(ROOT)), sha256=sha256(F), righe_file=n_file, sandon=int(sandon.sum()),
              esito_mancante=int(miss_y.sum()), esito_mancante_non_sandon=int((miss_y & ~sandon).sum()),
              coorte=len(k), eventi=int(k.DECESSO_EARLY.sum()), centro_vuoto=int(k.CENTRO_VUOTO.sum()))

# ------------------------------------------------------------------ 2. split per centro
named = sorted(k.loc[~k.CENTRO_VUOTO, "CENTRO"].unique())
order = list(np.random.default_rng(SEED6C).permutation(named))
cnt = k.groupby("CENTRO").agg(pazienti=("PAZ_ID", "size"), eventi=("DECESSO_EARLY", "sum"))
test, npz, nev = [], 0, 0
for c in order:
    if npz >= 1200 and nev >= 100:
        break
    test.append(c)
    npz += int(cnt.loc[c, "pazienti"]); nev += int(cnt.loc[c, "eventi"])
k["GRUPPO"] = np.where(k.CENTRO.isin(test), "test", "sviluppo")
tab = pd.DataFrame([dict(ordine=i + 1, centro=c, pazienti=int(cnt.loc[c, "pazienti"]), eventi=int(cnt.loc[c, "eventi"]),
                         gruppo="test" if c in test else "sviluppo") for i, c in enumerate(order)])
tab.loc[len(tab)] = dict(ordine=None, centro="(centro vuoto)", pazienti=int(k.CENTRO_VUOTO.sum()),
                         eventi=int(k.loc[k.CENTRO_VUOTO, "DECESSO_EARLY"].sum()), gruppo="sviluppo")
tab.to_csv(OUT / "split_centri.csv", index=False)
grp = k.groupby("GRUPPO").agg(pazienti=("PAZ_ID", "size"), eventi=("DECESSO_EARLY", "sum"),
                              centri=("CENTRO", lambda s: s[~s.isin(["", "NA"])].nunique()))
split = dict(seed=SEED6C, metodo="centri con nome in ordine alfabetico, numpy.random.default_rng(seed).permutation",
             regola="test fino ad almeno 1200 pazienti; se meno di 100 eventi, centro successivo",
             ordine_casuale=order, centri_test=test,
             gruppi={g: {kk: int(v) for kk, v in grp.loc[g].items()} for g in grp.index})
k[["PAZ_ID", "CENTRO", "GRUPPO"]].to_csv(OUT / "split_pazienti.csv", index=False)

# ------------------------------------------------------------------ 3. tabella di conversione dal SANDON
gr = load_giroc_raw_strings().apply(lambda s: s.str.strip())
gc = pd.read_csv(F_GCUR, dtype=str, keep_default_na=False)
m = gr.merge(gc, on="PAZ_ID", suffixes=("_r", ""))
tok_tab = {}
for _, row in m.iterrows():
    toks = [t.strip() for t in row.PATOLOGIADERIVATADALLENDOCARDITE.split("+")]
    for t in toks:
        v = next(SIG[s] for s in sorted(SIG, key=len, reverse=True) if t.endswith(s))
        les = row[f"LESIONE_{v}"]
        tok_tab.setdefault(t, set()).add((v, les))
assert all(len(s) == 1 for s in tok_tab.values()), "tabella SANDON non deterministica"
tok_tab = {t: next(iter(s)) for t, s in tok_tab.items()}
pd.DataFrame([dict(codice=t, valvola=v, lesione=l, origine="SANDON curato vs grezzo") for t, (v, l) in sorted(tok_tab.items())]
             ).to_csv(OUT / "tabella_conversione_patologia_SANDON.csv", index=False)


def parse_pat(x):
    """codice -> dict valvola -> lesione, oppure motivo per cui non è convertibile con la tabella."""
    toks = [t.strip() for t in x.split("+")]
    unk = [t for t in toks if t not in tok_tab]
    if unk:
        return None, "token non in tabella: " + ", ".join(repr(t) for t in unk)
    les = {}
    for t in toks:
        v, l = tok_tab[t]
        if v in les:
            return None, f"valvola {v} con due codici ({les[v]} e {l})"
        les[v] = l
    return les, None


pat = k.PATOLOGIADERIVATADALLENDOCARDITE.map(parse_pat)
k["PAT_OK"] = pat.map(lambda x: x[0] is not None)
nm = k.loc[~k.PAT_OK].groupby("PATOLOGIADERIVATADALLENDOCARDITE").agg(
    frequenza=("PAZ_ID", "size"), sviluppo=("GRUPPO", lambda s: (s == "sviluppo").sum()),
    test=("GRUPPO", lambda s: (s == "test").sum())).reset_index()
nm["motivo"] = nm.PATOLOGIADERIVATADALLENDOCARDITE.map(lambda x: parse_pat(x)[1])
nm = nm.sort_values(["frequenza", "PATOLOGIADERIVATADALLENDOCARDITE"], ascending=[False, True])
nm.to_csv(OUT / "codici_patologia_non_mappati.csv", index=False)
tokc = collections.Counter(t.strip() for x in k.loc[~k.PAT_OK, "PATOLOGIADERIVATADALLENDOCARDITE"] for t in x.split("+"))
pd.DataFrame([dict(token=t, frequenza=n, in_tabella=t in tok_tab) for t, n in tokc.most_common()]
             ).to_csv(OUT / "token_patologia_non_mappati.csv", index=False)

# ------------------------------------------------------------------ 3b. NEOPLASIA e PREGRESSAPROTESI (regola dell'addendum)
SI_V, NO_V = {"1", "SI", "Si", "si", "sì", "Sì", "SÌ"}, {"0", "NO", "No", "no"}


def neo(x):
    return 1 if x in SI_V else 0 if x in NO_V or x == "" else None


def prot(x):
    return {"B": "biologica", "M": "meccanica", "U": "U (non decodificato)"}.get(x) or \
        ("non specificato" if x in SI_V - {"1"} else "nessuna" if x in NO_V - {"1"} or x == "" else None)


rows = []
for col, fn in [("NEOPLASIA", neo), ("PREGRESSAPROTESI", prot)]:
    for v, n in k[col].value_counts().items():
        rows.append(dict(colonna=col, valore=v, frequenza=int(n), convertito=fn(v),
                         stato="regola automatica" if fn(v) is not None else "DA DECIDERE"))
pd.DataFrame(rows).to_csv(OUT / "neoplasia_pregressaprotesi_valori.csv", index=False)

# ------------------------------------------------------------------ 4. altre colonne di base: dominio e mancanti
base = [c for c in gc.columns if c not in [f"IE_{v}" for v in VK] + [f"PROTESI_{v}_TESTUALE" for v in VK]
        + ["N_VALVOLE_COINVOLTE", "IE_MULTIVALVOLARE", "SEDE_IE", "PREGRESSAPROTESI_DER", "EUROSCORE_IMPUTATO",
           "VALVOLE_IMPUTATE"]]
dom = {"NUMERODIREDO": {"0", "1", "2", "3"}, "ACCESSO": {"0", "1", "2"}}
an = []
for c in base:
    if c not in k.columns or c in ("PAZ_ID", "DECESSO_EARLY", "FE", "LOGISTIC_EUROSCORE"):
        continue
    ok = dom.get(c, {"0", "1"})
    for v, n in k[c].value_counts().items():
        if v not in ok:
            an.append(dict(colonna=c, valore=v if v != "" else "(vuoto)", frequenza=int(n),
                           sviluppo=int(((k[c] == v) & (k.GRUPPO == "sviluppo")).sum()),
                           test=int(((k[c] == v) & (k.GRUPPO == "test")).sum())))
for c, lo, hi in [("FE", 10, 80), ("LOGISTIC_EUROSCORE", 0.7, 79), ("ETA", 18, 200)]:
    x = pd.to_numeric(k[c].str.replace(",", "."), errors="coerce")
    for lab, msk in [("(vuoto)", k[c] == ""), ("non numerico", x.isna() & (k[c] != "")),
                     (f"< {lo}", x < lo), (f"> {hi}", x > hi)]:
        if msk.sum():
            an.append(dict(colonna=c, valore=lab, frequenza=int(msk.sum()), sviluppo=int((msk & (k.GRUPPO == "sviluppo")).sum()),
                           test=int((msk & (k.GRUPPO == "test")).sum())))
pd.DataFrame(an).to_csv(OUT / "valori_fuori_dominio_o_mancanti.csv", index=False)

res = dict(coorte=coorte, split=split, codici_non_mappati=dict(pazienti=int((~k.PAT_OK).sum()), codici_distinti=len(nm)),
           colonne_base_curato=len(base), colonne_base_assenti_in_salsano=[c for c in base if c not in k.columns])
json.dump(res, open(OUT / "preparazione.json", "w"), indent=1, ensure_ascii=False, default=int)
print(json.dumps(res, indent=1, ensure_ascii=False, default=int))
print(tab.to_string(index=False))
