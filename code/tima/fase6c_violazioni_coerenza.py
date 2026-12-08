"""Conteggio descrittivo (richiesta PI 6/12/2026): % di righe M0 5x della 6c con >= 1 violazione di coerenza
(strutturali G1-G5, G9; cliniche G6-G8, G10-G14), esclusa A. Regole e riferimento come in fase6c_job (sviluppo reale).
Nessun uso dell'esito. Verifica: i conteggi per regola devono coincidere con done.json."""
import json
from fase6c_job import *

STR = ["G1", "G2", "G3", "G4", "G5", "G9"]
CLI = ["G6", "G7", "G8", "G10", "G11", "G12", "G13", "G14"]
dev = pd.read_pickle(DATI / "sviluppo.pkl").reset_index(drop=True)
rows = []
for s in SEEDS:
    d = gdir("M0", s)
    syn = pd.read_pickle(d / "syn_5x.pkl").reset_index(drop=True)
    V = viol(syn, dev)
    dj = json.load(open(d / "done.json"))
    assert {k: int(V[k].sum()) for k in V.columns} == dj["violazioni_5x_nonfiltrato"], s
    assert int(V.any(axis=1).sum()) == dj["violazioni_5x_nonfiltrato_qualsiasi"], s
    n = len(V)
    rows.append(dict(seed=s, righe=n, pct_coerenza=100 * V[STR + CLI].any(axis=1).mean(),
                     pct_strutturali=100 * V[STR].any(axis=1).mean(), pct_cliniche=100 * V[CLI].any(axis=1).mean(),
                     pct_con_A=100 * V.any(axis=1).mean()))
t = pd.DataFrame(rows)
out = ROOT / "02_generazione" / "fase6c" / "riepilogo_violazioni_coerenza_M0.csv"
t.to_csv(out, index=False)
pd.set_option("display.width", 200)
print(t.round(1).to_string(index=False))
print(t.drop(columns=["seed", "righe"]).agg(["mean", "min", "max"]).round(1).to_string())
