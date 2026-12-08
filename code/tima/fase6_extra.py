"""FASE 6, analisi aggiuntive richieste dal PI (9/11/2026, sera). Sola lettura dei risultati delle fasi 4 e 6.
  t8_prevalenza_decessi.csv  prevalenza dei decessi nei sintetici (coorte, braccio, generatore, tipo, dimensione;
                             media, min, max sui file) e nei reali di training degli stessi split.
  t9_rifiuto_per_outcome.csv tasso di rifiuto separato per deceduti / sopravvissuti nei bracci con constraint (G1, G-TIMA).
  t9b_rifiuto_per_regola_outcome.csv   per regola: % di estrazioni che la violano fra deceduti e fra sopravvissuti,
                             e quota dei deceduti rifiutati che la violano.
  La fase 4 non ha salvato le estrazioni grezze né il rifiuto per outcome: le estrazioni sono RIGENERATE dai modelli
  salvati (model.pkl, stessi modelli addestrati) con un seed dedicato, applicando le stesse regole e lo stesso ordine
  (G-TIMA: derivazione delle valvole prima delle regole). Il tasso di rifiuto complessivo così ottenuto è confrontato
  con quello registrato in fase 4 (controllo). Seed primario; N_DRAW estrazioni per modello.
Uso: TIMA_THREADS=1 python fase6_extra.py"""
import json
import random

from fase4_job import *   # regole, ENFORCED, derive_valves, limiti di thread
from sdv.utils import load_synthesizer

G4 = ROOT / "02_generazione"
OUT = ROOT / "04_predizione" / "riepilogo_fase6"
OUT.mkdir(exist_ok=True)
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}
N_DRAW = 20000

# ------------------------------------------------------------------ 1. prevalenza dei decessi
rows = []
for gen in ["CTGAN", "GC", "TVAE"]:
    for arm, coorte in COORTE.items():
        outc = OUTCOME[coorte]
        for d in sorted((G4 / gen / arm).glob("r*f*_s*")):
            j = json.load(open(d / "done.json"))
            real = pd.read_pickle(G4 / "dati_fold" / f"{coorte}_r{j['r']}f{j['f']}" / f"train_{arm}.pkl")
            for m in MULTS:
                s = pd.read_pickle(d / f"syn_{m}x.pkl")
                y = pd.to_numeric(s[outc])
                rows.append(dict(coorte=coorte, braccio=arm, gen=gen, tipo="primario" if j["seed"] == SEED else "sensibilità seed",
                                 dim=f"{m}x", r=j["r"], f=j["f"], seed=j["seed"], n_sint=len(s), decessi_sint=int(y.sum()),
                                 prev_sint=100 * y.mean(), prev_reale_train=100 * real[outc].mean()))
P = pd.DataFrame(rows)
P.to_csv(OUT / "t8_prevalenza_decessi_per_file.csv", index=False)
g = P.groupby(["coorte", "braccio", "gen", "tipo", "dim"])
T8 = g.agg(file=("prev_sint", "size"), prev_sint_media=("prev_sint", "mean"), prev_sint_min=("prev_sint", "min"),
           prev_sint_max=("prev_sint", "max"), prev_reale_media=("prev_reale_train", "mean"),
           prev_reale_min=("prev_reale_train", "min"), prev_reale_max=("prev_reale_train", "max"),
           file_meno_10_decessi=("decessi_sint", lambda x: int((x < 10).sum()))).reset_index()
T8["rapporto_sint_reale"] = T8.prev_sint_media / T8.prev_reale_media
T8.to_csv(OUT / "t8_prevalenza_decessi.csv", index=False)
print(T8[T8.tipo == "primario"].round(2).to_string(index=False), flush=True)

# ------------------------------------------------------------------ 2. rifiuto per outcome (bracci con constraint)
rec, rule_rows = [], []
for gen in ["CTGAN", "GC", "TVAE"]:
    for arm in ["G1", "G-TIMA"]:
        coorte, outc, enf = COORTE[arm], OUTCOME[COORTE[arm]], ENFORCED[arm]
        for d in sorted((G4 / gen / arm).glob(f"r*f*_s{SEED}")):
            j = json.load(open(d / "done.json"))
            train = pd.read_pickle(G4 / "dati_fold" / f"{coorte}_r{j['r']}f{j['f']}" / f"train_{arm}.pkl")
            syn = load_synthesizer(str(d / "model.pkl"))
            sd = SEED + 7000 + 100 * j["r"] + j["f"]
            random.seed(sd); np.random.seed(sd); torch.manual_seed(sd); torch.cuda.manual_seed_all(sd)
            b = syn.sample(N_DRAW)
            b = b["t"] if isinstance(b, dict) else b
            if arm == "G-TIMA":
                b = derive_valves(b)[train.columns]
            b = b.reset_index(drop=True)
            rr = rules_of(arm, b, train)
            V = pd.concat([rr[k].rename(k) for k in enf], axis=1).fillna(False).astype(bool)
            rej = V.any(axis=1).values
            y = pd.to_numeric(b[outc], errors="coerce").fillna(-1).values
            dec, sop = y == 1, y == 0
            rec.append(dict(gen=gen, braccio=arm, r=j["r"], f=j["f"], estrazioni=len(b),
                            prev_estrazioni=100 * dec.mean(), prev_accettati=100 * dec[~rej].mean() if (~rej).any() else np.nan,
                            prev_reale_train=100 * train[outc].mean(),
                            decessi_estratti=int(dec.sum()), sopravv_estratti=int(sop.sum()),
                            rifiuto_tot=100 * rej.mean(), rifiuto_tot_fase4=j["tasso_rifiuto_pct"],
                            rifiuto_deceduti=100 * rej[dec].mean() if dec.any() else np.nan,
                            rifiuto_sopravvissuti=100 * rej[sop].mean() if sop.any() else np.nan,
                            rej_dec_n=int(rej[dec].sum()), rej_sop_n=int(rej[sop].sum())))
            for k in enf:
                v = V[k].values
                rule_rows.append(dict(gen=gen, braccio=arm, r=j["r"], f=j["f"], regola=k,
                                      viol_dec_n=int(v[dec].sum()), dec_n=int(dec.sum()),
                                      viol_sop_n=int(v[sop].sum()), sop_n=int(sop.sum()),
                                      rej_dec_n=int(rej[dec].sum())))
        print("rifiuto per outcome:", gen, flush=True)
R = pd.DataFrame(rec)
R.to_csv(OUT / "t9_rifiuto_per_outcome_per_modello.csv", index=False)
agg = []
for (gen, arm), x in R.groupby(["gen", "braccio"]):
    agg.append(dict(gen=gen, braccio=arm, modelli=len(x), estrazioni=int(x.estrazioni.sum()),
                    prev_reale_train=x.prev_reale_train.mean(), prev_estrazioni=x.prev_estrazioni.mean(),
                    prev_accettati=x.prev_accettati.mean(),
                    rifiuto_tot=100 * (x.rej_dec_n.sum() + x.rej_sop_n.sum()) / (x.decessi_estratti.sum() + x.sopravv_estratti.sum()),
                    rifiuto_tot_fase4_media=x.rifiuto_tot_fase4.mean(),
                    rifiuto_deceduti=100 * x.rej_dec_n.sum() / x.decessi_estratti.sum() if x.decessi_estratti.sum() else np.nan,
                    rifiuto_deceduti_min=x.rifiuto_deceduti.min(), rifiuto_deceduti_max=x.rifiuto_deceduti.max(),
                    rifiuto_sopravvissuti=100 * x.rej_sop_n.sum() / x.sopravv_estratti.sum(),
                    rifiuto_sopravv_min=x.rifiuto_sopravvissuti.min(), rifiuto_sopravv_max=x.rifiuto_sopravvissuti.max(),
                    modelli_rifiuto_dec_maggiore=int((x.rifiuto_deceduti > x.rifiuto_sopravvissuti).sum())))
T9 = pd.DataFrame(agg)
T9.to_csv(OUT / "t9_rifiuto_per_outcome.csv", index=False)
RR = pd.DataFrame(rule_rows).groupby(["gen", "braccio", "regola"]).sum(numeric_only=True).reset_index()
RR["viol_deceduti_pct"] = 100 * RR.viol_dec_n / RR.dec_n
RR["viol_sopravv_pct"] = 100 * RR.viol_sop_n / RR.sop_n
RR["rapporto_dec_sop"] = RR.viol_deceduti_pct / RR.viol_sopravv_pct
RR["quota_dei_deceduti_rifiutati_pct"] = 100 * RR.viol_dec_n / RR.rej_dec_n
RR.drop(columns=["r", "f"]).to_csv(OUT / "t9b_rifiuto_per_regola_outcome.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 40)
print(T9.round(2).to_string(index=False))
print(RR.drop(columns=["r", "f"]).round(2).to_string(index=False))
