"""FASE 3 (pilota): dati di training (e test) dei bracci per il primo split (ripetizione 1, fold 1).
Imputazione in-fold per il GIROC (sezione 6). Salva pickle (conserva i tipi: nel grezzo i codici restano stringhe)."""
import pandas as pd
from tima_prep import *

log = get_logger("fase3", "fase3.log")
OUT = ROOT / "02_generazione" / "pilota"
OUT.mkdir(parents=True, exist_ok=True)
REP, FOLD = 1, 1
SEED_IMP = SEED + 1     # seed dell'imputazione per lo split r1f1 (registrato)

for coorte in ["covid", "giroc"]:
    f = pd.read_csv(ROOT / "01_fold" / f"fold_{coorte}.csv")
    s = f[f.ripetizione == REP]
    te, tr = s[s.fold == FOLD].PAZ_ID.values, s[s.fold != FOLD].PAZ_ID.values
    assert not set(te) & set(tr)
    log.info(f"pilota {coorte} r{REP}f{FOLD}: train {len(tr)}, test {len(te)}")
    if coorte == "covid":
        a, b = covid_fold(tr, te)
        for br in ["G0", "G1"]:
            a.to_pickle(OUT / f"train_{br}.pkl"); b.to_pickle(OUT / f"test_{br}.pkl")
    else:
        a, b = giroc_cur_fold(tr, te, SEED_IMP)
        for br in ["G-cur", "G-TIMA"]:
            a.to_pickle(OUT / f"train_{br}.pkl"); b.to_pickle(OUT / f"test_{br}.pkl")
        log.info(f"G-cur/G-TIMA: imputazione MICE in-fold seed {SEED_IMP}; EuroSCORE imputati train "
                 f"{int(a.EUROSCORE_IMPUTATO.sum())}, test {int(b.EUROSCORE_IMPUTATO.sum())}")
        a, b = giroc_raw_fold(tr, te, SEED_IMP)
        a.to_pickle(OUT / "train_G-raw.pkl"); b.to_pickle(OUT / "test_G-raw.pkl")
        log.info(f"G-raw: imputazione MICE in-fold seed {SEED_IMP} su {GRAW_CONT}")
    eventi = int(a[OUTCOME[coorte]].sum())
    log.info(f"{coorte}: eventi train {eventi}, test {int(b[OUTCOME[coorte]].sum())}")
log.info("fase3_prep completata")
