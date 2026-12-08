"""FASE 1: setup e controlli. Si ferma (exit 1) al primo controllo fallito."""
import json
import platform
import sys

import pandas as pd
import torch

from tima_common import *  # noqa

log = get_logger("fase1", "fase1.log")
esito = {}


def stop(msg):
    log.error("STOP: " + msg)
    sys.exit(1)


log.info("=== FASE 1 SETUP ===")
log.info(f"python {platform.python_version()} | torch {torch.__version__} | CUDA build {torch.version.cuda}")
log.info(f"core totali {os.cpu_count()} | limite CPU per processo {N_CORES_MAX}")

# GPU
if not torch.cuda.is_available():
    stop("torch.cuda.is_available() = False")
gpu = torch.cuda.get_device_name(0)
log.info(f"GPU: {gpu} | VRAM {torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB")
if "5070" not in gpu:
    stop(f"GPU attesa RTX 5070, trovata {gpu}")
x = torch.randn(1000, 1000, device="cuda")
assert torch.isfinite(x @ x).all().item()
esito["gpu"] = gpu

# SHA256
attesi = {}
for line in open(F_SUMS):
    if line.strip():
        h, n = line.split()
        attesi[n.lstrip("*")] = h
for n, h in attesi.items():
    got = sha256(INPUT / n)
    log.info(f"SHA256 {n}: {'OK' if got == h else 'MISMATCH'} ({got})")
    if got != h:
        stop(f"SHA256 non corrispondente per {n}")
esito["sha256"] = "3/3 OK"

# N ed eventi
cov = load_covid()
gc = load_giroc_cur()
gr = load_giroc_raw_strings()
log.info(f"COVID: N={len(cov)} eventi={int(cov.Death.sum())}")
log.info(f"GIROC curato: N={len(gc)} eventi={int(gc.DECESSO_EARLY.sum())} mancanti={int(gc.isna().sum().sum())}")
gr_id = gr.PAZ_ID.str.strip().astype(int)
excl = gr[gr_id.isin(GRAW_EXCLUDED)]
log.info(f"GIROC grezzo: righe={len(gr)}; esclusi PAZ_ID {GRAW_EXCLUDED}: trovati {len(excl)}, "
         f"DECESSO_EARLY={list(excl.DECESSO_EARLY.str.strip())}")
gr2 = gr[~gr_id.isin(GRAW_EXCLUDED)]
ev_raw = int(gr2.DECESSO_EARLY.str.strip().astype(int).sum())
log.info(f"GIROC grezzo dopo esclusione: N={len(gr2)} eventi={ev_raw}")
same_ids = set(gr2.PAZ_ID.str.strip().astype(int)) == set(gc.PAZ_ID) and len(gc.PAZ_ID.unique()) == len(gc)
same_y = (gr2.assign(P=gr2.PAZ_ID.str.strip().astype(int)).set_index("P").DECESSO_EARLY.str.strip().astype(int)
          .sort_index().equals(gc.set_index("PAZ_ID").DECESSO_EARLY.sort_index()))
log.info(f"PAZ_ID grezzo == curato: {same_ids}; outcome identico per PAZ_ID: {same_y}")
checks = [(len(cov), 238), (int(cov.Death.sum()), 30), (len(gc), 303), (int(gc.DECESSO_EARLY.sum()), 38),
          (len(gr), 305), (len(excl), 2), (len(gr2), 303), (ev_raw, 38)]
if any(a != b for a, b in checks) or not same_ids or not same_y or cov.PAZ_ID.duplicated().any():
    stop(f"N/eventi/PAZ_ID non attesi: {checks}, ids={same_ids}, y={same_y}")
esito["N_eventi"] = "COVID 238/30; GIROC curato 303/38; grezzo 305 -> 303/38, PAZ_ID e outcome identici"

# Constraint sui reali
rc, _ = summarize_rules(covid_rules(cov))
log.info(f"Violazioni COVID reali: {rc}")
rg, _ = summarize_rules(giroc_rules(gc, giroc_allowed_cats(gc)))
log.info(f"Violazioni GIROC curato reali: {rg}")
esito["violazioni_covid"] = rc
esito["violazioni_giroc"] = rg
if rc["ANY"] or rg["ANY"]:
    stop("constraint violati nei dati reali")

# Correzioni del PI presenti nel curato, assenti nel grezzo (solo verifica)
g106 = gc.set_index("PAZ_ID").loc[[], ["REDOSI_NO", "NUMERODIREDO", "irc", "DIALISI"]]
r106 = gr2.assign(P=gr2.PAZ_ID.astype(int)).set_index("P").loc[[], ["REDOSI_NO", "NUMERODIREDO", "irc", "DIALISI"]]
log.info(f"Correzioni PI nel curato:\n{g106}\nstessi pazienti nel grezzo (invariato):\n{r106}")

json.dump(esito, open(ROOT / "logs" / "fase1_esito.json", "w"), indent=1, default=str)
log.info("FASE 1 COMPLETATA: tutti i controlli superati")
