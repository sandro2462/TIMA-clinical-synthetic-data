"""FASE 6c, preparazione (sezione 7): prova breve e misura dei tempi di UN addestramento CTGAN di M0.
SOLO TECNICA. Tabella provvisoria dello sviluppo (3659 righe, 49 colonne di base come G-base-TIMA): l'armonizzazione non è
ancora decisa dal PI, quindi i valori non coperti dall'addendum restano come stringhe (vuoto = categoria), i codici di
PATOLOGIA non in tabella diventano "DA_DECIDERE", FE e LOGISTIC_EUROSCORE restano con i mancanti (gestiti da SDV).
Il modello e il campione non si usano per nessuna analisi e non si guarda nessuna metrica: si registrano solo i tempi.
Uso: TIMA_THREADS=2 python fase6c_tempi.py EPOCHE   (output in 02_generazione/_test/fase6c/tempi_EPOCHE/)"""
import random
import sys
import time

from fase4_job import *          # torch, CTGANSynthesizer, make_metadata, atomic_json, eta_centro
import fase6c_prep_lib as L

EPOCHS = int(sys.argv[1])
SEED6C = 20261113
od = ROOT / "02_generazione" / "_test" / "fase6c" / f"tempi_{EPOCHS}"
od.mkdir(parents=True, exist_ok=True)
dev = L.provisional_dev()
md = make_metadata(dev, ["FE", "LOGISTIC_EUROSCORE"])
random.seed(SEED6C); np.random.seed(SEED6C); torch.manual_seed(SEED6C); torch.cuda.manual_seed_all(SEED6C)
syn = CTGANSynthesizer(md, epochs=EPOCHS, batch_size=240, enable_gpu=True, verbose=False)
t0 = time.time()
syn.fit({"t": dev})
t_fit = time.time() - t0
t1 = time.time()
s = syn.sample(10 * len(dev))["t"]
t_samp = time.time() - t1
assert list(s.columns) == list(dev.columns) and len(s) == 10 * len(dev)
atomic_json(dict(epoche=EPOCHS, righe=len(dev), colonne_apprese=dev.shape[1] - 1, batch=240,
                 passi_per_epoca=int(np.ceil(len(dev) / 240)), t_fit_s=round(t_fit, 1), t_campione_10x_s=round(t_samp, 1),
                 threads=int(os.environ["OMP_NUM_THREADS"]), gpu=torch.cuda.get_device_name(0)), od / "done.json")
print(open(od / "done.json").read())
