"""FASE 3 (pilota): un addestramento CTGAN per (braccio, epoche, seed) sul training dello split r1f1.
Uso: python fase3_job.py BRACCIO EPOCHE SEED TAG
Scrive 02_generazione/pilota/res_<TAG>.json e il sintetico 5x."""
import json
import random
import subprocess
import sys
import time

from tima_prep import *  # imposta per primo i limiti di thread
import torch
from sdv.cag import Inequality
from sdv.evaluation import evaluate_quality
from sdv.single_table import CTGANSynthesizer

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
BR, EP, GSEED, TAG = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
OUT = ROOT / "02_generazione" / "pilota"
log = get_logger("fase3", "fase3.log")
MULT = 5                                     # dimensione primaria del sintetico (5x training)
BATCH = {"covid": 190, "giroc": 240}         # multiplo di 10 (pac=10), <= N di training minimo
MAX_DRAWS = 3_000_000

coorte = "covid" if BR in ("G0", "G1") else "giroc"
train = pd.read_pickle(OUT / f"train_{BR}.pkl")
n_target = MULT * len(train)


def rules_of(d):
    if coorte == "covid":
        return covid_rules(d)
    if BR == "G-raw":
        return raw_rules(d, set(train.ETA_FASCIA))
    r = giroc_rules(d, giroc_allowed_cats(train))
    r.update(cur_extra_rules(d))
    return r


ENFORCED = None          # regole imposte per rifiuto (None = braccio senza constraint)
if BR == "G1":
    ENFORCED = ["A"] + [f"B{i}" for i in range(1, 9)]
elif BR == "G-TIMA":
    ENFORCED = ["A"] + [f"G{i}" for i in range(1, 14)]     # G1, G3, G4 già esatte per costruzione

fit_df = train.drop(columns=G_DERIVED) if BR == "G-TIMA" else train
num = {"covid": COVID_NUM, "giroc": GCUR_NUM}[coorte] if BR != "G-raw" else GRAW_CONT
md = make_metadata(fit_df, num)

random.seed(GSEED); np.random.seed(GSEED); torch.manual_seed(GSEED); torch.cuda.manual_seed_all(GSEED)
syn = CTGANSynthesizer(md, epochs=EP, batch_size=BATCH[coorte], enable_gpu=True, verbose=False)
if BR == "G1":
    syn.add_constraints([Inequality(low_column_name="ICUlength", high_column_name="HospitalDays")])

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
syn.fit({"t": fit_df})
t_fit = time.time() - t0


def gpu_mem_this_pid():
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout
        for line in q.strip().splitlines():
            p, m = [x.strip() for x in line.split(",")]
            if int(p) == os.getpid():
                return int(m)
    except Exception:
        pass
    return None


vram_smi = gpu_mem_this_pid()
q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
vram_gpu_total = int(q.strip().splitlines()[0])
vram_torch = torch.cuda.max_memory_reserved() / 2**20
dev = str(next(syn._model._generator.parameters()).device) if hasattr(syn._model, "_generator") else "?"

# ------------------------------------------------------------- campionamento
t0 = time.time()
draws, kept, per_rule = 0, [], {}
while sum(len(k) for k in kept) < n_target:
    batch = syn.sample(max(2 * n_target, 5000))["t"]
    if BR == "G-TIMA":
        batch = derive_valves(batch)[train.columns]
    rr = rules_of(batch.reset_index(drop=True))
    batch = batch.reset_index(drop=True)
    draws += len(batch)
    for k, v in rr.items():
        per_rule[k] = per_rule.get(k, 0) + int(v.sum())
    if ENFORCED is None:
        kept.append(batch)
    else:
        bad = pd.concat([rr[k] for k in ENFORCED], axis=1).any(axis=1)
        kept.append(batch[~bad])
    if draws >= MAX_DRAWS:
        break
synth = pd.concat(kept).head(n_target).reset_index(drop=True)
t_sample = time.time() - t0

res = dict(braccio=BR, coorte=coorte, epoche=EP, seed=GSEED, batch_size=BATCH[coorte], n_train=len(train),
           n_sintetico=len(synth), n_target=n_target, device=dev, t_fit_s=round(t_fit, 1),
           t_sample_s=round(t_sample, 1), vram_smi_MiB=vram_smi, vram_gpu_totale_fine_fit_MiB=vram_gpu_total, vram_torch_peak_MiB=round(vram_torch, 1),
           threads=int(os.environ["OMP_NUM_THREADS"]))
if ENFORCED is None:
    rr = rules_of(synth)
    res["violazioni_pct"] = {k: round(100 * v.mean(), 2) for k, v in rr.items()}
    res["violazioni_pct"]["ANY_sez4"] = round(100 * pd.concat(
        [v for k, v in rr.items() if k not in ("R1", "R2")], axis=1).any(axis=1).mean(), 2)
else:
    res["estrazioni"] = draws
    accettati = sum(len(k) for k in kept)
    res["accettati"] = accettati
    res["tasso_rifiuto_pct"] = round(100 * (1 - accettati / draws), 2)
    res["rifiuto_per_regola_pct"] = {k: round(100 * per_rule[k] / draws, 2) for k in ENFORCED}
    rr = rules_of(synth)
    res["violazioni_residue"] = {k: int(v.sum()) for k, v in rr.items()}      # deve essere 0 per ENFORCED
    res["violazioni_pct"] = {k: round(100 * v.mean(), 2) for k, v in rr.items() if k not in ENFORCED}
    assert all(res["violazioni_residue"][k] == 0 for k in ENFORCED)

# quality score SDV sul training (reali di training vs sintetico 5x)
md_q = make_metadata(train, num)
t0 = time.time()
qr = evaluate_quality(train, synth, md_q, verbose=False)
props = qr.get_properties()
res["quality"] = round(qr.get_score(), 4)
res["quality_props"] = {r.Property: round(r.Score, 4) for r in props.itertuples()}
res["t_quality_s"] = round(time.time() - t0, 1)

synth.to_pickle(OUT / f"syn_{TAG}.pkl")
json.dump(res, open(OUT / f"res_{TAG}.json", "w"), indent=1)
log.info(f"JOB {TAG}: " + json.dumps(res))
