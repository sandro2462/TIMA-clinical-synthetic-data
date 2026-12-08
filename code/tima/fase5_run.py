"""FASE 5: orchestratore (coerenza e fedeltà). Un lavoro per file sintetico della fase 4 (1200 lavori).
P processi paralleli da 1 thread (CPU condivisa: totale <= metà dei core); salta i lavori già completati (done.json);
blocco anti doppia istanza (flock su logs/.fase5.lock); aggiorna logs/fase5_avanzamento.txt a ogni lavoro concluso.
Rilanciabile dopo un'interruzione. Uso: python fase5_run.py [--test]"""
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

from tima_common import ROOT, SEED, N_CORES_MAX, get_logger

TEST = "--test" in sys.argv
P, THREADS = min(6, N_CORES_MAX), 1
LOGN = "fase5_test.log" if TEST else "fase5.log"
log = get_logger("fase5run", LOGN)
PROG = ROOT / "logs" / ("fase5_avanzamento_test.txt" if TEST else "fase5_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase5_test.lock" if TEST else ".fase5.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore della fase 5 è già attiva")

os.environ["TIMA_THREADS"] = str(THREADS)
if TEST:
    os.environ["TIMA_TEST"] = "1"
sys.path.insert(0, str(ROOT / "scripts"))
GEN_ROOT = ROOT / "02_generazione"
OUT_ROOT = ROOT / "03_metriche_fedelta" / ("_test" if TEST else "")
COORTE = {"G0": "covid", "G1": "covid", "G-raw": "giroc", "G-cur": "giroc", "G-TIMA": "giroc"}

# elenco dei lavori dai sintetici completati della fase 4; 5x (primaria) per primo
src = []
for gen in ["CTGAN", "TVAE", "GC"]:
    for arm in COORTE:
        for d in sorted((GEN_ROOT / gen / arm).glob("r*f*_s*")):
            if (d / "done.json").exists():
                r, f = d.name.split("_s")[0][1:].split("f")
                src.append((gen, arm, int(r), int(f), int(d.name.split("_s")[1])))
if len(src) != 400 and not TEST:
    log.error(f"attesi 400 addestramenti completati della fase 4, trovati {len(src)}: mi fermo")
    sys.exit(1)
jobs = [(g, a, r, f, s, m) for m in (5, 1, 10) for (g, a, r, f, s) in src]
if TEST:
    jobs = [j for j in jobs if j[2] == 1 and j[3] == 2 and j[4] == SEED and j[5] in (1, 10)]
PRIOR = 8.0   # secondi per lavoro (test), finché mancano misure


def done_path(j):
    g, a, r, f, s, m = j
    return OUT_ROOT / g / a / f"r{r}f{f}_s{s}_{m}x" / "done.json"


def complete(j):
    """completo = done.json presente e con i pair trends su tutte le coppie (pt_tutte, aggiunti il 9/11 su richiesta PI)."""
    try:
        return "pt_tutte" in json.load(open(done_path(j)))
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not complete(j)]
total = len(jobs)
log.info(f"=== FASE 5 {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati "
         f"(saltati), {len(todo)} da eseguire; P={P}, thread/processo={THREADS}")
durations, failed, running = [], [], {}
t_start = time.time()
errdir = ROOT / "logs" / ("fase5_test_err" if TEST else "fase5_err")
errdir.mkdir(exist_ok=True)


def write_progress():
    n_done = sum(complete(j) for j in jobs)
    rem = total - n_done - len(failed)
    est = rem * (sum(durations) / len(durations) if durations else PRIOR) / P
    by = {}
    for j in jobs:
        k = f"{j[0]} {j[5]}x"
        by.setdefault(k, [0, 0])
        by[k][1] += 1
        by[k][0] += complete(j)
    txt = (f"aggiornato: {datetime.now():%Y-%m-%d %H:%M:%S}\n"
           f"completati / totali: {n_done} / {total}\n"
           + "".join(f"  {k}: {a} / {b}\n" for k, (a, b) in by.items())
           + f"falliti: {len(failed)}" + (f" ({', '.join(name(j) for j in failed)})" if failed else "") + "\n"
           f"in esecuzione: {', '.join(name(j) for j in running.values())}\n"
           f"tempo trascorso in questa sessione: {timedelta(seconds=int(time.time() - t_start))}\n"
           f"tempo stimato residuo: {timedelta(seconds=int(est))} (fine stimata {datetime.now() + timedelta(seconds=est):%Y-%m-%d %H:%M})\n")
    tmp = PROG.with_suffix(".tmp")
    tmp.write_text(txt)
    os.replace(tmp, PROG)


def launch(j):
    args = [sys.executable, str(ROOT / "scripts" / "fase5_job.py")] + [str(x) for x in j]
    ef = open(errdir / f"{name(j)}.err", "w")
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=ef, cwd=str(ROOT / "scripts"))
    p._t0, p._ef = time.time(), ef
    return p


queue = list(todo)
write_progress()
while queue or running:
    while len(running) < P and queue:
        j = queue.pop(0)
        running[launch(j)] = j
    time.sleep(1)
    for p in [p for p in running if p.poll() is not None]:
        j = running.pop(p)
        p._ef.close()
        dt = time.time() - p._t0
        if p.returncode == 0 and complete(j):
            durations.append(dt)
            os.remove(errdir / f"{name(j)}.err")
            log.info(f"OK {name(j)} in {dt:.0f} s")
        else:
            failed.append(j)
            tail = open(errdir / f"{name(j)}.err").read().strip().splitlines()[-3:]
            log.error(f"FALLITO {name(j)} (exit {p.returncode}) in {dt:.0f} s: {' | '.join(tail)}")
        write_progress()
write_progress()
log.info(f"=== FASE 5 {'TEST ' if TEST else ''}fine: completati {sum(complete(j) for j in jobs)}/{total}, falliti {len(failed)}")
