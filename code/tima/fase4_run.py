"""FASE 4: orchestratore. 4 processi paralleli da 2 thread; salta i lavori già completati (done.json);
aggiorna logs/fase4_avanzamento.txt a ogni lavoro concluso. Rilanciabile dopo un'interruzione.
Uso: python fase4_run.py [--test]"""
import fcntl
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta

from tima_common import ROOT, SEED, get_logger

TEST = "--test" in sys.argv
P, THREADS = 4, 2
LOGN = "fase4_test.log" if TEST else "fase4.log"
log = get_logger("fase4run", LOGN)
PROG = ROOT / "logs" / ("fase4_avanzamento_test.txt" if TEST else "fase4_avanzamento.txt")
lock = open(ROOT / "logs" / (".fase4_test.lock" if TEST else ".fase4.lock"), "w")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit("un'altra istanza dell'orchestratore è già attiva")

import os
os.environ["TIMA_THREADS"] = str(THREADS)
if TEST:
    os.environ["TIMA_TEST"] = "1"
sys.path.insert(0, str(ROOT / "scripts"))
import fase4_job as J   # solo per i percorsi (stesse variabili d'ambiente)

S2, S3 = SEED + 1, SEED + 2
ARMS = J.ARMS
splits = [(r, f) for r in range(1, 11) for f in range(1, 6)]
if TEST:
    splits = [(1, 1)]
prep = [("prep", c, r, f) for c in ARMS for (r, f) in splits]
gen = []
for g in ["GC", "TVAE"]:                                   # veloci, per primi: verificano la pipeline
    for c in ARMS:
        for (r, f) in splits:
            if r <= 2:
                gen += [("gen", g, a, r, f, SEED) for a in ARMS[c]]
for c in ARMS:                                              # CTGAN primario
    for (r, f) in splits:
        gen += [("gen", "CTGAN", a, r, f, SEED) for a in ARMS[c]]
for c in ARMS:                                              # sensibilità ai seed: ripetizione 1
    for (r, f) in splits:
        if r == 1:
            gen += [("gen", "CTGAN", a, r, f, s) for a in ARMS[c] for s in (S2, S3)]
if TEST:
    gen = [j for j in gen if j[-1] == SEED] + [("gen", "CTGAN", "G0", 1, 1, S2)]
jobs = prep + gen
PRIOR = {"prep": 90, "GC": 10, "TVAE": 30, "CTGAN": 3900}   # secondi per lavoro (pilota), finché mancano misure


def done_path(j):
    if j[0] == "prep":
        return J.split_dir(j[1], j[2], j[3]) / "done.json"
    return J.gen_dir(j[1], j[2], j[3], j[4], j[5]) / "done.json"


def kind(j):
    return "prep" if j[0] == "prep" else j[1]


def name(j):
    return "_".join(map(str, j))


todo = [j for j in jobs if not done_path(j).exists()]
total = len(jobs)
log.info(f"=== FASE 4 {'TEST ' if TEST else ''}avvio: {total} lavori totali, {total - len(todo)} già completati "
         f"(saltati), {len(todo)} da eseguire; P={P}, thread/processo={THREADS}")
durations = {k: [] for k in PRIOR}
failed = []
t_start = time.time()
running = {}
errdir = ROOT / "logs" / ("fase4_test_err" if TEST else "fase4_err")
errdir.mkdir(exist_ok=True)


def write_progress():
    n_done = sum(done_path(j).exists() for j in jobs)
    rem = [j for j in jobs if not done_path(j).exists() and j not in [x for x in failed]]
    est = sum((sum(durations[kind(j)]) / len(durations[kind(j)])) if durations[kind(j)] else PRIOR[kind(j)]
              for j in rem) / P
    by = {}
    for j in jobs:
        k = kind(j)
        by.setdefault(k, [0, 0])
        by[k][1] += 1
        by[k][0] += done_path(j).exists()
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
    args = [sys.executable, str(ROOT / "scripts" / "fase4_job.py")] + [str(x) for x in j]
    ef = open(errdir / f"{name(j)}.err", "w")
    p = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=ef, cwd=str(ROOT / "scripts"))
    p._t0, p._ef = time.time(), ef
    return p


queue = list(todo)
write_progress()
while queue or running:
    # i lavori di generazione partono solo quando il prep del loro split è completo
    while len(running) < P and queue:
        idx = next((i for i, j in enumerate(queue) if j[0] == "prep" or
                    J.split_dir(J.coorte_of(j[2]), j[3], j[4]).joinpath("done.json").exists()), None)
        if idx is None:
            break
        j = queue.pop(idx)
        running[launch(j)] = j
    time.sleep(5)
    for p in [p for p in running if p.poll() is not None]:
        j = running.pop(p)
        p._ef.close()
        dt = time.time() - p._t0
        if p.returncode == 0 and done_path(j).exists():
            durations[kind(j)].append(dt)
            os.remove(errdir / f"{name(j)}.err")
            log.info(f"OK {name(j)} in {dt:.0f} s")
        else:
            failed.append(j)
            tail = open(errdir / f"{name(j)}.err").read().strip().splitlines()[-3:]
            log.error(f"FALLITO {name(j)} (exit {p.returncode}) in {dt:.0f} s: {' | '.join(tail)}")
        write_progress()
    if not running and queue and all(j[0] != "prep" and not J.split_dir(J.coorte_of(j[2]), j[3], j[4]).joinpath("done.json").exists() for j in queue):
        log.error("lavori bloccati: il prep del loro split è fallito")
        failed += queue
        queue = []
write_progress()
log.info(f"=== FASE 4 {'TEST ' if TEST else ''}fine: completati {sum(done_path(j).exists() for j in jobs)}/{total}, falliti {len(failed)}")
